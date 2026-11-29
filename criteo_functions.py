"""Functions extracted from criteo.ipynb."""

import functools
import operator
import os
import warnings
from pathlib import Path

import polars as pl
import requests
import xgboost as xgb
import yaml
from wandb.integration.xgboost import WandbCallback

import wandb

N_INTS = 13
INTS = [f"I{i}" for i in range(1, N_INTS + 1)]
N_CATS = 26
CAT_COLS = [f"C{i}" for i in range(1, N_CATS + 1)]


def get_data_dir():
    path = Path("~/projects/data/Criteo").expanduser()
    if not path.exists():
        path = Path("/workspace/data/Criteo")
    return path


@functools.cache
def gpu_engine():
    """GPU engine that frees its memory after each query, so XGBoost can use it.

    The polars default engine keeps a large memory pool for the rest of the process
    (2.7 of 4 GB on an RTX 2050). Using unpooled memory with the in-memory executor
    keeps almost nothing. The streaming executor still holds on to memory, even when
    unpooled.

    raise_on_fail lets collect_frames report queries the GPU can't run, rather than
    polars silently using the CPU.
    """
    import rmm  # only installed along with cudf-polars

    return pl.GPUEngine(
        memory_resource=rmm.mr.CudaMemoryResource(),
        executor="in-memory",
        raise_on_fail=True,
    )


def collect_frames(dfs, engine="cpu"):
    """Collect LazyFrames on the CPU, or on the GPU with a fallback to the CPU.

    If the GPU run fails (e.g. out of memory, an unsupported operation or no GPU), it
    warns and collects all of `dfs` on the CPU. An error in a query itself is raised
    by that CPU run.

    Args:
        dfs: list of LazyFrames.
        engine: "gpu" or "cpu".

    Returns:
        List of DataFrames.
    """
    if engine not in ("gpu", "cpu"):
        raise ValueError(f"polars engine must be 'gpu' or 'cpu', not {engine!r}")
    if engine == "gpu":
        try:
            # pl.collect_all doesn't support the GPU engine
            return [df.collect(engine=gpu_engine()) for df in dfs]
        except (
            MemoryError,
            ImportError,
            RuntimeError,  # e.g. no CUDA device
            pl.exceptions.ComputeError,  # e.g. unsupported operations
        ) as e:
            warnings.warn(
                f"polars GPU query failed, using the CPU: {type(e).__name__}: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
    return pl.collect_all(dfs)


def create_ctr(df, cols):
    """Compute per-group click-through rate (CTR) with its deviation from the global CTR.

    Groups `df` by `cols` and, for each group, computes count, clicks and CTR, plus
    `diff` (group CTR minus global CTR), a 95%-confidence `margin` around the global
    CTR sized to the group's count, and `delta` (diff expressed in margins).

    Args:
        df: LazyFrame containing `cols` and a binary `Label` column.
        cols: column(s) to group by (a name, or a list of names).

    Returns:
        LazyFrame with one row per group, sorted by `count` descending.
    """
    ctr = df.select(pl.col("Label").mean()).collect().item(0, 0)
    df_ctr = (
        df.group_by(cols)
        .agg(
            pl.col("Label").len().alias("count"),
            pl.col("Label").sum().alias("clicks"),
            pl.col("Label").mean().alias("ctr"),
        )
        .with_columns(
            diff=pl.col("ctr") - pl.lit(ctr),
            margin=1.96 * (pl.lit(ctr) * (1 - pl.lit(ctr)) / pl.col("count")).sqrt(),
        )
        .with_columns(
            margin_n=-pl.col("margin"), delta=pl.col("diff").abs() / pl.col("margin")
        )
        .sort("count", descending=True)
    )
    return df_ctr


def get_data(config, data_dir):
    """load data from data_dir, sampling every config['sample_every']
    add missing category
    encode categoricals: target encoding if config['cat_order'] == 'target',
    otherwise merge categories below config['cat_cutoff'] into "rare" and cast to enums
    add the train count columns named by config['inputs'] (default "all", which has
    none; e.g. "all,counts"), see add_cat_counts. Other columns are all kept here:
    use select_inputs to restrict them
    split into X and y

    config['cat_pseudo_count'] is only required for target encoding; the enum path
    only uses category counts, so it defaults to 0 there.

    config['polars_engine'] is "gpu" (default) or "cpu", see collect_frames
    """
    engine = config.get("polars_engine", "gpu")
    target_encode = config.get("cat_order") == "target"
    pseudo_count = config["cat_pseudo_count"] if target_encode else 0

    train, valid, test = load_data(config["sample_every"], data_dir)
    datasets = [train, valid, test]
    for i_dataset, dataset in enumerate(datasets):
        datasets[i_dataset] = fill_missing(dataset, CAT_COLS, "missing")
    cat_encode, _gm = calc_cat_encode(
        datasets[0], CAT_COLS, config["cat_cutoff"], pseudo_count, engine
    )

    input_cols = parse_inputs(config.get("inputs"))
    count_cats = [cat for cat in CAT_COLS if f"{cat}_count" in input_cols]
    if count_cats:
        # must come before the encoding below, which replaces the original categories
        for i_dataset, dataset in enumerate(datasets):
            datasets[i_dataset] = add_cat_counts(dataset, cat_encode, count_cats)

    if target_encode:
        for i_dataset, dataset in enumerate(datasets):
            datasets[i_dataset] = encode_cats(dataset, cat_encode, CAT_COLS)
    else:
        enums = create_enums(cat_encode)
        for i_dataset, dataset in enumerate(datasets):
            datasets[i_dataset] = cast_enums(merge_rare(dataset, cat_encode), enums)
    for i_dataset, dataset in enumerate(datasets):
        datasets[i_dataset] = get_data_XY(dataset, engine)
    train, valid, test = datasets
    return train, valid, test


def load_data(sample_every, data_dir):
    """Lazily load the Criteo train/valid/test parquet files.

    The train set is subsampled to every `sample_every`-th row (by row index);
    valid and test are loaded in full.

    Args:
        sample_every: keep one row out of every `sample_every` rows of train.
        data_dir: directory containing train.parquet/valid.parquet/test.parquet.

    Returns:
        (train, valid, test) LazyFrames.
    """
    train = pl.scan_parquet(data_dir / "train.parquet", row_index_name="Row").filter(
        pl.col("Row").mod(sample_every) == 0
    )
    valid = pl.scan_parquet(data_dir / "valid.parquet")
    test = pl.scan_parquet(data_dir / "test.parquet")
    return train, valid, test


def fill_missing(df, cols, missing_val="missing"):
    """Replace nulls in `cols` with `missing_val`.

    Args:
        df: (Lazy)Frame containing `cols`.
        cols: column(s) to fill.
        missing_val: value to substitute for nulls.

    Returns:
        A copy of `df` with nulls in `cols` filled.
    """
    df = df.with_columns(pl.col(cols).fill_null(missing_val))
    return df


def calc_cat_encode(df, cat_cols, cutoff, pseudo_count, engine="cpu"):
    """Fit a smoothed target-CTR encoding for each categorical column in `cat_cols`.

    Calls `calc_cat_smooth_ctr` per column with `cutoff` and `pseudo_count`, and
    stacks the per-category rows with the pooled "rest" row into one table per column.

    Args:
        df: LazyFrame containing categorical columns and a `Label` column.
        cat_cols: list of categorical column names to encode.
        cutoff: minimum row count for a category to be kept on its own.
        pseudo_count: smoothing prior strength (0 = raw CTR, no smoothing).
        engine: "gpu" or "cpu", see `collect_frames`.

    Returns:
        (cat_encode, global_mean): cat_encode maps column name to its encoding
        DataFrame; global_mean is the overall Label mean (from the last column fit).
    """
    cat_encode = {}
    gm = None
    for col in cat_cols:
        cat_ctrs, rest_ctr, gm = calc_cat_smooth_ctr(
            df,
            col,
            "Label",
            cutoff=cutoff,
            pseudo_count=pseudo_count,
            engine=engine,
        )
        cat_ctrs, rest_ctr = collect_frames([cat_ctrs, rest_ctr], engine)
        cat_encode[col] = pl.concat((cat_ctrs, rest_ctr), how="diagonal")
    return cat_encode, gm


def calc_cat_smooth_ctr(df, cols, label_col, cutoff, pseudo_count, engine="cpu"):
    """Target-encode a categorical column by its smoothed click-through rate (CTR).

    Groups `df` by `cols` and computes the count, clicks and raw CTR of each category.
    Categories with fewer than `cutoff` rows are pooled into a single "rest" row.
    Remaining categories get a smoothed CTR that is shrunk towards the global CTR:
        ctr_smooth = (clicks + global_mean * pseudo_count) / (count + pseudo_count)
    so low-count categories stay close to the global mean.

    Args:
        df: LazyFrame containing `cols` and `label_col`.
        cols: categorical column to group by (a name, or a list of names).
        label_col: binary click label column (0/1).
        cutoff: minimum row count for a category to be kept on its own.
        pseudo_count: prior strength; the number of rows of global-mean CTR blended in.
        engine: "gpu" or "cpu", used for the global mean, see `collect_frames`.

    Returns:
        df_ctr: LazyFrame with one row per kept category and columns `cols`, `count`,
            `clicks`, `ctr` and `ctr_smooth_diff` (ctr_smooth - global_mean, the encoding
            value), sorted by `ctr_smooth_diff` descending.
        rest: one-row LazyFrame for the pooled rare categories with `count`, `clicks`,
            `ctr` and `ctr_smooth` (absolute, not a difference from the global mean).
        global_mean: overall mean of `label_col` (float).
    """

    df_ctr = df.group_by(cols).agg(
        pl.col(label_col).len().alias("count"),
        pl.col(label_col).sum().alias("clicks"),
        pl.col(label_col).mean().alias("ctr"),
    )
    rest = df_ctr.filter(pl.col("count") < cutoff).select(["count", "clicks"]).sum()
    # rest is now row vector
    rest = rest.with_columns(ctr=pl.col("clicks") / pl.col("count"))

    df_ctr = df_ctr.filter(pl.col("count") >= cutoff)

    [global_mean] = collect_frames([df.select(label_col).mean()], engine)
    global_mean = global_mean.item(0, 0)
    ctr_smooth = (pl.col("clicks") + global_mean * pseudo_count) / (
        pl.col("count") + pseudo_count
    )
    df_ctr = df_ctr.with_columns(ctr_smooth_diff=ctr_smooth - pl.lit(global_mean)).sort(
        "ctr_smooth_diff", descending=True
    )
    rest = rest.with_columns(ctr_smooth=ctr_smooth)
    return df_ctr, rest, global_mean


def merge_rare(df, cat_encode):
    for cat, cat_df in cat_encode.items():
        df = df.with_columns(
            pl.when(pl.col(cat).is_in(cat_df[cat].to_list()))
            .then(pl.col(cat))
            .otherwise(pl.lit("rare"))
        )
    return df


def create_enums(cat_encode):
    enums = {}
    for cat, cat_df in cat_encode.items():
        # break ties by name, so the category codes are the same on every run
        cat_df = cat_df.drop_nulls(cat).sort(["count", cat], descending=[True, False])
        enums[cat] = pl.Enum(
            cat_df.get_column(cat).to_list() + ["rare"]
        )  # missing already there
    return enums


def cast_enums(df, enums):
    df = df.with_columns([pl.col(cat).cast(enum) for cat, enum in enums.items()])
    return df


def join_cat_values(df, cat_encode, cat_cols, value_col, suffix):
    """Add a `{cat}{suffix}` column with the fitted `value_col` of each row's category.

    Left-joins each column in `cat_cols` against its table from `cat_encode`, keeping
    the row order of `df`. Categories not in the table (rare, unseen or null) get 0;
    the pooled "rest" row has a null category, so it never matches.

    Args:
        df: LazyFrame containing `cat_cols` columns, not yet encoded.
        cat_encode: dict mapping column name to its encoding DataFrame, as produced
            by `calc_cat_encode`.
        cat_cols: list of categorical column names to look up.
        value_col: column of the encoding DataFrames to add, e.g. "count".
        suffix: appended to each column name to name the added column.

    Returns:
        LazyFrame with the original columns plus one added column per `cat_cols`.
    """
    for cat in cat_cols:
        values = (
            cat_encode[cat]
            .lazy()
            .select(cat, pl.col(value_col).alias(f"{cat}{suffix}"))
        )
        df = df.join(values, how="left", on=cat, maintain_order="left")
    return df.with_columns(pl.col([f"{cat}{suffix}" for cat in cat_cols]).fill_null(0))


def encode_cats(df, cat_encode, cat_cols):
    """Replace each categorical column in `cat_cols` with its target-encoded value.

    The value is `ctr_smooth_diff`, or 0 (the global mean) for categories not in
    `cat_encode`. See `join_cat_values`.

    Args:
        df: LazyFrame containing `cat_cols` columns.
        cat_encode: dict mapping column name to its encoding DataFrame, as produced
            by `calc_cat_encode`.
        cat_cols: list of categorical column names to encode.

    Returns:
        LazyFrame with each `cat` column's values replaced by its encoding (same
        column name).
    """
    df = join_cat_values(df, cat_encode, cat_cols, "ctr_smooth_diff", "_encode")
    return df.drop(cat_cols).rename({f"{cat}_encode": cat for cat in cat_cols})


def add_cat_counts(df, cat_encode, cat_cols):
    """Add each category's training-set row count as a `{cat}_count` column.

    Fit `cat_encode` on train and apply it to train, valid and test, before
    `encode_cats` or `merge_rare`/`cast_enums` replace the original categories. A
    count of 0 means the category had fewer than `cutoff` rows in train (or none).

    Args:
        df: LazyFrame containing `cat_cols` columns, not yet encoded.
        cat_encode: dict mapping column name to its encoding DataFrame, as produced
            by `calc_cat_encode`.
        cat_cols: list of categorical column names to add counts for.

    Returns:
        LazyFrame with the original columns plus the count columns.
    """
    return join_cat_values(df, cat_encode, cat_cols, "count", "_count")


def build_categorical_enums(
    paths: list[Path],
    cat_cols: list[str] = CAT_COLS,
) -> dict[str, pl.Enum]:
    """Build a polars Enum dtype per categorical column from its distinct values.

    Scans each parquet file in `paths` (concatenated) for each column in `cat_cols`
    and collects its sorted distinct non-null values into a `pl.Enum`.

    Args:
        paths: parquet files to scan (e.g. train/valid/test).
        cat_cols: categorical column names to build enums for.

    Returns:
        Dict mapping column name to its `pl.Enum` dtype.
    """
    enums: dict[str, pl.Enum] = {}
    for col in cat_cols:
        values = (
            pl.concat([pl.scan_parquet(p).select(col) for p in paths])
            .select(pl.col(col).drop_nulls().unique().sort())
            .collect(engine="streaming")
            .get_column(col)
        )
        enums[col] = pl.Enum(values)
    return enums


def get_data_XY(data, engine="cpu"):
    """prepare training data: X is every column except Row/Label, y is Label

    X and y must come from the same collect: row order can differ between collects
    (e.g. after a join), which would pair rows with the wrong labels.
    """
    [data] = collect_frames([data.drop("Row", strict=False)], engine)
    return data.drop("Label"), data.get_column("Label")


INPUT_GROUPS = {
    "ints": INTS,
    "cats": CAT_COLS,
    "all": INTS + CAT_COLS,  # the original columns only, so not the counts
    "counts": [f"{cat}_count" for cat in CAT_COLS],
}


def parse_inputs(inputs="all"):
    """Expand an `inputs` spec into a list of column names.

    `inputs` is a comma-separated string of tokens, each either a group name
    (`ints` = I1-I13, `cats` = C1-C26, `all` = ints and cats, `counts` =
    C1_count-C26_count) or an exact column name, e.g. "ints,C1,C5" or "all,counts".
    Columns keep the order given, without duplicates.

    Args:
        inputs: column spec string; None means "all".

    Returns:
        List of column names.
    """
    if inputs is None:
        inputs = "all"
    tokens = [token.strip() for token in inputs.split(",") if token.strip()]
    if not tokens:
        raise ValueError(f"inputs {inputs!r} selects no columns")
    cols = []
    for token in tokens:
        cols.extend(INPUT_GROUPS.get(token, [token]))
    return list(dict.fromkeys(cols))


def select_inputs(dfs, inputs="all"):
    """Select the model input columns named by `inputs` from each frame in `dfs`.

    Args:
        dfs: sequence of (Lazy)Frames, e.g. (train_X, valid_X, test_X). Count columns
            are only there if `get_data` was given the same `inputs` in its config.
        inputs: column spec string, see `parse_inputs`.

    Returns:
        List of frames with only the selected columns.
    """
    cols = parse_inputs(inputs)
    return [df.select(cols) for df in dfs]


def create_expression(pairs):
    """Build a polars filter expression matching all (column, value) pairs.

    Args:
        pairs: iterable of (col, val) tuples.

    Returns:
        A polars expression equivalent to `(col1 == val1) & (col2 == val2) & ...`.
    """
    return functools.reduce(
        operator.and_,
        (pl.col(col) == val for col, val in pairs),
    )


def parse_frequent(filename):
    """Parse a frequent-itemset text file into a polars LazyFrame.

    Each line is expected to end with a "(support%)" suffix and otherwise list
    "col:value" items separated by spaces. Adds a `rules` column holding a polars
    filter expression (via `create_expression`) for each itemset.

    Args:
        filename: path to the frequent-itemsets text file.

    Returns:
        LazyFrame with `text` (list of [col, value] pairs), `support` and `rules`.
    """
    df = (
        pl.scan_csv(filename, has_header=False, schema={"text": pl.String})
        .select(pl.col("text").str.split(" "))
        .with_columns(
            support=pl.col("text").list[-1].str.strip_chars("()").cast(pl.Float64)
            / 100,
            text=(
                pl.col("text")
                .list.head(pl.col("text").list.len() - 1)
                .list.eval(pl.element().str.split(":"))
                # .list.to_struct(upper_bound=5)
            ),
        )
        .with_columns(rules=pl.col("text").map_elements(create_expression, pl.Object))
    )
    return df


def parse_association(filename):
    """Parse an association-rule text file (rules predicting Label:1) into a LazyFrame.

    Each line is expected in the form "Label:1 <- item1 item2 ... (support, confidence)".
    Adds a `rules` column holding a polars filter expression (via `create_expression`)
    for each rule's antecedent items.

    Args:
        filename: path to the association-rules text file.

    Returns:
        LazyFrame with `items` (list of [col, value] pairs), `support`, `confidence`
        and `rules`.
    """
    # Label1: <- X X X (Y, Y)
    regex = (
        r"Label:1 <- (?P<items>[^(]+) \((?P<support>[0-9.]+), (?P<confidence>[0-9.]+)\)"
    )
    df = (
        pl.scan_csv(
            filename, has_header=False, schema={"text": pl.String}, separator="|"
        )
        .select(pl.col("text").str.extract_groups(regex))
        .unnest("text")
        .with_columns(pl.col("items").str.split(" "))
        .with_columns(
            pl.col(["support", "confidence"]).cast(pl.Float64) / 100,
            pl.col("items").list.eval(pl.element().str.split(":")),
        )
        .with_columns(rules=pl.col("items").map_elements(create_expression, pl.Object))
    )
    return df


def train():
    """wandb sweep agent entry point: trains an XGBClassifier for one sweep run."""
    config = {
        "sample_every": 1,
        # max_cat_to_onehot":,
        "n_estimators": 1000,
        "learning_rate": 0.1,
        "gamma": 10,
        "min_child_weight": 1,
        "max_depth": 10,
        "device": "gpu",
        "tree_method": "hist",
        "early_stopping_rounds": 10,
        "max_bin": 128,
        "subsample": 1.0,
    }

    config["cat_order"] = "tree"
    config["cat_cutoff"] = 10
    config["reg_lambda"] = 10
    config["polars_engine"] = "gpu"  # or "cpu", see collect_frames

    config["inputs"] = "all"  # see parse_inputs, e.g. "ints", "ints,C1", "all,counts"

    config["enable_categorical"] = config["cat_order"] in ["node", "tree", "ohe"]

    if config["cat_order"] in ["node", "tree"]:
        config["cat_reg_lambda"] = 100
        config["max_cat_threshold"] = 1_000_000
        config["max_cat_to_onehot"] = 10
    elif config["cat_order"] == "target":
        config["cat_pseudo_count"] = 16  # equivalent to cat_reg_lambda
    elif config["cat_order"] == "ohe":
        config["max_cat_threshold"] = 64
        config["max_cat_to_onehot"] = 4_294_967_295

    not_xgb_keys = [
        "sample_every",
        "cat_cutoff",
        "cat_pseudo_count",
        "inputs",
        "polars_engine",
    ]
    if config["cat_order"] not in ["node", "tree"]:
        not_xgb_keys.append("cat_order")
    with wandb.init(config=config) as _run:
        config = wandb.config  # override with sweeps settings
        config_xgb = {
            key: value for key, value in config.items() if key not in not_xgb_keys
        }
        data_dir = get_data_dir()

        (train_X, train_y), (valid_X, valid_y), (test_X, _test_y) = get_data(
            config, data_dir
        )
        train_X, valid_X, test_X = select_inputs(
            [train_X, valid_X, test_X], config["inputs"]
        )
        clf = xgb.XGBClassifier(
            **config_xgb, callbacks=[WandbCallback(log_feature_importance=True)]
        )
        clf.fit(
            train_X,
            train_y,
            eval_set=[(train_X, train_y), (valid_X, valid_y)],
            verbose=2,
        )
        notify("finished sweep run")


def stop_self():
    # Automatically pull the active Pod ID and API key from environment variables
    pod_id = os.environ.get("RUNPOD_POD_ID")
    api_key = os.environ.get("RUNPOD_API_KEY")

    if not pod_id or not api_key:
        print(
            "Error: RUNPOD_POD_ID or RUNPOD_API_KEY environment variables are missing."
        )
        return

    print(f"Attempting to stop pod: {pod_id}...")

    # RunPod REST API Endpoint to stop a pod
    import requests

    url = f"https://api.runpod.io/v2/pods/{pod_id}/action"
    payload = {"action": "stop"}
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        response = requests.post(url, json=payload, headers=headers)
        if response.status_code == 200:
            print("Successfully requested pod shutdown!")
        else:
            print(
                f"Failed to stop pod at {url}. Status code: {response.status_code}, Response: {response.text}"
            )
    except requests.RequestException as e:
        print(f"An error occurred: {e}")


def notify(message, title="criteo_boost"):
    """Push `message` to the ntfy.sh topic in NTFY_TOPIC; no-op if it's unset.

    Never raises: a failed notification shouldn't take down a training job.
    """
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return
    try:
        requests.post(
            f"https://ntfy.sh/{topic}",
            data=message.encode(),
            headers={"Title": title},
            timeout=10,
        )
    except requests.RequestException as e:
        print(f"ntfy notification failed: {e}")


if __name__ == "__main__":
    # All settings come from the environment:
    #   WANDB_PROJECT      - W&B project name
    #   WANDB_AGENT_RUNS   - number of runs this agent executes
    #   WANDB_SWEEP_CONFIG - sweep configuration as a (multiline) YAML string
    #   NTFY_TOPIC         - optional ntfy.sh topic notified when the agent exits
    project = os.environ["WANDB_PROJECT"]
    agent_count = int(os.environ["WANDB_AGENT_RUNS"])
    sweep_configuration = yaml.safe_load(os.environ["WANDB_SWEEP_CONFIG"])
    if not isinstance(sweep_configuration, dict):
        raise ValueError("WANDB_SWEEP_CONFIG must be a YAML mapping")

    # Initialize the sweep by passing in the config dictionary
    sweep_id = wandb.sweep(sweep=sweep_configuration, project=project)

    # Start the sweep job
    try:
        wandb.agent(sweep_id, function=train, count=agent_count)
    except BaseException as e:
        notify(f"Sweep {project}/{sweep_id} agent failed: {e!r}", title="Sweep failed")
        raise
    notify(f"Sweep {project}/{sweep_id} agent finished {agent_count} runs")
