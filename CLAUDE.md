# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An experimentation repo for training an XGBoost click-through-rate (CTR) model on the
Criteo display-advertising dataset, plus supporting analysis of frequent itemsets /
association rules and of the resulting trees. `criteo_functions.py` holds the reusable
pieces (data pipeline, rule parsing, and the `train()` sweep entry point) and doubles as
a runnable wandb sweep-agent script; `tree_analysis.py` holds the tree-inspection
helpers. The interactive work is split across three notebooks:

- `criteo_train.ipynb` — the minimal path to load/encode data and train a model (a
  single fit, a GPU variant, and a wandb hyperparameter sweep using `train()` from
  `criteo_functions`). Ends by calling `stop_self()` (from `criteo_functions`), which
  stops the current RunPod pod via its REST API (needs `RUNPOD_POD_ID`/`RUNPOD_API_KEY`).
- `criteo_analysis.ipynb` — everything else: exploratory analysis, frequent-itemset/
  association-rule mining, and tree-structure inspection. This one is a preserved
  scratchpad, not a clean pipeline — several cells are known-broken (undefined
  variables from deleted precursor cells, a missing import, a dead function call) and
  are flagged with a `⚠️` markdown note directly above them rather than fixed, so treat
  those notes as authoritative before trying to run a flagged cell.
- `wandb_report.ipynb` — queries wandb sweep results and builds a summary table +
  `wandb_workspaces` Report. Self-contained (doesn't import `criteo_functions`);
  defines its own local `get_project_sweep_ids()`. Also a preserved scratchpad with a
  couple of annotated broken/duplicate cells, same convention as `criteo_analysis.ipynb`.

## Commands

Dependency management is via `uv` (Python `3.14`, pinned in `.python-version`;
`pyproject.toml` + `uv.lock` are the source of truth — don't `pip install` directly).

```bash
uv sync                 # install/update the environment
uv run jupyter lab      # open the notebooks (criteo_train.ipynb / criteo_analysis.ipynb / wandb_report.ipynb)
uv run pytest           # run the test suite
uv run pytest tests/test_criteo_functions.py::test_create_expression_single_pair -q  # single test

# run a wandb sweep agent headless (e.g. on a GPU pod); all three env vars are required
export WANDB_PROJECT=criteo_boost_gpu_categorical WANDB_AGENT_RUNS=10
export WANDB_SWEEP_CONFIG="$(cat sweep.yaml)"   # multiline YAML sweep config
uv run python criteo_functions.py
```

**GPU polars** (`lf.collect(engine="gpu")`) uses `cudf-polars-cu13` 26.12 nightlies,
because stable 26.10 doesn't support polars 2. It needs a CUDA 13 driver; the CUDA
toolkit is constrained to 13.2 (`nvidia-nvjitlink` still resolves to 13.5). The RAPIDS
packages come from an explicit uv index, and their indirect dependencies have to be
listed in both `constraint-dependencies` and `[tool.uv.sources]` (see the comments in
`pyproject.toml`).
- `get_data`, and so `train()`, uses the GPU by default; set
  `config["polars_engine"] = "cpu"` to turn it off. Queries go through
  `collect_frames`, which warns and reruns on the CPU if the GPU fails (out of memory,
  unsupported operations, no GPU). `pl.collect_all` doesn't support the GPU engine.
- Don't replace `gpu_engine()` with plain `engine="gpu"` in training code: the default
  engine keeps a memory pool (2.7 of 4 GB on an RTX 2050) that XGBoost then can't use.
- Enum casts don't run on the GPU, so for the enum modes the final `get_data_XY`
  collect always falls back to the CPU. Only the category statistics use the GPU.
- Plain `engine="gpu"` uses the streaming engine. On a RunPod host with two NUMA nodes
  and the GPU on node 1, it failed with `No GPUs found on current NUMA node 0`.
  `gpu_engine()` isn't affected, because it uses `executor="in-memory"`. Setting
  `device` isn't expected to help.
- With plain `engine="gpu"`, unsupported queries fall back to the CPU silently. To check
  that a query runs on the GPU, use `engine=pl.GPUEngine(raise_on_fail=True)`.
- `uv.lock` pins exact nightly builds. If one is no longer on the index, `uv sync`
  fails on new machines. Update the locked builds together with `uv lock --upgrade-package
  <name>`, repeating the option for every package in `[tool.uv.sources]`, then retest.
- When a stable release supports polars 2, switch to it and remove the RAPIDS entries
  from `[tool.uv]`, the index and `[tool.uv.sources]`.

**XGBoost** is the fork (`seanv507/xgboost`), installed from a prebuilt CUDA 13.2 wheel
whose URL is in `[tool.uv.sources]`. The same wheel works with `device="cuda"` and
`device="cpu"`, on x86_64 Linux with glibc 2.28 or newer. `xgb.__version__` includes
the fork commit, e.g. `3.5.0-dev+gff12aef2f`.
- The wheel is built and released by `seanv507/runpod_docker` (`~/projects/runpod_docker`),
  whose RunPod image uses the same wheel. In a container from that image, run
  `python criteo_functions.py`, not `uv run`, which would create a second environment.
- For a new fork commit: push it, run the XGBoost wheel workflow in `runpod_docker`
  (it publishes a release) and run its `wheel/smoke_test.py --device cuda` on the new
  wheel. Then put the new URL in both `pyproject.toml` here and `image/pyproject.toml`
  there, run `uv lock` in both projects, compare the two lockfiles, test, and build a
  new image tag. Never replace a released wheel: the lockfiles store its hash.
- Keep shared packages at the same version in both lockfiles. `nvidia-nccl-cu13` is at
  2.30.7 to match image 0.2.0; to change one package, use `uv lock --upgrade-package
  <name>==<version>`.
- `uv sync` removes packages that aren't in the lockfile (e.g. `ipydatagrid`). Use
  `uv sync --inexact` to keep them. When moving an old environment from stock XGBoost,
  run `uv pip uninstall nvidia-nccl-cu12` first. `--inexact` would keep it, and it
  installs to the same `nvidia/nccl` folder as `nvidia-nccl-cu13`.
- **Don't compare results with stock XGBoost runs.** Stock ignores `cat_order` and
  `cat_reg_lambda` (it only warns), and the fork includes upstream's change to one-hot
  encoding as the categorical default. Rerun the baselines. W&B's `requirements.txt`
  shows each run's version. A check of up to 3 recent runs per project (2026-12-01)
  found stock 3.4.1 in `criteo_boost_ohe` and `criteo_boost_enum`, 3.2.0–3.3.0 in the
  July projects, and mostly `3.5.0.dev0` in later ones. `3.5.0.dev0` has no commit, so
  it doesn't show which build was used.

## Architecture

**`criteo_functions.py`** vs the notebooks: functions were pulled out of the original
notebook into this module (see git history) so they're importable, testable, and
shared between `criteo_train.ipynb` and `criteo_analysis.ipynb`, both of which do
`from criteo_functions import *` rather than redefining anything inline. When editing
shared logic, change it here, not by re-adding a copy in a notebook. The one exception
is `get_project_sweep_ids()`, deliberately kept in `wandb_report.ipynb` (the only place
it's used). `train()` was briefly moved into `criteo_train.ipynb` but now lives back in
this module so the same entry point serves both the notebook and the headless
`__main__` sweep script.

The `__main__` block reads `WANDB_PROJECT` (project name), `WANDB_AGENT_RUNS` (int,
`count` for `wandb.agent`) and `WANDB_SWEEP_CONFIG` (a YAML mapping, parsed with
`yaml.safe_load`) from the environment — no defaults, a missing variable raises
`KeyError` — then calls `wandb.sweep` + `wandb.agent(sweep_id, train, count=...)`.
If the optional `NTFY_TOPIC` is set, `notify()` pushes an ntfy.sh message when the
agent finishes or crashes (the free W&B plan has no alerts); `notify()` never raises.

**Data pipeline** (`load_data` → `fill_missing` → `calc_cat_encode`/`calc_cat_smooth_ctr`
→ encode, then `get_data_XY`, orchestrated by `get_data(config, data_dir)`): Criteo
train/valid/test parquet files have integer features `I1`-`I13`, categorical features
`C1`-`C26`, and a binary `Label`. `calc_cat_smooth_ctr` fits a smoothed CTR per
category: categories below `config['cat_cutoff']` rows are pooled into one "rest"
bucket; kept categories get
`ctr_smooth = (clicks + global_mean * pseudo_count) / (count + pseudo_count)`, shrinking
low-count categories toward the global mean. How that's used depends on
`config['cat_order']`:
- `"target"` — `encode_cats` replaces each categorical with its smoothed-CTR diff
  (target encoding).
- anything else (`"node"`, `"tree"`, `"ohe"`, `None`) — `merge_rare` maps rare
  categories to `"rare"` and `create_enums`/`cast_enums` cast columns to `pl.Enum`, for
  XGBoost's native categorical support (`enable_categorical`).

When `config['inputs']` names count columns (e.g. `"all,counts"` or `"ints,C1_count"`;
works with any `cat_order`), `get_data` uses `add_cat_counts` to add those categories'
train counts as `C1_count`-`C26_count`, next to the encoded categoricals. There is no
separate on/off flag, and only the requested count columns are built. It reuses the `count` column of the `calc_cat_encode`
tables and shares its left join (`join_cat_values`) with `encode_cats`. It must run
before the categoricals are encoded, since the join needs the original strings. A count
of 0 means fewer than `cat_cutoff` train rows, or unseen; the pooled "rest" count is
deliberately not used, because it would make rare categories look very common. Counts
come from the sampled train set, so they scale with `sample_every`.

`get_data_XY` must take X and y from a single `collect()`. Polars joins don't guarantee
row order, so separate collects can pair rows with the wrong labels. Before this was
fixed, target encoding under polars 2.0.0 gave effectively shuffled labels (checked on
real data), so treat target-encoding results from before the fix as suspect.
`join_cat_values` also uses `maintain_order="left"` to keep row order reproducible.

**Data location is external**, and not fully unified across the codebase.
`load_data()`/`get_data()` take a required `data_dir` (`Path`); callers get it from
`get_data_dir()`, which returns `~/projects/data/Criteo` if it exists, else
`/workspace/data/Criteo` (the RunPod layout). `criteo_analysis.ipynb`'s exploratory
cells, however, still use several different hardcoded literal paths inherited from the
original notebook (`~/projects/data/Criteo`, `/workspace/data/Criteo`, `../data/Criteo`)
in direct `pl.scan_parquet`/`pl.read_parquet` calls — check which convention the
surrounding cell uses rather than assuming one path.

`train.parquet`/`valid.parquet`/`test.parquet` are mirrored at
[huggingface.co/datasets/seanv507/Criteo](https://huggingface.co/datasets/seanv507/Criteo)
(download with the `hf` CLI, e.g. `hf download seanv507/Criteo test.parquet valid.parquet
train.parquet --repo-type dataset --local-dir <data_dir>`; see
`.agents/skills/hf-cli/SKILL.md`). The repo is a single-commit upload under the user's
own account with no dataset card, so it carries no provenance metadata of its own — but
`valid.parquet`/`test.parquet` each have exactly 4,584,062 rows with an identical click
count (1,174,544, CTR≈0.2562) and zero row overlap between them, matching the row counts
of the well-known "Criteo_x4" 8:1:1 benchmark split (train 36,672,493 / valid 4,584,062 /
test 4,584,062) used in CTR-prediction benchmark papers (FuxiCTR/BARS), not the raw
Criteo Labs release — consistent with the `Criteo_x4_001*` directory names already
present under the local data dir. Columns are `Label` (binary), `I1`-`I13` (integer,
with nulls), `C1`-`C26` (hashed hex-string categoricals, with nulls).

**Frequent itemsets / association rules**: mined outside Python using the `eclat` CLI
(not part of this repo/environment by default). The notebook exports categorical
columns as `Label:x`/`Ci:value` token lines (`*_items.tsv`) for `eclat` to consume, and
`eclat`'s output (`*_associations.txt`) is parsed back into polars via
`parse_frequent`/`parse_association`, which build a `rules` column of polars filter
expressions per itemset/rule using `create_expression`.

**Tree analysis** (`tree_analysis.py`) reconstructs, per node of a fitted XGBoost
booster, the summed gradient/hessian (`G`/`H`) bottom-up, then derives an independent
`Metric`/`Gain_Expected` per node. It's essentially a from-scratch reimplementation of
XGBoost's internal gain calculation, used to sanity-check/explore it rather than for
training. The file has two sections:

- **Fast path: numpy + pandas only, returns pandas.**
  - `tree_node_stats(booster, rounds_per_chunk=5)` gives one row per node.
  - `add_gradient_statistics(stats, lam, eta)` adds
    `H/G/Metric/Metric_Yes/Metric_No/Gain_Expected` vectorised, bottom-up one depth level
    at a time. `Metric_*` and `Gain_Expected` are NaN on leaves; `Metric_Yes` is
    the `right` child on categorical splits (see below).
  - `get_tree_statistics_fast(model_or_booster, rounds_per_chunk=5)` wraps the two.

  This section deliberately avoids polars, despite the repo-wide polars preference: the
  user may submit it as a PR to upstream XGBoost, which uses pandas. Keep it free of
  polars and of this repo's other modules. It's about 6× faster than the reference on a
  500k-node model and scales to depth-60 models. Its columns use `tree_node_stats` names
  (`tree`, `node`, `left`, `right`, `cover`, …), not `trees_to_dataframe`'s (`Tree`,
  `Node`, `Yes`, `No`, `Cover`, …). Values agree with the reference to about 1e-3
  relative at worst: it reads float32 node arrays, and summing many leaves amplifies
  tiny differences where `G` is near 0.
- **Reference: polars, `get_tree_statistics(model)` and `add_level(df)`.** These go
  through `trees_to_dataframe()` and a per-tree Python loop, so they're only practical
  on small models. They return polars, use `trees_to_dataframe` column names, and are
  what the tests check the fast path against.

**Tree statistics for hyperparameter tuning** (`tree_analysis.tree_node_stats`, used in
`tree_metrics_analysis.ipynb`, a work in progress). The goal is to choose `gamma`,
`min_child_weight`, `max_depth` and so on from per-node statistics of a fitted model
instead of by trial and error. `tree_node_stats` came from a Claude session in
`~/projects/xgboost` (the user's XGBoost fork) as a separate `tree_stats.py`, later
merged into `tree_analysis.py`. What that session established:

- **Why `trees_to_dataframe()` is slow here.** With `max_depth=60` (the `train()`
  default), depth no longer limits the trees, so the node count grows with the number of
  training rows. A synthetic 1M-row test gave about 650k nodes per tree; 150 trees would
  be about 100M nodes. `trees_to_dataframe()` builds Python objects per node, about
  2–4 µs and about 900 B each, so roughly 90 GB at peak, which swaps. That explains the
  30+ minute runs. `get_tree_statistics` builds on `trees_to_dataframe()` and loops in
  Python per tree, so it shares the problem: only use it on small models. A saved `.ubj`
  model is about 35 B per node, so the file size gives the node count up front.
- **What `tree_node_stats` does differently.** It slices the booster
  (`booster[a:b]`, `rounds_per_chunk` rounds at a time) and reads the raw JSON node
  arrays with numpy. It computes depth breadth-first for all trees at once and uses
  compact dtypes (about 44 B per node without `categories`). Columns:
  `tree, node, depth, is_leaf, left, right, missing` (child node ids within the tree,
  −1 on leaves; `missing` is the default-direction child, from the JSON `default_left`
  flag), `feature` (an index, not a name), `is_categorical, split, gain, cover,
  leaf_value`, plus `categories` (before `split`) if requested. On the depth-60 test it ran
  in 2.7 s against 8.6 s for `trees_to_dataframe`, with identical results. If even that
  is too much memory, reduce each chunk to per-depth summaries instead of keeping rows.
- **Categorical splits (checked in this repo with xgboost 3.3.0; the tests also pass
  on the 3.5.0-dev fork).** On categorical split
  nodes (`is_categorical`), `categories` holds the integer codes sent to the **right**
  child; the rest go left. It's off by default (`include_categories=False`, on both
  `tree_node_stats` and `get_tree_statistics_fast`): on a 544k-node Criteo model it held
  4.2 billion codes, 9.44 GB of a 9.47 GB parquet file. The option doesn't avoid parsing
  the codes, since `json.loads` still reads each chunk's full category list, so use a
  small `rounds_per_chunk` if that runs out of memory. The column is built from the JSON
  `categories_nodes/segments/sizes`
  arrays. `split` is NaN there, because the raw `split_conditions` is junk (about
  `1e-45`). `trees_to_dataframe()` swaps the labels on these nodes: its `Yes` is the
  right (in-set) child. `left`/`right` stay JSON-native, but `add_gradient_statistics`'
  `Metric_Yes`/`Metric_No` follow the `trees_to_dataframe` convention, so they match
  `get_tree_statistics`. `category_names=True` (same two functions, implies
  `include_categories=True`) maps codes to values via
  `booster.get_categories(export_to_arrow=True)`. That works for models trained on pandas
  or polars `Enum` categoricals; numpy-trained models have no stored names and raise
  `ValueError`.
- **Reading the numbers.** The stored gain (`loss_changes`) has no ½ factor and no
  −γ term, unlike the textbook formula in the notebook's markdown cell. XGBoost prunes a
  split when `loss_chg < min_split_loss`, so `gain` is on the same scale as `gamma`
  directly. (`get_tree_statistics`' `Gain_Expected` follows the same convention.)
  `cover` is the hessian sum, so compare it with `min_child_weight`.
- **Survivorship bias.** Pruned splits are not stored, so only collect statistics from
  a permissive baseline (`gamma=0`, a small `min_child_weight`, a generous
  `max_depth`). Gains of candidate splits that were evaluated but rejected, or stopped
  by `max_depth`/`max_leaves`, would need C++ instrumentation in
  `src/tree/hist/evaluate_splits.h` in the fork.

**Experiment tracking**: Weights & Biases, entity `seanv507`. Hyperparameter sweeps are
run via `wandb.sweep(...)` + `wandb.agent(sweep_id, train)`, either interactively in
`criteo_train.ipynb` or headless via `python criteo_functions.py` (see Commands).
`train()` (in `criteo_functions.py`) is the sweep entry point: it builds a base config
(GPU `hist`, `cat_order="tree"`, etc.), lets `wandb.config` override it with the sweep's
hyperparameters, strips non-XGBoost keys (`sample_every`, `cat_cutoff`,
`cat_pseudo_count`, `inputs`, `polars_engine`, and `cat_order` unless it's `node`/`tree`), restricts
the feature matrices to `config["inputs"]` via `select_inputs` (comma-separated
tokens, expanded by `parse_inputs`: `ints`, `cats`, `counts`, `all` = `ints,cats`
without the counts so it matches older runs, or exact column names, e.g. `"ints,C1,C5"`; default
`"all"`), and fits an `XGBClassifier` with `WandbCallback`. `wandb_report.ipynb`'s
`get_project_sweep_ids()` queries the wandb API for every sweep across all projects
under that entity, and `wandb_workspaces` is used there to build/publish Report pages
summarizing sweep results.

## Testing notes

`tests/test_criteo_functions.py` and `tests/test_tree_analysis.py` cover every function
in `criteo_functions.py` and `tree_analysis.py` except `train()`, the `__main__` sweep
script, and `get_project_sweep_ids` (live wandb calls), which are untested by design.
The modules are importable from tests via `pythonpath = ["."]` under
`[tool.pytest.ini_options]` in `pyproject.toml`; they're top-level files, not a package.

Tests use small synthetic polars frames/parquet files rather than the real Criteo
dataset, so the suite never touches the external data directory. `get_data` is tested
with `monkeypatch.setattr(cf, "load_data", ...)`, once for each encoding path
(`cat_order="target"` and an enum path). `get_data_dir` is tested by pointing `HOME` at
a tmp dir.
