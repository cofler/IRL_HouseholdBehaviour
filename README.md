# IRL_SM — Inverse Reinforcement Learning on smart-meter consumption for Household Behaviour analysis

Code accompanying a study that applies **Adversarial Inverse Reinforcement Learning
(AIRL)** to residential electricity smart-meter data in order to learn interpretable
reward functions of household consumption behaviour.

The workflow:

1. **preprocesses** raw smart-meter demand,
2. **clusters** households by the *dynamics* of their consumption (a reservoir-computing
   representation followed by hierarchical clustering), enriched with household context
   variables (income, urbanisation, green-view index, building vintage, air-conditioning
   ownership) and UTCI thermal-comfort features,
3. trains an **AIRL** reward/policy on each cluster's demonstrations, and
4. **analyses** the learned rewards and policies.

The case study covers Italy. The underlying smart-meter data is
private and **not** distributed with this code (see [Data](#data)).

---

## Repository layout

```
.
├── demand_preprocessing.py          # Step 1: preprocess raw demand
├── environment.py                   # Gym environment for the consumption MDP
├── cyclic_encoding.py               # cyclic (time-of-day / season) feature encoding
├── context_variables_preprocessing.py  # income / urbanisation / GVI / vintage features
├── hyperparameter_evaluation.py     # combined-score metric used to rank AIRL runs
├── filter_no_overlaps.py            # demand cleaning helper
├── ppo_sample_extractor.py          # extract/plot PPO generator samples
├── reward_plotting.py               # Step 4: reward & policy analysis
├── reward_plotting_utils.py         #   shared plotting helpers
├── config.yaml                      # Weights & Biases sweep definition for AIRL
├── scripts/
│   ├── smartmeter_clustering.py     # Step 2: preprocessing + clustering (any period)
│   ├── clustering_utils.py
│   ├── cluster_map.py               # choropleth / point cluster maps
│   ├── context_variable_maps.py
│   ├── compare_clusters.py
│   ├── plot_clusters_from_saved.py
│   ├── plot_consumption_profiles.py
│   ├── plot_consumption_utci_clusters.py
│   ├── compute_ac_ownership.py / plot_ac_ownership_map.py / analyze_ac_uptake.py
│   ├── figure_style.py             # shared figure styling for the AC figure set
│   ├── plot_validation_scores.py
│   └── AIRL/
│       ├── train_airl.py            # Step 3: AIRL training (W&B sweep agent)
│       ├── train_airl_single.py     # Step 3 (single run): train one config / reproduce a W&B run
│       ├── demonstrations_to_airl.py
│       ├── read_logger.py
│       ├── validate_period.py / validate_period_retrain.py
│       └── stability_ablation.py
├── imitation_loc/                   # modified fork of `imitation` (imported by path)
└── stable_baselines3_loc/           # modified fork of `stable-baselines3` (imported by path)
```

---

## Pipeline

Run everything **from the repository root** so the path-imported forks resolve (see
[Setup](#setup)). Periods are written as `YYYYMM`; a range is `YYYYMM_YYYYMM`.

```bash
# 1) Preprocess the raw demand for a month
python demand_preprocessing.py --period 202107

# 2) Preprocess + cluster. --period accepts a single month or an inclusive range,
#    covering the single-month, summer and annual use cases with one script:
python scripts/smartmeter_clustering.py --period 202107            # one month
python scripts/smartmeter_clustering.py --period 202106_202108     # summer window
python scripts/smartmeter_clustering.py --period 202101_202112     # full year
#    optional: --reference-period 202106_202108   --clustering true

# 3) Train AIRL on a cluster's demonstrations. The hyper-parameter search is a
#    Weights & Biases sweep defined by config.yaml:
wandb sweep --project AIRL_1 config.yaml          # prints a SWEEP_ID
python scripts/AIRL/train_airl.py --input cluster_3_202107.csv --sweep_id SWEEP_ID

# 4) Analyse the learned reward / policy for the best run:
python reward_plotting.py --input cluster_3_202107.csv \
                          --demonstrations cluster_3_202107.csv \
                          --config config.yaml
```

Cluster CSVs produced by step 2 (`cluster_<n>_<period>.csv`) are the input to steps 3–4.

---

## Setup

The two RL libraries in this repo are **modified forks** of
[`imitation`](https://github.com/HumanCompatibleAI/imitation) and
[`stable-baselines3`](https://github.com/DLR-RM/stable-baselines3). They are imported by
path (`imitation_loc.src.imitation...`, `stable_baselines3_loc.stable_baselines3...`),
**not** pip-installed, so the repository root must be on `PYTHONPATH`:

```bash
# from the repository root
export PYTHONPATH="$PWD"        # Windows PowerShell:  $env:PYTHONPATH = $PWD

pip install -r requirements.txt
```

`requirements.txt` lists the scientific/RL stack the project code imports directly. The
forks pull additional runtime dependencies; their pinned versions live in
`imitation_loc/setup.py` and `stable_baselines3_loc/setup.py`.

One dependency, **`reservoir_computing`** (the `RC_model` used for the consumption
representation in step 2), is not on PyPI — install it from its source repository, e.g.

```bash
pip install git+https://github.com/FilippoMB/Reservoir-Computing.git
```

A Python 3.9–3.11 environment with PyTorch is recommended.

### Configuration — data locations

Inputs are read from a local `data/` directory by default. If your data lives elsewhere,
override these (all optional) environment variables instead of editing the scripts:

| Variable | Default | Used for |
| --- | --- | --- |
| `IRL_SM_RAW_DIR` | `data/raw` | raw smart-meter exports (input to `demand_preprocessing.py`) |
| `IRL_SM_DEM_FILE` | `data/electricity_history.dta` | Stata demand / pricing history |
| `IRL_SM_DEM_PROCESSING_DIR` | `data/dem_processing` | cleaned-demand batch output |
| `IRL_SM_UTCI_DIR` | `data/UTCI` | hourly UTCI NetCDF files |
| `IRL_SM_DBSM_FILE` | `data/dbsm-v2-italy-R2025.gpkg` | DBSM building-stock geopackage |
| `CONDA_INIT_SCRIPT` | _(unset)_ | conda init script sourced by the job launcher in `stability_ablation.py` |

`scripts/compute_ac_ownership.py` also takes `--data-dir` / `--utci-dir` flags that
override the defaults for that script.

---

## Data

**No data is included.** The smart-meter dataset (roughly late 2020 to July 2023) is
private and cannot be redistributed. The scripts expect their inputs under a local
`data/` directory and write intermediate checkpoints and figures there and to
`clusters/`, `logs/`, etc.; all of these are git-ignored.

The mapping scripts need municipality boundary shapefiles (e.g. `data/municipalities_map.shp`),
which are also private data and therefore not bundled here.
