# STEER: Two-Clock Sequential Recommendation

Code and artifacts for the WSDM 2027 paper
[STEER: Two-Clock Temporal Modeling for Sequential Recommendation](https://doi.org/10.1145/3862322.3863766)
(Findings). STEER combines a causal Transformer over
the user's ordered history (the user clock) with a serving-time re-ranker built from each
candidate item's own demand history (the item clock). This repository reproduces every
table and figure in the paper.

The item clock reads three lifecycle signals per candidate at prediction time:
`x_j(tau) = [log n_j, g_j log c_j(tau), a_j]` -- lifetime demand, gated decayed demand,
and age.

## Layout

```
src/                 the method: STEER and SASRec backbones (models/), the item-clock
                     re-ranker (ramsh.py, item_demand_dynamics.py, candidate_ranking.py),
                     training, evaluation, protocol
experiments/         drivers and figure scripts that reproduce the paper's tables and figures
baselines/           one folder per baseline, each with its own benchmark.py
datatools/           raw -> silver -> gold dataset preprocessing
configs/             best configurations and hyperparameter search records
artifacts/           frozen outputs: significance detail, 2x2 factorial, placement JSONs
requirements.txt
```

## Environment

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

All backbones run in PyTorch. The candidate-side combiner is fit with scikit-learn. A
single GPU is sufficient for every experiment. ML-1M also runs on CPU or Apple MPS.

## Datasets

Raw data is not redistributed. Download from the original sources, then run the
preprocessing pipeline. Every experiment reads the gold files at
`data/gold/<dataset>/<dataset>-time.txt` plus `data/gold/<dataset>/item_features.txt`,
resolved relative to the repository root (run all commands from the root).

| Dataset | Source | Prep entry point |
|---|---|---|
| ML-1M | grouplens.org/datasets/movielens/1m (`ratings.dat`) | `datatools/prep_ml1m.py` |
| 30Music | the 30Music dataset (`events.idomaar`), user/item 200-core | `datatools/prep_30music.py` |
| Beauty | Amazon Reviews 2023, Beauty and Personal Care | `datatools/prep_aws_beauty.py` |
| Health | Amazon Reviews 2023, Health and Household | `datatools/prep_aws_health.py` |

Pipeline for each dataset: the `prep_*` script parses the raw download, the
`to_silver_*` script computes per-item cumulative counts and ages on the UNFILTERED
stream, and `datatools/to_gold.py` reindexes and writes the gold files. The order
matters: item dynamics (columns 4 and 5 of the gold file, and `item_features.txt`) are
computed before any core filtering, so they reflect true demand. Recomputing them from
the filtered file loses most of the demand signal on the sparse datasets and invalidates
the candidate side.

Gold format, space separated: `UserID ItemID Timestamp CumulativeCount Age`.

## Protocol (identical everywhere)

Global chronological split 90/5/5 by timestamp. Cold items are dropped from validation
and test. Training keeps the best-validation checkpoint by NDCG@10. Full ranking over
the catalogue with train items masked. The test split is scored once per selected
configuration. Metrics: HR@K, NDCG@K for K in {10, 20}, mean and standard deviation
over 10 seeds (42 to 51) unless a table states otherwise. Every driver takes
`--seed_start`, so an existing 42-46 run extends to ten seeds with `--seed_start 47`
rather than recomputing the first five.

## Results

Mean over 10 seeds (42-51), except DiffRec (5 seeds) and deterministic TALE (1 run).
STEER uses the three-feature item clock. Best per column in bold.

### Main results, HR@10 / NDCG@10

| Model | ML-1M | 30Music | Beauty | Health |
|---|---|---|---|---|
| Caser | 0.2528 / 0.0686 | 0.3120 / 0.0610 | 0.0120 / 0.0037 | 0.0164 / 0.0041 |
| SASRec | 0.2528 / 0.0574 | 0.3043 / 0.0571 | 0.0128 / 0.0037 | 0.0180 / 0.0042 |
| LightGCN | 0.2503 / 0.0729 | 0.2225 / 0.0351 | 0.0128 / 0.0036 | 0.0123 / 0.0030 |
| TiSASRec | 0.2441 / 0.0638 | 0.2899 / 0.0528 | 0.0123 / 0.0035 | 0.0119 / 0.0028 |
| DRL-SRe | 0.2528 / 0.0763 | 0.2808 / 0.0526 | 0.0070 / 0.0015 | 0.0100 / 0.0019 |
| DiffRec | 0.2658 / 0.0780 | 0.3055 / 0.0608 | 0.0127 / 0.0038 | 0.0161 / 0.0038 |
| PrepRec | 0.2515 / 0.0711 | 0.1998 / 0.0319 | 0.0075 / 0.0020 | 0.0078 / 0.0018 |
| GLINT-RU | 0.2155 / 0.0553 | 0.2955 / 0.0547 | 0.0118 / 0.0035 | 0.0186 / 0.0044 |
| TALE | 0.1988 / 0.0422 | 0.2654 / 0.0470 | -- | -- |
| RoTE | 0.2143 / 0.0570 | 0.3085 / 0.0568 | **0.0140** / **0.0043** | 0.0201 / 0.0046 |
| **STEER** | **0.2994** / **0.0894** | **0.3686** / **0.0725** | 0.0140 / 0.0042 | **0.0224** / **0.0052** |

### Main results, HR@20 / NDCG@20

| Model | ML-1M | 30Music | Beauty | Health |
|---|---|---|---|---|
| Caser | 0.3416 / 0.0731 | 0.4377 / 0.0590 | 0.0190 / 0.0044 | 0.0257 / 0.0051 |
| SASRec | 0.3547 / 0.0649 | 0.4333 / 0.0554 | 0.0217 / 0.0045 | 0.0277 / 0.0053 |
| LightGCN | 0.3497 / 0.0787 | 0.3351 / 0.0345 | 0.0205 / 0.0044 | 0.0234 / 0.0041 |
| TiSASRec | 0.3292 / 0.0684 | 0.4061 / 0.0508 | 0.0189 / 0.0042 | 0.0204 / 0.0037 |
| DRL-SRe | 0.3292 / 0.0778 | 0.4008 / 0.0506 | 0.0119 / 0.0019 | 0.0159 / 0.0024 |
| DiffRec | 0.3541 / 0.0819 | 0.4327 / 0.0597 | 0.0205 / 0.0045 | 0.0276 / 0.0052 |
| PrepRec | 0.3298 / 0.0751 | 0.2982 / 0.0307 | 0.0113 / 0.0024 | 0.0148 / 0.0026 |
| GLINT-RU | 0.3012 / 0.0584 | 0.4149 / 0.0528 | 0.0189 / 0.0042 | 0.0284 / 0.0055 |
| TALE | 0.2733 / 0.0437 | 0.3962 / 0.0473 | -- | -- |
| RoTE | 0.3074 / 0.0624 | 0.4439 / 0.0568 | 0.0238 / **0.0053** | 0.0291 / 0.0056 |
| **STEER** | **0.3714** / **0.0905** | **0.4887** / **0.0683** | **0.0244** / 0.0053 | **0.0332** / **0.0065** |

### Significance

STEER against the strongest baseline for that dataset and metric. Two-tailed
t-test, paired where seed counts match, Welch for DiffRec. No correction.
Check = significant improvement at p < 0.05, dash = not significant. The
p-value follows each mark.

| Dataset | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|
| ML-1M | &check; 0.0255 | &check; 0.0009 | &check; 0.0176 | &check; 0.0064 |
| 30Music | &check; &lt;0.0001 | &check; &lt;0.0001 | &check; &lt;0.0001 | &check; &lt;0.0001 |
| Beauty | -- 0.8110 | -- 0.1490 | -- 0.1893 | -- 0.8903 |
| Health | &check; 0.0004 | &check; &lt;0.0001 | &check; &lt;0.0001 | &check; &lt;0.0001 |

Per-comparison detail, including the strongest baseline, test type and exact
p-values: `artifacts/significance/table3_significance.txt`.
## Reproducing the paper

### Table 2 (main results)

Baselines. Every baseline row is produced by that baseline's own `benchmark.py` with the
validation-selected command recorded in `configs/best_configs.py`:

```bash
python baselines/<model>/benchmark.py --dataset <ds> <recorded args>   # ds in {ml-1m, 30m, aws-beauty, aws-health}
# helper: configs/best_configs.py  ->  command('caser', '30m') returns the exact string
```

STEER rows (backbone plus candidate side, arms B and D):

```bash
python experiments/main_table.py --dataset ml-1m  --seeds 10 --device cuda
python experiments/main_table.py --dataset 30m    --seeds 10 --device cuda
python experiments/main_table.py --dataset beauty --seeds 10 --device cuda
python experiments/main_table.py --dataset health --seeds 10 --device cuda
```

The STEER per-dataset configurations are the `TUNED_STEER` dict in
`experiments/cross_domain_transfer.py`. The candidate side selects one recency window
from {7, 14, 30, 60, 90, 180, 365} days and one empirical-Bayes strength from
{0, 1, 5, 20, 100} on the late validation slice (92.5 to 95 percent of the time span),
per dataset per seed, and never sees test.

### Table 3 (significance)

The grid is in [Results](#significance) above; the per-comparison detail (strongest
baseline per dataset and metric, test type, exact p-value) is
`artifacts/significance/table3_significance.txt`. Seed-matched comparisons use a
two-tailed paired t-test; DiffRec's five seeds use Welch's t-test. No
multiple-comparison correction is applied. The per-seed inputs are the JSONs written
by `main_table.py` plus each baseline's own benchmark log.

### Table 7 (portability of the item clock)

```bash
python experiments/sasrec_portability.py --dataset <ds> --seeds 10 --device cuda   # SASRec host
python experiments/rote_cand.py          --dataset <ds> --seeds 10 --device cuda   # RoTE host
python experiments/rote_battery.py       --dataset <ds> --seeds 10 --device cuda   # validity battery
```

`sasrec_portability.py` retrains SASRec under the exact Table 2 validation-selected
configurations (its `FLAGS` dict), so its base rows reproduce Table 2. The battery runs
the clock-only, locked-configuration, and timestamp-shuffle checks reported in the text.

### Table 4 and Figure 4 (where the clock helps: four placements)

```bash
python experiments/stages_fourway.py --dataset <ds> --seeds 10 --device cuda
python experiments/fig_placement.py   # reads artifacts/placement/*.json
```

The frozen per-dataset placement results used by the figure ship in
`artifacts/placement/`.

### Table 5 (timestamp-shuffle control)

```bash
python experiments/shuffle_control_ramsh.py --dataset <ds> --seeds 10 --device cuda
```

### Figure 3 (popularity-only control)

```bash
python experiments/pop_only_baseline.py --dataset <ds>
python experiments/fig_poponly.py
```

### Factorial ablation (appendix material)

The full 2x2 factorial with confidence intervals ships as JSON in
`artifacts/factorial/`. The arms are produced by `main_table.py` (candidate on and off)
and the input-side toggle in the backbone (`--t_mode`).

### Table 6 (feature subsets on the candidate side)

```bash
python experiments/simple_reranker.py --dataset <ds> --seeds 10 --device cuda
```

### Backbone alone

```bash
python src/main.py --model steer  --dataset ml-1m --epochs 45  --lr 0.0003 --l2_decay 0.001 --dropout 0.7 --maxlen 35 --heads 2
python src/main.py --model sasrec --dataset ml-1m --epochs 100 --lr 0.000861 --l2_decay 0.0001 --dropout 0.1016 --maxlen 100
```

## Hyperparameter search records

`configs/jrs_*.json` hold every sampled configuration and its validation score for the
declared random search (24 configurations on ML-1M, 20 elsewhere). See
`configs/README.md` for the space and per-model coverage. Validation selects both the
configuration and the checkpoint. Test is touched once.

## Notes

- Seeds are 42 to 51 throughout.
- Weights and Biases logging is opt-in (`--wandb`) and reads credentials only from your
  own environment.
- Scripts manage `sys.path` themselves. Run everything from the repository root.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{batsuuri2027steer,
  title     = {{STEER}: Two-Clock Temporal Modeling for Sequential Recommendation},
  author    = {Batsuuri, Tseesuren and Xue, Shan and Beheshti, Amin and Wu, Jia},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  address   = {Hong Kong, China},
  publisher = {ACM},
  doi       = {10.1145/3862322.3863766},
  isbn      = {979-8-4007-3117-4}
}
```
