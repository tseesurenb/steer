# STEER: Two-Clock Sequential Recommendation

Code and artifacts for the WSDM 2027 submission. STEER combines a causal Transformer over
the user's ordered history (the user clock) with a serving-time re-ranker built from each
candidate item's own demand history (the item clock). This repository reproduces every
table and figure in the paper.

## Layout

```
src/                 backbone framework: STEER, SASRec, training, evaluation, temporal features
candidate/
  src/               the same framework plus the shared evaluation protocol (protocol.py)
  scripts/           item-clock scripts: re-ranker, ablations, controls, portability
baselines/           one folder per baseline, each with its own benchmark.py
datatools/           raw -> silver -> gold dataset preprocessing
configs/             best configurations and hyperparameter search records
artifacts/           frozen outputs: significance detail, 2x2 factorial, placement JSONs
figures/             scripts that draw the paper figures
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
over 10 seeds (42 to 51) unless a table states otherwise.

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
python candidate/scripts/main_table.py --dataset ml-1m  --seeds 10 --device cuda
python candidate/scripts/main_table.py --dataset 30m    --seeds 10 --device cuda
python candidate/scripts/main_table.py --dataset beauty --seeds 10 --device cuda
python candidate/scripts/main_table.py --dataset health --seeds 10 --device cuda
```

The STEER per-dataset configurations are the `TUNED_STEER` dict in
`candidate/scripts/cross_domain_true.py`. The candidate side selects one recency window
from {7, 14, 30, 60, 90, 180, 365} days and one empirical-Bayes strength from
{0, 1, 5, 20, 100} on the late validation slice (92.5 to 95 percent of the time span),
per dataset per seed, and never sees test.

### Table 3 (significance)

The frozen per-comparison detail (strongest baseline per dataset and metric, raw and
Holm-corrected p-values, test type) is `artifacts/significance/tableIII_significance.txt`.
Seed-matched comparisons use a paired t-test, DiffRec's five seeds use Welch's t-test,
and Holm correction is applied across the four datasets within each metric.

### Table 4 (portability of the item clock)

```bash
python candidate/scripts/sasrec_portability.py --dataset <ds> --seeds 10 --device cuda   # SASRec host
python candidate/scripts/rote_cand.py          --dataset <ds> --seeds 10 --device cuda   # RoTE host
python candidate/scripts/rote_battery.py       --dataset <ds> --seeds 10 --device cuda   # validity battery
```

`sasrec_portability.py` retrains SASRec under the exact Table 2 validation-selected
configurations (its `FLAGS` dict), so its base rows reproduce Table 2. The battery runs
the clock-only, locked-configuration, and timestamp-shuffle checks reported in the text.

### Table 5 and Figure 3 (where the clock helps: four placements)

```bash
python candidate/scripts/stages_fourway.py --dataset <ds> --seeds 10 --device cuda
python figures/fig_placement.py   # reads artifacts/placement/*.json
```

The frozen per-dataset placement results used by the figure ship in
`artifacts/placement/`.

### Table 6 (timestamp-shuffle control)

```bash
python candidate/scripts/shuffle_control_ramsh.py --dataset <ds> --seeds 10 --device cuda
```

### Figure 4 (popularity-only control)

```bash
python candidate/scripts/pop_only_baseline.py --dataset <ds>
python figures/fig_poponly.py
```

### Section 4.6 factorial ablation

The full 2x2 factorial with confidence intervals ships as JSON in
`artifacts/factorial/`. The arms are produced by `main_table.py` (candidate on and off)
and the input-side toggle in the backbone (`--t_mode`).

### Simple re-ranker decomposition (Section 4.5)

```bash
python candidate/scripts/simple_reranker.py --dataset <ds> --seeds 10 --device cuda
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
- `candidate/scripts` and `src` contain modules with identical names (`data.py`,
  `trainer.py`, and so on). Scripts manage `sys.path` themselves. Run everything from
  the repository root.
