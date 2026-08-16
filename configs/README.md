# Configurations

Every number in the paper traces to a configuration recorded here or in the files this
README points to.

## Where each model's paper configuration lives

| Model | Source |
|---|---|
| Baselines (Caser, SASRec, TiSASRec, GRU4Rec, LightGCN, DiffRec, PrepRec, GLINT-RU, TALE, RoTE) | `best_configs.py` (the exact benchmark commands) |
| SASRec validation-selected winners (Table 2 rows and the portability rerun) | `FLAGS` dict in `candidate/scripts/sasrec_portability.py` |
| STEER per-dataset tuned configs | `TUNED` (SASRec-protocol) and `TUNED_STEER` dicts in `candidate/scripts/cross_domain_true.py` |
| Candidate side (window and gate grids, combiner protocol) | `candidate/scripts/main_table.py` and `candidate/scripts/ramsh.py` (window grid {7,14,30,60,90,180,365} days, tau_EB grid {0,1,5,20,100}, late-validation slice 92.5–95%) |
| Hyperparameter search records (declared space, sampled configs, validation scores) | `jrs_*.json` in this directory |

## Search records (`jrs_*.json`)

Each JSON holds every sampled configuration and its validation score (screening seeds,
then a multi-seed confirmation of the top configurations). Selection used validation
NDCG@10 only; the test split was scored once with the selected configuration. The
sampled space matches Section 4.3 of the paper: learning rate log-uniform on
[1e-4, 1e-3], dropout uniform on [0.1, 0.7], L2 decay in {0, 1e-4, 1e-3, 1e-2},
sequence length in {10, 20, 35, 50, 100, 200}.

Coverage: `jrs_sasrec_*.json` for all four datasets, `jrs_steer_*.json` for ML-1M and
Beauty. STEER's 30Music and Health configurations were selected on validation by
separate sweeps under the same protocol; the selected commands are recorded in
`TUNED_STEER` in `candidate/scripts/cross_domain_true.py`.
