# PrepRec baseline

**Why:** PrepRec is the closest prior art to the candidate-side method, and any temporal claim
needs a popularity/lifecycle-aware baseline.

Upstream: https://github.com/CrowdDynamicsLab/preprec  ·  arXiv 2401.01497  ·  RecSys 2024

## What to run
1. **PrepRec alone** (their popularity-dynamics representation, trained on our splits).
2. **PrepRec post-hoc interpolation** on our tuned SASRec — their headline mode (+22% NDCG@10 reported).
   This is the DIRECT competitor to our candidate-side re-ranker.

## Protocol (non-negotiable — see ../../TRAIN_EVAL.md)
- our chronological split (train <90%, val 90–95%, test 95–100%), cold items filtered from val/test
- full-ranking NDCG@10, same fixed evaluation user set
- tuned over the SAME joint random-search space and budget as every other model
- 5 seeds, paired significance vs our method

## Honest reporting rule
If PrepRec matches or beats our method, **we report that**. The paper's contribution then rests on the
methodological findings (preprocessing/formulation effects), not on the temporal component itself.
