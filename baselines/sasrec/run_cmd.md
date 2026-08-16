# SASRec Run Commands

Based on the original paper (ICDM 2018).

## Default Config (optimized for sparse datasets)

```bash
# Default: lr=0.001, dropout=0.2, maxlen=50, dim=64
python benchmark.py --dataset aws-beauty --runs 3
```

## Dataset-Specific Commands

### ML-1M (dense, 163 actions/user)

```bash
python benchmark.py --dataset ml-1m --maxlen 200 --dropout 0.2 --lr 0.001 --runs 3
```

### AWS-Beauty (sparse, 4.4 actions/user)

```bash
python benchmark.py --dataset aws-beauty --maxlen 50 --dropout 0.5 --lr 0.001 --runs 3
```

### AWS-Health (very sparse)

```bash
python benchmark.py --dataset aws-health --maxlen 50 --dropout 0.5 --lr 0.001 --runs 3
```

## Paper Hyperparameters (Table 4)

| Param | Dense (ML-1M) | Sparse (Beauty/Health) |
|-------|---------------|------------------------|
| lr | 0.001 | 0.001 |
| dropout | 0.2 | 0.5 |
| maxlen | 200 | 50 |
| blocks | 2 | 2 |
| heads | 1 | 1 |
| batch_size | 128 | 128 |
| epochs | 201 | 201 |

## Notes

- Paper runs fixed 201 epochs without early stopping
- Our implementation uses NDCG@10 for model selection
- Shared item embedding between input and prediction layer
