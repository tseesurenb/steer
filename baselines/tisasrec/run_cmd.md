# TiSASRec Run Commands

Based on the original paper (WSDM 2020).

## Default Config (optimized for AWS-Beauty)

```bash
# Default: lr=0.001, dropout=0.2, maxlen=25, dim=50, time_span=512, l2=0.00005
python benchmark.py --dataset aws-beauty --runs 3
```

## Dataset-Specific Commands

### ML-1M (dense, 163 actions/user)

```bash
python benchmark.py --dataset ml-1m --maxlen 50 --time_span 2048 --runs 3
```

### AWS-Beauty (sparse, 4.4 actions/user)

```bash
python benchmark.py --dataset aws-beauty --maxlen 25 --time_span 512 --runs 3
```

### AWS-Health (very sparse)

```bash
python benchmark.py --dataset aws-health --maxlen 25 --time_span 256 --runs 3
```

## Paper Hyperparameters (Table 3 & Section 4.4)

| Param | ML-1M | Beauty | Health/Game |
|-------|-------|--------|-------------|
| maxlen | 50 | 25 | 25 |
| time_span | 2048 | 512 | 256 |
| l2_decay | 0.00005 | 0.00005 | 0.00005 |
| lr | 0.001 | 0.001 | 0.001 |
| dropout | 0.2 | 0.2 | 0.2 |
| dim | 50 | 50 | 50 |
| blocks | 2 | 2 | 2 |
| batch_size | 128 | 128 | 128 |

## Key Insights from Paper

- **Personalized time intervals**: Divide by shortest interval per user
- **time_span (k)**: Max relative time interval to consider (clipped)
- Dense datasets need larger time_span (2048) vs sparse (256-512)
- Shorter maxlen (25) works better for sparse datasets
- TiSASRec outperforms SASRec by modeling time intervals between items
