# TGCL4SR Run Commands

Based on the original paper (AAAI 2024).

## Default Config (optimized for sparse datasets)

```bash
# Default settings match paper for Amazon-style datasets
python benchmark.py --dataset aws-beauty --runs 3
```

## Dataset-Specific Commands

### AWS-Beauty (sparse, ~9 actions/user)

```bash
python benchmark.py --dataset aws-beauty \
    --a 100 --sigma 0.1 --tau 0.5 --tau_p 0.5 \
    --lambda1 1.0 --lambda2 0.1 --runs 3
```

### AWS-Health (very sparse)

```bash
python benchmark.py --dataset aws-health \
    --a 100 --sigma 0.1 --tau 0.5 --tau_p 0.5 \
    --lambda1 1.0 --lambda2 0.1 --runs 3
```

### ML-1M (dense, 165 actions/user - not in paper)

```bash
# Dense datasets may need different tuning:
# - Higher 'a' for longer sequences
# - Lower lambda1 (less contrastive learning needed)
# - Higher sigma (more robust to time noise)
python benchmark.py --dataset ml-1m \
    --a 200 --sigma 0.3 --tau 0.5 --tau_p 0.5 \
    --lambda1 0.5 --lambda2 0.1 --runs 3
```

## Paper Hyperparameters (Section 5.1)

### Fixed (all datasets)

| Param | Value | Description |
|-------|-------|-------------|
| dim | 64 | Embedding dimension |
| maxlen | 50 | Max sequence length |
| num_heads | 2 | Attention heads |
| num_tit_layers | 2 | TiTConv layers |
| num_seq_layers | 2 | Sequence encoder layers |
| num_graph_layers (M) | 2 | Subgraph sample depth |
| num_neighbors (N) | 20 | Neighbors per node |
| c | 60000 | Time position offset |
| disturb_p | 0.5 | Perturbation probability |
| batch_size | 1024 | (we use 256 for memory) |
| dropout | 0.2 | |

### Tuned per dataset

| Param | Search Range | Description |
|-------|--------------|-------------|
| a | {50, 100, 200, 400} | Log time scale |
| sigma (σ) | [0.01, 1] | Time perturbation std |
| tau (τ) | [0.1, 1] | SGCL temperature |
| tau_p (τ') | [0.1, 1] | DGCL temperature |
| lambda1 (λ1) | [0.25, 1.5] | TGCL loss weight |
| lambda2 (λ2) | {0.05, 0.1, 0.2, 0.3, 0.5} | MMD loss weight |

## Paper Results (Table 2)

| Dataset | HR@10 | NDCG@10 |
|---------|-------|---------|
| Beauty | 0.0946 | 0.0557 |
| Games | 0.1572 | 0.0884 |
| CDs | 0.1119 | 0.0652 |

## Notes

- Paper uses full-ranking evaluation (not sampled negatives)
- Paper batch_size=1024 requires ~40GB GPU memory with full graph
- Our default batch_size=256 is more practical
- ML-1M not tested in paper - configs are extrapolated
- Complex model: TITG + TiTConv + Temporal Seq + Contrastive Learning
