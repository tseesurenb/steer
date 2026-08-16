# TiCoSeRec Baseline

## Reference
Dang et al., "Uniform Sequence Better: Time Interval Aware Data Augmentation for Sequential Recommendation", AAAI 2023

## Key Innovation
Time-interval aware data augmentation with 5 operators:
- **Crop**: Extract subsequences with min/max time interval variance
- **Mask**: Mask items with large/small time intervals
- **Reorder**: Shuffle subsequences with min/max variance
- **Insert**: Insert similar items at large/small time interval positions
- **Substitute**: Replace items at large/small time interval positions

Uses contrastive learning (NCELoss) + cross-entropy for training.

## Benchmark (Multiple Runs)

```bash
# ML-1M (3 runs, 100 epochs)
python benchmark.py --dataset ml-1m --epochs 100 --runs 3

# AWS-Beauty (3 runs, 50 epochs)
python benchmark.py --dataset aws-beauty --epochs 50 --runs 3

# AWS-Health (3 runs, 50 epochs)
python benchmark.py --dataset aws-health --epochs 50 --runs 3
```

## Training (Single Run)

```bash
# ML-1M
python main.py --dataset ml-1m --epochs 100

# AWS-Beauty
python main.py --dataset aws-beauty --epochs 50

# AWS-Health
python main.py --dataset aws-health --epochs 50
```

## Hyperparameter Search

```bash
# ML-1M (100 epochs per config)
python search.py --dataset ml-1m --runs 3

# AWS-Beauty (50 epochs per config)
python search.py --dataset aws-beauty --runs 3

# AWS-Health (50 epochs per config)
python search.py --dataset aws-health --runs 3
```

## Search Stages

| Stage | Parameter | Choices |
|-------|-----------|---------|
| 1 | lr | [1e-4, 5e-4, 1e-3] |
| 1 | weight_decay | [0, 1e-5, 1e-4] |
| 2 | dropout | [0.3, 0.5, 0.7] |
| 3 | n_layers | [1, 2, 3] |
| 4 | cf_weight | [0.05, 0.1, 0.2] |
| 4 | temperature | [0.5, 1.0, 2.0] |
| 5 | max_seq_length | [20, 50, 100] |

**Fixed:** `batch_size=512`, `hidden_size=64`

**Epochs:** ML-1M=100, Beauty/Health=50

## File Structure

```
ticoserec/
├── config.py                 # Arguments
├── data.py                   # Data loading with temporal split
├── data_augmentation_time.py # Time-aware augmentation
├── evaluator.py              # Evaluation metrics (HR, NDCG, Recall)
├── main.py                   # Single run entry point
├── benchmark.py              # Multiple runs with mean±std
├── search.py                 # Hyperparameter search
├── models.py                 # SASRec model
├── modules.py                # Transformer encoder, NCELoss
├── trainer.py                # Training logic
├── run_cmd.md                # This file
└── orig/                     # Original code backup
```

## Important Notes
- Uses temporal split (90/5/5) matching other baselines
- Data format: `data/gold/{dataset}/{dataset}-time.txt`
- Loss: Cross-entropy + NCELoss (contrastive)
- Key innovation is data augmentation strategy
