"""TALE Benchmark: Run multiple experiments with different seeds.

Note: TALE is a non-neural method, so results may vary only due to
      random sampling in evaluation (if any).

Usage:
    python benchmark.py --dataset ml-1m --runs 3
"""
import sys
import os
import torch
import random
import numpy as np

# Add parent directory for shared utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import setup_logging

from config import get_config
from data import get_data
from model import TALE
from evaluator import evaluate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_single(args, run_idx):
    """Run a single experiment and return test metrics."""
    seed = args.seed + run_idx
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"Run {run_idx + 1}/{args.runs} (seed={seed})")
    print('='*60)

    dataset_info = get_data(args)

    model = TALE(dataset_info['num_items'], args)
    model.build_similarity_matrix(
        dataset_info['user_train'],
        dataset_info['user_train_ts'],
        dataset_info['item_popularity']
    )

    # Validation
    val_results = evaluate(model, dataset_info, args)
    print(f"Val NDCG@10={val_results['ndcg@10']:.4f}, HR@10={val_results['hr@10']:.4f}")

    # Test
    test_results = evaluate(model, dataset_info, args, user_eval=dataset_info['user_test'])

    B, E = "\033[1m", "\033[0m"
    print(f"{B}Test: NDCG@10={test_results['ndcg@10']:.4f}, HR@10={test_results['hr@10']:.4f}{E}")

    return {
        'ndcg': {5: test_results['ndcg@5'], 10: test_results['ndcg@10'], 20: test_results['ndcg@20']},
        'hr': {5: test_results['hr@5'], 10: test_results['hr@10'], 20: test_results['hr@20']},
        'recall': {5: test_results['recall@5'], 10: test_results['recall@10'], 20: test_results['recall@20']},
        'best_epoch': 0  # TALE has no training
    }


def aggregate_results(all_results):
    metrics = {}
    for metric_name in ['ndcg', 'hr', 'recall']:
        for k in [5, 10, 20]:
            values = [r[metric_name][k] for r in all_results]
            metrics[f'{metric_name}@{k}'] = {'mean': np.mean(values), 'std': np.std(values), 'values': values}
    metrics['epochs'] = {'mean': 0, 'values': [0] * len(all_results)}
    return metrics


def print_results(metrics, args):
    print(f"\n{'='*70}")
    print(f"BENCHMARK RESULTS ({args.runs} runs): TALE | {args.dataset}")
    print('='*70)

    print(f"\n{'Metric':<12} {'Mean':>10} {'Std':>10} {'Values'}")
    print('-'*60)

    for k in [5, 10, 20]:
        for metric in ['hr', 'ndcg', 'recall']:
            name = f'{metric}@{k}'
            m = metrics[name]
            values_str = ', '.join([f'{v:.4f}' for v in m['values']])
            print(f"{name:<12} {m['mean']:>10.4f} {m['std']:>10.4f}   [{values_str}]")
        if k != 20:
            print('-'*60)

    hr10, ndcg10 = metrics['hr@10'], metrics['ndcg@10']
    print(f"\n--- LaTeX format ---")
    print(f"{hr10['mean']:.4f}$\\pm${hr10['std']:.4f} & {ndcg10['mean']:.4f}$\\pm${ndcg10['std']:.4f}")
    print(f"\n--- Compact ---")
    print(f"HR@10: {hr10['mean']:.4f} +/- {hr10['std']:.4f}, NDCG@10: {ndcg10['mean']:.4f} +/- {ndcg10['std']:.4f}")
    print(f"\n--- Command ---")
    print(f"python {' '.join(sys.argv)}")


def main():
    args = get_config()
    log_path, logger = setup_logging(args, 'tale')

    print("TALE: Temporal Linear Item-Item Model (non-neural)")

    # TALE is deterministic (closed-form solution), multiple runs give identical results
    if args.runs > 1:
        print(f"Note: TALE is deterministic, forcing runs=1 (requested {args.runs})")
        args.runs = 1

    print(f"Running {args.runs} experiment")

    try:
        all_results = []
        for run_idx in range(args.runs):
            result = run_single(args, run_idx)
            all_results.append(result)

        metrics = aggregate_results(all_results)
        print_results(metrics, args)
    finally:
        logger.close()
        print(f"Log saved to: {log_path}")


if __name__ == '__main__':
    main()
