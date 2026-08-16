"""SASRec Benchmark: Run multiple experiments with different seeds.

Usage:
    python benchmark.py --dataset ml-1m --runs 3
    python benchmark.py --dataset aws-beauty --runs 5 --epochs 300
"""
import sys
import os
import copy
import torch
import random
import numpy as np

# Add parent directory for shared utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import setup_logging

from config import get_config
from data import get_data_loaders
from model import SASRec
from trainer import Trainer
from evaluator import evaluate


def get_device(device_arg):
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_arg)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_single(args, run_idx, device):
    """Run a single experiment and return test metrics."""
    seed = args.seed + run_idx
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"Run {run_idx + 1}/{args.runs} (seed={seed})")
    print('='*60)

    train_loader, dataset_info = get_data_loaders(args)
    model = SASRec(dataset_info['num_items'], args).to(device)
    trainer = Trainer(model, train_loader, args, device)

    best_ndcg = 0.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.4f}, HR@10={results['hr@10']:.4f}")

            if epoch >= getattr(args, 'warmup', 0) and results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch

    # Test with best model
    if best_state is not None:
        model.load_state_dict(best_state)
    test_results = evaluate(model, dataset_info, args, device, user_eval=dataset_info['user_test'])

    B, E = "\033[1m", "\033[0m"
    print(f"{B}Test (best epoch {best_epoch}): NDCG@10={test_results['ndcg@10']:.4f}, HR@10={test_results['hr@10']:.4f}{E}")

    del model, trainer, best_state
    torch.cuda.empty_cache()

    return {
        'ndcg': {5: test_results['ndcg@5'], 10: test_results['ndcg@10'], 20: test_results['ndcg@20']},
        'hr': {5: test_results['hr@5'], 10: test_results['hr@10'], 20: test_results['hr@20']},
        'recall': {5: test_results['recall@5'], 10: test_results['recall@10'], 20: test_results['recall@20']},
        'best_epoch': best_epoch
    }


def aggregate_results(all_results):
    """Compute mean and std from multiple runs."""
    metrics = {}
    ks = [5, 10, 20]

    for metric_name in ['ndcg', 'hr', 'recall']:
        for k in ks:
            values = [r[metric_name][k] for r in all_results]
            metrics[f'{metric_name}@{k}'] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values
            }

    epochs = [r['best_epoch'] for r in all_results]
    metrics['epochs'] = {'mean': np.mean(epochs), 'values': epochs}
    return metrics


def print_results(metrics, args):
    """Print formatted results table."""
    epochs = metrics['epochs']
    epochs_str = ', '.join([str(int(e)) for e in epochs['values']])

    print(f"\n{'='*70}")
    print(f"BENCHMARK RESULTS ({args.runs} runs): SASRec | {args.dataset}")
    print(f"Best epochs: [{epochs_str}] (avg: {epochs['mean']:.1f})")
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

    # LaTeX format
    print(f"\n--- LaTeX format (HR@10 & NDCG@10) ---")
    hr10 = metrics['hr@10']
    ndcg10 = metrics['ndcg@10']
    print(f"{hr10['mean']:.4f}$\\pm${hr10['std']:.4f} & {ndcg10['mean']:.4f}$\\pm${ndcg10['std']:.4f}")

    # Compact format
    print(f"\n--- Compact format ---")
    print(f"HR@10:   {hr10['mean']:.4f} +/- {hr10['std']:.4f}")
    print(f"NDCG@10: {ndcg10['mean']:.4f} +/- {ndcg10['std']:.4f}")

    print(f"\n--- Command ---")
    print(f"python {' '.join(sys.argv)}")


def main():
    args = get_config()
    log_path, logger = setup_logging(args, 'sasrec')

    device = get_device(args.device)
    print(f"Using device: {device}")
    print(f"Running {args.runs} experiments with seeds {args.seed} to {args.seed + args.runs - 1}")

    try:
        all_results = []
        for run_idx in range(args.runs):
            result = run_single(args, run_idx, device)
            all_results.append(result)

        metrics = aggregate_results(all_results)
        print_results(metrics, args)
    finally:
        logger.close()
        print(f"Log saved to: {log_path}")


if __name__ == '__main__':
    main()
