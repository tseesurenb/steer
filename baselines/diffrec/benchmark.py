"""DiffRec Benchmark: Run multiple experiments with different seeds.

Usage:
    python benchmark.py --dataset ml-1m --runs 3
    python benchmark.py --dataset aws-beauty --runs 5 --epochs 100
"""
import sys
import os
import copy
import torch
import random
import argparse
import numpy as np
from datetime import datetime

# Add parent directory for shared utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import setup_logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(_SCRIPT_DIR, '..', '..', 'data', 'gold')

from data import get_data_loaders
from model import DNN, GaussianDiffusion, ModelMeanType
from trainer import Trainer
from evaluator import evaluate


def get_config():
    parser = argparse.ArgumentParser(prog="DiffRec Benchmark")

    # Data
    parser.add_argument('--dataset', type=str, default='ml-1m')
    parser.add_argument('--data_dir', type=str, default=_DEFAULT_DATA_DIR)
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5],
                        help='Train/val/test split percentages (must sum to 100)')

    # Model architecture
    parser.add_argument('--dims', type=int, nargs='+', default=[300],
                        help='Hidden dimensions for DNN')
    parser.add_argument('--emb_size', type=int, default=10, help='Timestep embedding size')
    parser.add_argument('--norm', action='store_true', help='Normalize input')
    parser.add_argument('--dropout', type=float, default=0.0)

    # Diffusion parameters
    parser.add_argument('--steps', type=int, default=5, help='Diffusion steps')
    parser.add_argument('--noise_schedule', type=str, default='linear-var')
    parser.add_argument('--noise_scale', type=float, default=0.1)
    parser.add_argument('--noise_min', type=float, default=0.0001)
    parser.add_argument('--noise_max', type=float, default=0.02)
    parser.add_argument('--sampling_noise', action='store_true')
    parser.add_argument('--reweight', action='store_true')

    # Training
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=400)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--l2_decay', type=float, default=0.0)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=3, help='Number of runs')

    # Device and optimizations
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--no_amp', action='store_true', help='Disable automatic mixed precision')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')

    args = parser.parse_args()

    # Validate split
    if sum(args.split) != 100:
        parser.error(f'--split must sum to 100, got {sum(args.split)}')
    args.train_ratio = args.split[0] / 100.0
    args.val_ratio = args.split[1] / 100.0

    return args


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


def build_model_and_diffusion(num_items, args, device):
    """Build DNN model and GaussianDiffusion."""
    in_dims = [num_items + 1] + args.dims
    out_dims = args.dims[::-1] + [num_items + 1]

    model = DNN(
        in_dims=in_dims,
        out_dims=out_dims,
        emb_size=args.emb_size,
        time_type="cat",
        norm=args.norm,
        dropout=args.dropout
    ).to(device)

    diffusion = GaussianDiffusion(
        mean_type=ModelMeanType.START_X,
        noise_schedule=args.noise_schedule,
        noise_scale=args.noise_scale,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        steps=args.steps,
        device=device
    )

    return model, diffusion


def run_single(args, run_idx, device):
    """Run a single experiment and return test metrics."""
    seed = args.seed + run_idx
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"Run {run_idx + 1}/{args.runs} (seed={seed})")
    print('='*60)

    train_loader, dataset_info = get_data_loaders(args)
    num_items = dataset_info['num_items']
    model, diffusion = build_model_and_diffusion(num_items, args, device)
    trainer = Trainer(model, diffusion, train_loader, args, device)

    best_ndcg = 0.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, diffusion, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.4f}, HR@10={results['hr@10']:.4f}")

            if epoch >= getattr(args, 'warmup', 0) and results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch

    # Test with best model
    if best_state is not None:
        model.load_state_dict(best_state)
    test_results = evaluate(model, diffusion, dataset_info, args, device, user_eval=dataset_info['user_test'])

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
    print(f"BENCHMARK RESULTS ({args.runs} runs): DiffRec | {args.dataset}")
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
    log_path, logger = setup_logging(args, 'diffrec')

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
