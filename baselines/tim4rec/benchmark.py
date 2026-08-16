"""TiM4Rec Benchmark: Run multiple times with different seeds.

Usage:
    python benchmark.py --dataset ml-1m --runs 5
    python benchmark.py --dataset aws-beauty --runs 5 --epochs 200
"""
import os
import sys
import copy
import random
import argparse
import numpy as np
import torch
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import get_data_loaders
from model import TiM4Rec
from evaluator import evaluate, print_results

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(_SCRIPT_DIR, '..', '..', 'data', 'gold')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg):
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_arg)


def run_once(args, device, seed):
    """Run one training session and return test results."""
    set_seed(seed)

    train_loader, dataset_info = get_data_loaders(args)
    model = TiM4Rec(dataset_info['num_items'], args).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.l2_decay)

    best_ndcg = 0.0
    best_model = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss = model.compute_loss(batch, device)
            loss.backward()
            optimizer.step()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            marker = ''

            if epoch >= args.warmup and results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_model = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience_counter = 0
                marker = '*'
            else:
                patience_counter += 1

            print(f"    Epoch {epoch:3d}: HR@10={results['hr@10']:.4f}, "
                  f"NDCG@10={results['ndcg@10']:.4f}{marker}")

            if args.patience and patience_counter >= args.patience:
                print(f"    Early stop at epoch {epoch}")
                break

    # Test
    if best_model is not None:
        model.load_state_dict(best_model)

    test_results = evaluate(model, dataset_info, args, device,
                            user_eval=dataset_info['user_test'])
    test_results['best_epoch'] = best_epoch

    return test_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ml-1m')
    parser.add_argument('--data_dir', type=str, default=_DEFAULT_DATA_DIR)
    parser.add_argument('--split', type=int, nargs=3, default=[90, 5, 5])
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--device', type=str, default='auto')

    # Model hyperparameters
    parser.add_argument('--maxlen', type=int, default=50)
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.4)
    parser.add_argument('--time_dropout', type=float, default=0.0)

    # SSD hyperparameters
    parser.add_argument('--d_state', type=int, default=32)
    parser.add_argument('--d_conv', type=int, default=4)
    parser.add_argument('--expand', type=int, default=2)
    parser.add_argument('--head_dim', type=int, default=32)
    parser.add_argument('--chunk_size', type=int, default=32)
    parser.add_argument('--norm_eps', type=float, default=1e-5)
    parser.add_argument('--is_ffn', action='store_true', default=True)
    parser.add_argument('--is_time', action='store_true', default=True)
    parser.add_argument('--p2p_residual', action='store_true', default=True)
    parser.add_argument('--is_kai_ming_init', action='store_true', default=False)

    # Training
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--l2_decay', type=float, default=0.0)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # Set split ratios
    args.train_ratio = args.split[0] / 100.0
    args.val_ratio = args.split[1] / 100.0

    device = get_device(args.device)
    print(f"TiM4Rec Benchmark: {args.dataset}")
    print(f"Device: {device}")
    print(f"Runs: {args.runs}")
    print("=" * 60)

    all_results = []
    for run in range(args.runs):
        seed = args.seed + run
        print(f"\nRun {run + 1}/{args.runs} (seed={seed})")
        results = run_once(args, device, seed)
        all_results.append(results)
        print(f"  HR@10={results['hr@10']:.4f}, NDCG@10={results['ndcg@10']:.4f}, "
              f"Epoch={results['best_epoch']}")

    # Summary
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    metrics = ['hr@5', 'hr@10', 'hr@20', 'ndcg@5', 'ndcg@10', 'ndcg@20']
    for metric in metrics:
        values = [r[metric] for r in all_results]
        mean = np.mean(values)
        std = np.std(values)
        print(f"{metric.upper():>10}: {mean:.4f} +/- {std:.4f}")

    epochs = [r['best_epoch'] for r in all_results]
    print(f"{'EPOCH':>10}: {np.mean(epochs):.1f} +/- {np.std(epochs):.1f}")


if __name__ == '__main__':
    main()
