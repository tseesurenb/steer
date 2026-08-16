"""GLINT-RU: Gated Lightweight Intelligent Recurrent Units for Sequential Recommendation.

Reference: Zhang et al., KDD 2025

Usage:
    python main.py --dataset ml-1m --epochs 200
    python main.py --dataset aws-beauty --epochs 200 --wandb
"""
import os
import sys
import random
import copy
import numpy as np
import torch
from datetime import datetime

from config import get_config
from data import get_data_loaders
from model import GLINTRU
from evaluator import evaluate, print_results


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg):
    """Get torch device."""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device_arg)


def main():
    args = get_config()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Initialize wandb
    if args.wandb:
        os.environ['WANDB_SILENT'] = 'true'
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=f"GLINTRU_{args.dataset}",
            config=vars(args),
            dir="/tmp"
        )

    # Load data
    train_loader, dataset_info = get_data_loaders(args)

    # Create model
    num_items = dataset_info['num_items']
    model = GLINTRU(num_items, args).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: GLINT-RU (hidden={args.hidden_size}, layers={args.num_layers}, "
          f"heads={args.n_heads}, loss={args.loss}, params={param_count:,})")

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.l2_decay
    )

    # Training loop
    best_ndcg = 0.0
    best_model = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            user_ids, seq, pos, neg = batch
            seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)

            optimizer.zero_grad()
            loss = model.compute_loss(seq, pos, neg)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches

        # Evaluation
        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={avg_loss:.4f}, "
                  f"Val NDCG@10={results['ndcg@10']:.4f}, HR@10={results['hr@10']:.4f}")

            if args.wandb:
                import wandb
                wandb.log({
                    "epoch": epoch,
                    "loss": avg_loss,
                    "val/ndcg10": results['ndcg@10'],
                    "val/hr10": results['hr@10'],
                })

            # Save best model (after warmup)
            if epoch >= args.warmup and results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_model = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            # Early stopping
            if args.patience and patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Test
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: GLINT-RU | {args.dataset}")
    print("=" * 60)

    if best_model is not None:
        model.load_state_dict(best_model)

    test_results = evaluate(model, dataset_info, args, device,
                            user_eval=dataset_info['user_test'])
    print(f"Best epoch: {best_epoch}")
    print_results(test_results)

    if args.wandb:
        import wandb
        wandb.log({
            "test/ndcg10": test_results['ndcg@10'],
            "test/hr10": test_results['hr@10'],
            "best_epoch": best_epoch,
        })
        run_url = wandb.run.get_url() if wandb.run else None
        wandb.finish(quiet=True)
        if run_url:
            print(f"\nwandb: {run_url}")


if __name__ == '__main__':
    main()
