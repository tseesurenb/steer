"""TiCoSeRec main entry point."""
import os
import copy
import random
import numpy as np
import torch

from config import get_config
from data import get_data_loaders
from models import SASRec
from trainer import Trainer
from evaluator import evaluate, print_results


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


def main():
    args = get_config()
    set_seed(args.seed)
    device = get_device(args.device)

    print(f"TiCoSeRec | Dataset: {args.dataset} | Device: {device}")
    print(f"Epochs: {args.epochs} | LR: {args.lr} | Batch: {args.batch_size}")
    print("=" * 60)

    # Load data
    train_loader, dataset_info = get_data_loaders(args)

    # Initialize model
    model = SASRec(args).to(device)
    trainer = Trainer(model, train_loader, args, device)

    # Training with validation
    best_ndcg, best_epoch, best_model = 0.0, 0, None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | ", end="")
            print(f"HR@10: {results['hr@10']:.4f} | NDCG@10: {results['ndcg@10']:.4f}")

            if results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_epoch = epoch
                best_model = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Load best model and test
    if best_model:
        model.load_state_dict(best_model)
    print(f"\nBest epoch: {best_epoch} (NDCG@10: {best_ndcg:.4f})")

    # Final test
    print("\n" + "=" * 60)
    print("Test Results:")
    test_results = evaluate(model, dataset_info, args, device,
                           user_eval=dataset_info['user_test'])
    print_results(test_results)


if __name__ == '__main__':
    main()
