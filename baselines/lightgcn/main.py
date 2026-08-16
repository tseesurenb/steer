"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.

Reference: He et al., SIGIR 2020

Usage:
    python main.py --dataset ml-1m --epochs 200
"""
import torch
import random
import numpy as np
import copy

from config import get_config
from data import get_data_loaders
from model import LightGCN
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


def main():
    args = get_config()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    train_loader, dataset_info = get_data_loaders(args)

    model = LightGCN(dataset_info['num_users'], dataset_info['num_items'], args).to(device)
    model.set_graph(dataset_info['edge_index'], dataset_info['edge_weight'], device)
    print(f"Model: LightGCN (dim={args.dim}, layers={args.num_layers})")

    trainer = Trainer(model, train_loader, args, device)
    best_ndcg, best_model = 0.0, None

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.6f}, HR@10={results['hr@10']:.6f}")

            if results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_model = copy.deepcopy(model.state_dict())

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: LightGCN | {args.dataset}")
    print("=" * 60)

    if best_model:
        model.load_state_dict(best_model)
    test_results = evaluate(model, dataset_info, args, device, user_eval=dataset_info['user_test'])
    print_results(test_results)


if __name__ == '__main__':
    main()
