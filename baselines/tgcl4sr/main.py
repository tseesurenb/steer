"""TGCL4SR: Temporal Graph Contrastive Learning for Sequential Recommendation.

Reference: AAAI 2024

Usage:
    # First, preprocess to cache subgraphs (run once):
    python preprocess.py --dataset ml-1m --num_samples 10

    # Then train with cached subgraphs (5-10x faster):
    python main.py --dataset ml-1m --epochs 200 --use_cache
"""
import torch
import random
import numpy as np
import copy

from config import get_config
from data import get_data
from model import TGCL4SR
from trainer import TGCL4SRTrainer
from evaluator import evaluate, print_results
from preprocess import load_cache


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

    dataset_info = get_data(args)

    model = TGCL4SR(
        num_items=dataset_info['num_items'],
        num_users=dataset_info['num_users'],
        args=args
    )
    print(f"Model: TGCL4SR (dim={args.dim}, heads={args.num_heads}, tit_layers={args.num_tit_layers})")

    # Load cached subgraphs if available and requested
    cache_data = None
    if args.use_cache:
        cache_data = load_cache(args.dataset, args.num_cache_samples, args.num_graph_layers, args.num_neighbors, args.edge_dropout)
        if cache_data is None:
            print(f"WARNING: Cache not found. Run preprocess.py first:")
            print(f"  python preprocess.py --dataset {args.dataset} --num_samples {args.num_cache_samples} --edge_dropout {args.edge_dropout}")
            print("Falling back to dynamic sampling...")

    trainer = TGCL4SRTrainer(
        model=model,
        args=args,
        device=device,
        user_train=dataset_info['user_train'],
        user_train_ts=dataset_info['user_train_ts'],
        cache_data=cache_data,
    )

    best_ndcg, best_model = 0.0, None

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()

        if epoch % args.eval_every == 0:
            results = evaluate(model, dataset_info, args, device)
            print(f"Epoch {epoch}: Loss={loss:.4f}, Val NDCG@10={results['ndcg@10']:.4f}")

            if results['ndcg@10'] > best_ndcg:
                best_ndcg = results['ndcg@10']
                best_model = copy.deepcopy(model.state_dict())

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: TGCL4SR | {args.dataset}")
    print("=" * 60)

    if best_model:
        model.load_state_dict(best_model)
    test_results = evaluate(model, dataset_info, args, device, user_eval=dataset_info['user_test'])
    print_results(test_results)


if __name__ == '__main__':
    main()
