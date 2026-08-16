"""TALE: Temporal Linear Item-Item Model for Sequential Recommendation.

Reference: WSDM 2025

Usage:
    python main.py --dataset ml-1m
    python main.py --dataset aws-beauty --min_count 5
"""
import random
import numpy as np
import torch
from collections import Counter

from config import get_config
from data import get_data
from model import TALE
from evaluator import evaluate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def filter_by_min_count(user_train, user_train_ts, user_val, user_test, min_count):
    """Filter items with < min_count interactions and remap item IDs."""
    item_counts = Counter()
    for items in user_train.values():
        item_counts.update(items)

    valid_items = {item for item, count in item_counts.items() if count >= min_count}
    old_to_new = {old: new for new, old in enumerate(sorted(valid_items), start=1)}

    new_user_train = {}
    new_user_train_ts = {}
    for user, items in user_train.items():
        ts_list = user_train_ts.get(user, list(range(len(items))))
        new_items = []
        new_ts = []
        for item, ts in zip(items, ts_list):
            if item in old_to_new:
                new_items.append(old_to_new[item])
                new_ts.append(ts)
        if len(new_items) >= 2:
            new_user_train[user] = new_items
            new_user_train_ts[user] = new_ts

    new_user_val = {}
    new_user_test = {}
    for user in new_user_train:
        if user in user_val:
            new_user_val[user] = [old_to_new[i] for i in user_val[user] if i in old_to_new]
        if user in user_test:
            new_user_test[user] = [old_to_new[i] for i in user_test[user] if i in old_to_new]

    return new_user_train, new_user_train_ts, new_user_val, new_user_test, len(valid_items)


def main():
    args = get_config()
    set_seed(args.seed)
    print("TALE: Temporal Linear Item-Item Model")

    dataset_info = get_data(args)

    # Filter items if min_count > 0
    if args.min_count > 0:
        orig_items = dataset_info['num_items']
        user_train, user_train_ts, user_val, user_test, num_items = filter_by_min_count(
            dataset_info['user_train'], dataset_info['user_train_ts'],
            dataset_info['user_val'], dataset_info['user_test'], args.min_count
        )
        dataset_info['user_train'] = user_train
        dataset_info['user_train_ts'] = user_train_ts
        dataset_info['user_val'] = user_val
        dataset_info['user_test'] = user_test
        dataset_info['num_items'] = num_items
        # Recompute item popularity
        item_popularity = {}
        for items in user_train.values():
            for item in items:
                item_popularity[item] = item_popularity.get(item, 0) + 1
        dataset_info['item_popularity'] = item_popularity
        print(f"Filtered items: {orig_items:,} -> {num_items:,} (min_count={args.min_count})")

    model = TALE(dataset_info['num_items'], args)
    model.build_similarity_matrix(
        dataset_info['user_train'],
        dataset_info['user_train_ts'],
        dataset_info['item_popularity']
    )

    # Evaluate
    print("\n" + "=" * 60)
    print(f"VALIDATION: TALE | {args.dataset}")
    print("=" * 60)
    val_results = evaluate(model, dataset_info, args)
    print(f"  NDCG@10={val_results['ndcg@10']:.4f}, HR@10={val_results['hr@10']:.4f}")

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: TALE | {args.dataset}")
    print("=" * 60)
    test_results = evaluate(model, dataset_info, args, user_eval=dataset_info['user_test'])
    print(f"  HR@5={test_results['hr@5']:.4f}, HR@10={test_results['hr@10']:.4f}, HR@20={test_results['hr@20']:.4f}")
    print(f"  NDCG@5={test_results['ndcg@5']:.4f}, NDCG@10={test_results['ndcg@10']:.4f}, NDCG@20={test_results['ndcg@20']:.4f}")


if __name__ == '__main__':
    main()
