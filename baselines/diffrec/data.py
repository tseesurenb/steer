"""Data loading with temporal split for DiffRec."""
import os
import numpy as np
import torch
import scipy.sparse as sp
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict


def load_data(data_path):
    """Load data file with format: UserID ItemID Timestamp [optional columns]"""
    user_items = defaultdict(list)
    user_ts = defaultdict(list)
    num_users, num_items = 0, 0

    with open(data_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            user, item, ts = int(parts[0]), int(parts[1]), int(parts[2])
            user_items[user].append(item)
            user_ts[user].append(ts)
            num_users = max(num_users, user)
            num_items = max(num_items, item)

    return user_items, num_users, num_items, user_ts


def temporal_split(user_items, user_ts, train_ratio, val_ratio):
    """Split data by temporal cutoff into train/val/test."""
    all_ts = [ts for ts_list in user_ts.values() for ts in ts_list]
    if not all_ts:
        raise ValueError("No timestamp data found")

    min_time, max_time = min(all_ts), max(all_ts)
    time_range = max_time - min_time
    val_cutoff = min_time + train_ratio * time_range
    test_cutoff = min_time + (train_ratio + val_ratio) * time_range

    user_train, user_val, user_test = {}, {}, {}

    for user_id in user_items:
        if user_id not in user_ts:
            continue

        items = user_items[user_id]
        timestamps = user_ts[user_id]

        train_items = [item for item, ts in zip(items, timestamps) if ts < val_cutoff]
        val_items = [item for item, ts in zip(items, timestamps) if val_cutoff <= ts < test_cutoff]
        test_items = [item for item, ts in zip(items, timestamps) if ts >= test_cutoff]

        if train_items:
            user_train[user_id] = train_items
            user_val[user_id] = val_items
            user_test[user_id] = test_items

    # Filter cold items from val and test
    train_items_set = {item for seq in user_train.values() for item in seq}
    for user_id in user_val:
        user_val[user_id] = [i for i in user_val[user_id] if i in train_items_set]
    for user_id in user_test:
        user_test[user_id] = [i for i in user_test[user_id] if i in train_items_set]

    return user_train, user_val, user_test


def build_interaction_matrix(user_train, num_users, num_items):
    """Build sparse user-item interaction matrix for DiffRec."""
    rows, cols = [], []
    for user_id, items in user_train.items():
        for item in items:
            rows.append(user_id)
            cols.append(item)

    data = np.ones(len(rows), dtype=np.float32)
    matrix = sp.csr_matrix((data, (rows, cols)), shape=(num_users + 1, num_items + 1))
    return matrix


class DiffRecDataset(Dataset):
    """Dataset for DiffRec training - returns user interaction vectors."""

    def __init__(self, interaction_matrix):
        self.data = torch.FloatTensor(interaction_matrix.toarray())

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        return self.data[index]


def get_data_loaders(args):
    """Load data and create data loaders."""
    data_path = os.path.join(args.data_dir, args.dataset, f'{args.dataset}-time.txt')
    user_items, num_users, num_items, user_ts = load_data(data_path)
    user_train, user_val, user_test = temporal_split(
        user_items, user_ts, args.train_ratio, args.val_ratio)

    # Build interaction matrix
    train_matrix = build_interaction_matrix(user_train, num_users, num_items)

    # Print summary
    train_n = sum(len(s) for s in user_train.values())
    val_n = sum(len(s) for s in user_val.values())
    test_n = sum(len(s) for s in user_test.values())
    print(f"Data: {num_users:,} users, {num_items:,} items | Train: {train_n:,}, Val: {val_n:,}, Test: {test_n:,}")

    train_dataset = DiffRecDataset(train_matrix)

    # DataLoader optimizations
    num_workers = getattr(args, 'num_workers', 4)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    return train_loader, {
        'user_train': user_train,
        'user_val': user_val,
        'user_test': user_test,
        'num_users': num_users,
        'num_items': num_items,
        'train_matrix': train_matrix,
    }
