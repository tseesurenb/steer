"""Data loading with temporal split for SASRec."""
import os
import numpy as np
import torch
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
    """Split data by temporal cutoff into train/val/test.

    Two cutoffs divide the global time range based on train/val/test ratios.
    This MUST match the split logic across all baselines for fair comparison.
    """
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


class SeqDataset(Dataset):
    """Sequence dataset for training."""

    def __init__(self, user_train, maxlen, num_items):
        self.user_train = user_train
        self.maxlen = maxlen
        self.num_items = num_items
        self.user_list = sorted(user_train.keys())
        self.user_pos_set = {u: set(items) for u, items in user_train.items()}

    def _pad(self, seq):
        seq = seq[-self.maxlen:] if len(seq) > self.maxlen else seq
        pad_len = self.maxlen - len(seq)
        return np.array([0] * pad_len + list(seq), dtype=np.int32)

    def _sample_neg(self, user_id):
        pos_set = self.user_pos_set[user_id]
        neg = np.zeros(self.maxlen, dtype=np.int32)
        for i in range(self.maxlen):
            t = np.random.randint(1, self.num_items + 1)
            while t in pos_set:
                t = np.random.randint(1, self.num_items + 1)
            neg[i] = t
        return neg

    def __len__(self):
        return len(self.user_list)

    def __getitem__(self, index):
        user_id = self.user_list[index]
        items = self.user_train[user_id]
        seq = self._pad(items[:-1])
        pos = self._pad(items[1:])
        neg = self._sample_neg(user_id)
        return (torch.LongTensor([user_id]), torch.from_numpy(seq),
                torch.from_numpy(pos), torch.from_numpy(neg))


_printed_datasets = set()  # Track which datasets have been printed

def get_data_loaders(args):
    """Load data and create data loaders."""
    data_path = os.path.join(args.data_dir, args.dataset, f'{args.dataset}-time.txt')
    user_items, num_users, num_items, user_ts = load_data(data_path)
    user_train, user_val, user_test = temporal_split(
        user_items, user_ts, args.train_ratio, args.val_ratio)

    # Print summary only once per dataset
    if args.dataset not in _printed_datasets:
        _printed_datasets.add(args.dataset)
        train_n = sum(len(s) for s in user_train.values())
        val_n = sum(len(s) for s in user_val.values())
        test_n = sum(len(s) for s in user_test.values())
        print(f"Data: {num_users:,} users, {num_items:,} items | Train: {train_n:,}, Val: {val_n:,}, Test: {test_n:,}")

    train_dataset = SeqDataset(user_train, args.maxlen, num_items)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    return train_loader, {
        'user_train': user_train,
        'user_val': user_val,
        'user_test': user_test,
        'num_users': num_users,
        'num_items': num_items,
    }
