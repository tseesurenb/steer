"""Data loading with temporal split for TiM4Rec."""
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict


def worker_init_fn(worker_id):
    """Seed each DataLoader worker for reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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
    user_train_ts, user_val_ts, user_test_ts = {}, {}, {}

    for user_id in user_items:
        if user_id not in user_ts:
            continue

        items = user_items[user_id]
        timestamps = user_ts[user_id]

        train_items, train_ts = [], []
        val_items, val_ts = [], []
        test_items, test_ts = [], []

        for item, ts in zip(items, timestamps):
            if ts < val_cutoff:
                train_items.append(item)
                train_ts.append(ts)
            elif ts < test_cutoff:
                val_items.append(item)
                val_ts.append(ts)
            else:
                test_items.append(item)
                test_ts.append(ts)

        if train_items:
            user_train[user_id] = train_items
            user_train_ts[user_id] = train_ts
            user_val[user_id] = val_items
            user_val_ts[user_id] = val_ts
            user_test[user_id] = test_items
            user_test_ts[user_id] = test_ts

    # Filter cold items from val and test
    train_items_set = {item for seq in user_train.values() for item in seq}
    for user_id in user_val:
        filtered_items, filtered_ts = [], []
        for item, ts in zip(user_val[user_id], user_val_ts[user_id]):
            if item in train_items_set:
                filtered_items.append(item)
                filtered_ts.append(ts)
        user_val[user_id] = filtered_items
        user_val_ts[user_id] = filtered_ts

    for user_id in user_test:
        filtered_items, filtered_ts = [], []
        for item, ts in zip(user_test[user_id], user_test_ts[user_id]):
            if item in train_items_set:
                filtered_items.append(item)
                filtered_ts.append(ts)
        user_test[user_id] = filtered_items
        user_test_ts[user_id] = filtered_ts

    return (user_train, user_val, user_test,
            user_train_ts, user_val_ts, user_test_ts)


class SequentialDataset(Dataset):
    """Sequential dataset with timestamps for TiM4Rec."""

    def __init__(self, user_seqs, user_ts, num_items, maxlen, mode='train'):
        self.user_seqs = user_seqs
        self.user_ts = user_ts
        self.num_items = num_items
        self.maxlen = maxlen
        self.mode = mode

        # Build samples
        self.samples = []
        for user_id, items in user_seqs.items():
            ts_list = user_ts.get(user_id, list(range(len(items))))
            if mode == 'train':
                # For training: create samples for each position
                for i in range(1, len(items)):
                    seq = items[:i]
                    seq_ts = ts_list[:i]
                    target = items[i]
                    self.samples.append((user_id, seq, seq_ts, target))
            else:
                # For eval: use full sequence
                self.samples.append((user_id, items, ts_list, None))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        user_id, seq, seq_ts, target = self.samples[idx]

        # Pad/truncate sequence
        seq_len = min(len(seq), self.maxlen)
        padded_seq = [0] * (self.maxlen - seq_len) + seq[-self.maxlen:]
        padded_ts = [0] * (self.maxlen - seq_len) + seq_ts[-self.maxlen:]

        result = {
            'user_id': user_id,
            'item_seq': torch.LongTensor(padded_seq),
            'timestamp_list': torch.FloatTensor(padded_ts),
            'item_seq_len': seq_len,
        }

        if target is not None:
            result['target'] = target

        return result


def collate_fn(batch):
    """Collate function for DataLoader."""
    result = {
        'user_id': torch.LongTensor([b['user_id'] for b in batch]),
        'item_seq': torch.stack([b['item_seq'] for b in batch]),
        'timestamp_list': torch.stack([b['timestamp_list'] for b in batch]),
        'item_seq_len': torch.LongTensor([b['item_seq_len'] for b in batch]),
    }
    if 'target' in batch[0]:
        result['target'] = torch.LongTensor([b['target'] for b in batch])
    return result


def get_data_loaders(args):
    """Load data and create data loaders."""
    data_path = os.path.join(args.data_dir, args.dataset, f'{args.dataset}-time.txt')
    user_items, num_users, num_items, user_ts = load_data(data_path)

    (user_train, user_val, user_test,
     user_train_ts, user_val_ts, user_test_ts) = temporal_split(
        user_items, user_ts, args.train_ratio, args.val_ratio)

    # Print summary
    train_n = sum(len(s) for s in user_train.values())
    val_n = sum(len(s) for s in user_val.values())
    test_n = sum(len(s) for s in user_test.values())
    print(f"Data: {num_users:,} users, {num_items:,} items | "
          f"Train: {train_n:,}, Val: {val_n:,}, Test: {test_n:,}")

    train_dataset = SequentialDataset(
        user_train, user_train_ts, num_items, args.maxlen, mode='train')
    # Use generator for reproducible shuffling
    g = torch.Generator()
    g.manual_seed(getattr(args, 'seed', 42))
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=8,
        worker_init_fn=worker_init_fn, generator=g)

    return train_loader, {
        'user_train': user_train,
        'user_val': user_val,
        'user_test': user_test,
        'user_train_ts': user_train_ts,
        'user_val_ts': user_val_ts,
        'user_test_ts': user_test_ts,
        'num_users': num_users,
        'num_items': num_items,
    }
