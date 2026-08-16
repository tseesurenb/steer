"""Data loading with temporal split for TiCoSeRec."""
import os
import copy
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from scipy.sparse import csr_matrix

# Import augmentation (local)
from data_augmentation_time import Random as RandomAugment
from models import OfflineItemSimilarity


def load_data(data_path):
    """Load data file with timestamps."""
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
    """Split by temporal cutoff - MUST match across all baselines."""
    all_ts = [ts for ts_list in user_ts.values() for ts in ts_list]
    min_time, max_time = min(all_ts), max(all_ts)
    time_range = max_time - min_time
    val_cutoff = min_time + train_ratio * time_range
    test_cutoff = min_time + (train_ratio + val_ratio) * time_range

    user_train, user_val, user_test = {}, {}, {}
    user_train_ts = {}

    for user_id in user_items:
        items = user_items[user_id]
        timestamps = user_ts[user_id]

        train_items = [item for item, ts in zip(items, timestamps) if ts < val_cutoff]
        train_ts = [ts for ts in timestamps if ts < val_cutoff]
        val_items = [item for item, ts in zip(items, timestamps) if val_cutoff <= ts < test_cutoff]
        test_items = [item for item, ts in zip(items, timestamps) if ts >= test_cutoff]

        if train_items:
            user_train[user_id] = train_items
            user_train_ts[user_id] = train_ts
            user_val[user_id] = val_items
            user_test[user_id] = test_items

    # Filter cold items
    train_items_set = {item for seq in user_train.values() for item in seq}
    for user_id in user_val:
        user_val[user_id] = [i for i in user_val[user_id] if i in train_items_set]
    for user_id in user_test:
        user_test[user_id] = [i for i in user_test[user_id] if i in train_items_set]

    return user_train, user_val, user_test, user_train_ts


def build_train_matrix(user_train, num_users, num_items):
    """Build sparse matrix for filtering in evaluation."""
    row, col, data = [], [], []
    for user_id, items in user_train.items():
        for item in items:
            row.append(user_id)
            col.append(item)
            data.append(1)
    return csr_matrix((data, (row, col)), shape=(num_users + 1, num_items + 1))


class SeqDatasetWithAugment(Dataset):
    """Sequence dataset with time-aware augmentation for TiCoSeRec."""

    def __init__(self, user_train, user_train_ts, maxlen, num_items, args, similarity_model=None):
        self.user_train = user_train
        self.user_train_ts = user_train_ts
        self.maxlen = maxlen
        self.num_items = num_items
        self.args = args
        self.user_list = sorted(user_train.keys())
        self.user_pos_set = {u: set(items) for u, items in user_train.items()}

        # Initialize augmenter
        if similarity_model is not None:
            self.augmenter = RandomAugment(args, similarity_model)
        else:
            self.augmenter = None

    def _pad(self, seq, dtype=np.int64):
        seq = list(seq)[-self.maxlen:] if len(seq) > self.maxlen else list(seq)
        pad_len = self.maxlen - len(seq)
        return np.array([0] * pad_len + seq, dtype=dtype)

    def _sample_neg(self, user_id):
        """Vectorized negative sampling with rejection."""
        pos_set = self.user_pos_set[user_id]
        n_pos = len(pos_set)

        # If user has very few positives, simple rejection is fast enough
        if n_pos < self.num_items * 0.1:
            # Oversample then filter - much faster than while loop
            neg = np.random.randint(1, self.num_items + 1, size=self.maxlen * 2)
            neg = neg[~np.isin(neg, list(pos_set))][:self.maxlen]
            # Fill remaining if needed (rare case)
            while len(neg) < self.maxlen:
                extra = np.random.randint(1, self.num_items + 1, size=self.maxlen)
                extra = extra[~np.isin(extra, list(pos_set))]
                neg = np.concatenate([neg, extra])[:self.maxlen]
            return neg.astype(np.int64)
        else:
            # For users with many positives, sample from negative pool
            all_items = np.arange(1, self.num_items + 1)
            neg_pool = all_items[~np.isin(all_items, list(pos_set))]
            return np.random.choice(neg_pool, size=self.maxlen, replace=True).astype(np.int64)

    def __len__(self):
        return len(self.user_list)

    def __getitem__(self, index):
        user_id = self.user_list[index]
        items = self.user_train[user_id]
        timestamps = self.user_train_ts[user_id]

        # Original sequence for recommendation
        seq = self._pad(items[:-1])
        pos = self._pad(items[1:])
        neg = self._sample_neg(user_id)

        # Augmented sequences for contrastive learning
        aug_seqs = []
        if self.augmenter is not None and len(items) > 1:
            for _ in range(2):  # Two augmented views
                aug_items = self.augmenter(items[:-1], timestamps[:-1])
                aug_seq = self._pad(aug_items)
                aug_seqs.append(torch.LongTensor(aug_seq))
        else:
            # No augmentation - use original
            aug_seqs = [torch.LongTensor(seq), torch.LongTensor(seq)]

        return (
            torch.LongTensor([user_id]),
            torch.LongTensor(seq),
            torch.LongTensor(pos),
            torch.LongTensor(neg),
            aug_seqs
        )


def collate_fn(batch):
    """Custom collate for augmented sequences."""
    user_ids = torch.cat([b[0] for b in batch])
    seqs = torch.stack([b[1] for b in batch])
    pos = torch.stack([b[2] for b in batch])
    neg = torch.stack([b[3] for b in batch])

    # Augmented views
    aug_view1 = torch.stack([b[4][0] for b in batch])
    aug_view2 = torch.stack([b[4][1] for b in batch])

    return user_ids, seqs, pos, neg, [aug_view1, aug_view2]


def create_similarity_model(user_train, args, data_dir):
    """Create item similarity model for augmentation."""
    # Create temp file for similarity computation
    temp_file = os.path.join(data_dir, f'{args.dataset}_train.txt')
    with open(temp_file, 'w') as f:
        for user_id, items in sorted(user_train.items()):
            # Format: user_id item1 item2 ... (last 3 for val/test placeholder)
            items_str = ' '.join(map(str, items))
            f.write(f"{user_id} {items_str} 0 0 0\n")

    similarity_path = os.path.join(data_dir, f'{args.dataset}_{args.similarity_model_name}_similarity.pkl')

    similarity_model = OfflineItemSimilarity(
        data_file=temp_file,
        similarity_path=similarity_path,
        model_name=args.similarity_model_name,
        dataset_name=args.dataset
    )

    return similarity_model


def get_data_loaders(args):
    """Load data and create data loaders."""
    data_path = os.path.join(args.data_dir, args.dataset, f'{args.dataset}-time.txt')
    user_items, num_users, num_items, user_ts = load_data(data_path)
    user_train, user_val, user_test, user_train_ts = temporal_split(
        user_items, user_ts, args.train_ratio, args.val_ratio)

    train_n = sum(len(s) for s in user_train.values())
    val_n = sum(len(s) for s in user_val.values())
    test_n = sum(len(s) for s in user_test.values())
    print(f"Data: {num_users:,} users, {num_items:,} items | Train: {train_n:,}, Val: {val_n:,}, Test: {test_n:,}")

    # Build train matrix for evaluation
    train_matrix = build_train_matrix(user_train, num_users, num_items)

    # Create similarity model for augmentation
    data_dir = os.path.dirname(data_path)
    try:
        similarity_model = create_similarity_model(user_train, args, data_dir)
    except Exception as e:
        print(f"Warning: Could not create similarity model: {e}")
        print("Continuing without augmentation...")
        similarity_model = None

    # Update args with data info
    args.item_size = num_items + 1
    args.train_matrix = train_matrix

    train_dataset = SeqDatasetWithAugment(
        user_train, user_train_ts, args.max_seq_length, num_items, args, similarity_model
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )

    return train_loader, {
        'user_train': user_train,
        'user_train_ts': user_train_ts,
        'user_val': user_val,
        'user_test': user_test,
        'num_users': num_users,
        'num_items': num_items,
        'train_matrix': train_matrix,
    }
