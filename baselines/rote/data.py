"""Data loading for TALE."""
import os
from collections import defaultdict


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
    """Split by temporal cutoff."""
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

    train_items_set = {item for seq in user_train.values() for item in seq}
    for user_id in user_val:
        user_val[user_id] = [i for i in user_val[user_id] if i in train_items_set]
    for user_id in user_test:
        user_test[user_id] = [i for i in user_test[user_id] if i in train_items_set]

    # Compute item popularity
    item_popularity = defaultdict(int)
    for items in user_train.values():
        for item in items:
            item_popularity[item] += 1

    return user_train, user_val, user_test, user_train_ts, dict(item_popularity)


def get_data(args):
    """Load and split data."""
    data_path = os.path.join(args.data_dir, args.dataset, f'{args.dataset}-time.txt')
    user_items, num_users, num_items, user_ts = load_data(data_path)
    user_train, user_val, user_test, user_train_ts, item_pop = temporal_split(
        user_items, user_ts, args.train_ratio, args.val_ratio)

    train_n = sum(len(s) for s in user_train.values())
    val_n = sum(len(s) for s in user_val.values())
    test_n = sum(len(s) for s in user_test.values())
    print(f"Data: {num_users:,} users, {num_items:,} items | Train: {train_n:,}, Val: {val_n:,}, Test: {test_n:,}")

    return {
        'user_train': user_train,
        'user_train_ts': user_train_ts,
        'user_val': user_val,
        'user_test': user_test,
        'num_users': num_users,
        'num_items': num_items,
        'item_popularity': item_pop,
    }
