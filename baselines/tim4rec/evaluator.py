"""Evaluation utilities for TiM4Rec - Optimized with batched evaluation."""
import numpy as np
import torch


# Precompute IDCG values for efficiency
_IDCG_CACHE = {}


def _get_idcg(n, k):
    """Get IDCG for n relevant items at cutoff k (cached)."""
    key = (n, k)
    if key not in _IDCG_CACHE:
        _IDCG_CACHE[key] = sum(1.0 / np.log2(i + 2) for i in range(min(k, n)))
    return _IDCG_CACHE[key]


def evaluate(model, dataset_info, args, device, user_eval=None, max_users=10000, batch_size=256):
    """Evaluate model on validation or test set with batched inference.

    Args:
        model: TiM4Rec model
        dataset_info: dict with user_train, user_val, user_test, etc.
        args: arguments
        device: torch device
        user_eval: dict of user -> items to evaluate (default: user_val)
        max_users: max users to evaluate (for efficiency)
        batch_size: batch size for evaluation

    Returns:
        dict with metrics
    """
    model.eval()

    if user_eval is None:
        user_eval = dataset_info['user_val']

    user_train = dataset_info['user_train']
    user_train_ts = dataset_info['user_train_ts']

    # Filter users with eval items and training data
    eval_users = [u for u in user_eval if user_eval[u] and u in user_train]
    if len(eval_users) > max_users:
        np.random.seed(42)
        eval_users = np.random.choice(eval_users, max_users, replace=False).tolist()

    if not eval_users:
        return {f'{m}@{k}': 0.0 for m in ['hr', 'ndcg', 'recall'] for k in [5, 10, 20]}

    ks = [5, 10, 20]
    max_k = max(ks)
    results = {f'hr@{k}': 0.0 for k in ks}
    results.update({f'ndcg@{k}': 0.0 for k in ks})
    results.update({f'recall@{k}': 0.0 for k in ks})

    # Precompute log values for NDCG
    log_positions = 1.0 / np.log2(np.arange(2, max_k + 2))

    n_evaluated = 0

    with torch.no_grad():
        # Process in batches
        for batch_start in range(0, len(eval_users), batch_size):
            batch_users = eval_users[batch_start:batch_start + batch_size]

            # Prepare batch data
            item_seqs = []
            item_seq_lens = []
            timestamp_lists = []
            train_items_list = []
            ground_truths = []

            for user_id in batch_users:
                seq = user_train[user_id]
                seq_ts = user_train_ts.get(user_id, list(range(len(seq))))

                seq_len = min(len(seq), args.maxlen)
                padded_seq = [0] * (args.maxlen - seq_len) + seq[-args.maxlen:]
                padded_ts = [0] * (args.maxlen - seq_len) + seq_ts[-args.maxlen:]

                item_seqs.append(padded_seq)
                item_seq_lens.append(seq_len)
                timestamp_lists.append(padded_ts)
                train_items_list.append(set(seq))
                ground_truths.append(set(user_eval[user_id]))

            # Batch tensors
            item_seq = torch.LongTensor(item_seqs).to(device)
            item_seq_len = torch.LongTensor(item_seq_lens).to(device)
            timestamp_list = torch.FloatTensor(timestamp_lists).to(device)

            # Batch prediction
            scores = model.predict(item_seq, item_seq_len, timestamp_list)
            scores_np = scores.cpu().numpy()

            # Process each user in batch
            for i, user_id in enumerate(batch_users):
                user_scores = scores_np[i].copy()
                train_items = train_items_list[i]
                ground_truth = ground_truths[i]

                if not ground_truth:
                    continue

                # Mask training items and padding
                for item in train_items:
                    if item < len(user_scores):
                        user_scores[item] = -np.inf
                user_scores[0] = -np.inf

                # Get top-k once
                top_k_items = np.argpartition(user_scores, -max_k)[-max_k:]
                top_k_sorted = top_k_items[np.argsort(user_scores[top_k_items])[::-1]]

                # Compute hits vector once
                hits_vec = np.array([1 if item in ground_truth else 0 for item in top_k_sorted])
                n_targets = len(ground_truth)

                for k in ks:
                    hits_at_k = hits_vec[:k]
                    n_hits = hits_at_k.sum()

                    # HR@k (hit if any item matches)
                    results[f'hr@{k}'] += 1.0 if n_hits > 0 else 0.0

                    # NDCG@k (vectorized)
                    dcg = (hits_at_k * log_positions[:k]).sum()
                    idcg = _get_idcg(n_targets, k)
                    results[f'ndcg@{k}'] += dcg / idcg if idcg > 0 else 0

                    # Recall@k
                    results[f'recall@{k}'] += n_hits / n_targets

                n_evaluated += 1

    # Average
    for key in results:
        results[key] /= max(n_evaluated, 1)

    return results


def print_results(results, prefix=''):
    """Print evaluation results."""
    metrics = ['hr', 'ndcg', 'recall']
    ks = [5, 10, 20]

    for metric in metrics:
        values = [f"{results.get(f'{metric}@{k}', 0.0):.4f}" for k in ks]
        print(f"{prefix}{metric.upper():>6}: " + " | ".join(f"@{k}: {v}" for k, v in zip(ks, values)))
