"""Evaluation metrics for DiffRec."""
import torch
import numpy as np

KS = [5, 10, 20]
MAX_K = max(KS)
DISCOUNT = 1.0 / np.log2(np.arange(2, MAX_K + 2))


def _compute_batch_metrics(topk_indices, batch_users, user_test):
    """Compute hits, DCG, IDCG for a batch."""
    batch_hits = {k: [] for k in KS}
    batch_dcg = {k: [] for k in KS}
    batch_idcg = {k: [] for k in KS}
    batch_test_lens = []

    for i, user_id in enumerate(batch_users):
        test_set = set(user_test.get(user_id, []))
        batch_test_lens.append(len(test_set))

        if not test_set:
            for k in KS:
                batch_hits[k].append(0)
                batch_dcg[k].append(0)
                batch_idcg[k].append(0)
            continue

        pred = topk_indices[i]
        for k in KS:
            pred_k = pred[:k]
            hits = sum(1 for item in pred_k if item in test_set)
            batch_hits[k].append(hits)

            relevance = np.array([1.0 if item in test_set else 0.0 for item in pred_k])
            batch_dcg[k].append(np.sum(relevance * DISCOUNT[:k]))
            batch_idcg[k].append(np.sum(DISCOUNT[:min(len(test_set), k)]))

    return batch_hits, batch_dcg, batch_idcg, batch_test_lens


def _aggregate_metrics(hit_counts, dcg_scores, idcg_scores, test_lengths):
    """Aggregate batch metrics into final NDCG, HR, Recall."""
    test_lengths = np.array(test_lengths)
    valid_mask = test_lengths > 0
    n_valid = np.sum(valid_mask)

    results = {}
    for k in KS:
        hits = np.array(hit_counts[k])
        dcg = np.array(dcg_scores[k])
        idcg = np.array(idcg_scores[k])

        if n_valid > 0:
            results[f'hr@{k}'] = np.sum(hits[valid_mask] > 0) / n_valid
            results[f'recall@{k}'] = np.mean(hits[valid_mask] / np.maximum(test_lengths[valid_mask], 1))
            results[f'ndcg@{k}'] = np.mean(dcg[valid_mask] / np.maximum(idcg[valid_mask], 1e-8))
        else:
            results[f'hr@{k}'] = 0.0
            results[f'recall@{k}'] = 0.0
            results[f'ndcg@{k}'] = 0.0

    return results


def _mask_train_items_batched(scores, batch_users, user_train, num_items, device):
    """Efficiently mask training items for a batch using sparse operations."""
    rows, cols = [], []
    for i, uid in enumerate(batch_users):
        train_items = user_train.get(uid, [])
        valid_items = [item for item in train_items if 0 < item <= num_items]
        rows.extend([i] * len(valid_items))
        cols.extend(valid_items)

    if rows:
        row_idx = torch.tensor(rows, dtype=torch.long, device=device)
        col_idx = torch.tensor(cols, dtype=torch.long, device=device)
        scores[row_idx, col_idx] = float('-inf')
    return scores


def evaluate(model, diffusion, dataset_info, args, device, user_eval=None, batch_size=256):
    """Evaluate DiffRec model on validation or test set.

    DiffRec predicts scores for all items, masks history, ranks top-k.

    Args:
        model: Trained DNN model
        diffusion: GaussianDiffusion instance
        dataset_info: Dict with user_train, user_val, user_test, num_items, train_matrix
        args: Config arguments
        device: Device to use
        user_eval: Dict of user -> items to evaluate (default: user_val)
        batch_size: Batch size for evaluation

    Returns:
        Dict with HR@k, NDCG@k, Recall@k for k in [5, 10, 20]
    """
    model.eval()

    if user_eval is None:
        user_eval = dataset_info['user_val']

    user_train = dataset_info['user_train']
    num_items = dataset_info['num_items']
    train_matrix = dataset_info['train_matrix']

    # Filter users with at least one eval item
    eval_users = [u for u in user_eval if user_eval[u] and u in user_train]
    if not eval_users:
        return {f'{m}@{k}': 0.0 for m in ['hr', 'ndcg', 'recall'] for k in KS}

    # Sample users if too many
    max_users = 10000
    if len(eval_users) > max_users:
        np.random.seed(42)
        eval_users = list(np.random.choice(eval_users, max_users, replace=False))

    hit_counts = {k: [] for k in KS}
    dcg_scores = {k: [] for k in KS}
    idcg_scores = {k: [] for k in KS}
    test_lengths = []

    # Convert train matrix to tensor for batch processing
    train_data = torch.FloatTensor(train_matrix.toarray()).to(device)

    with torch.no_grad():
        for batch_start in range(0, len(eval_users), batch_size):
            batch_users = eval_users[batch_start:batch_start + batch_size]
            batch_indices = torch.tensor(batch_users, dtype=torch.long)

            # Get user interaction vectors
            x_start = train_data[batch_indices]  # [batch, num_items+1]

            # Use diffusion to predict scores
            scores = diffusion.p_sample(model, x_start, args.steps, args.sampling_noise)

            # Mask training items (batched - much faster)
            scores = _mask_train_items_batched(scores, batch_users, user_train, num_items, device)

            # Also mask item 0 (padding)
            scores[:, 0] = float('-inf')

            # Get top-k predictions
            _, topk = torch.topk(scores, MAX_K, dim=1)
            topk = topk.cpu().numpy()

            # Compute metrics
            hits, dcg, idcg, lens = _compute_batch_metrics(topk, batch_users, user_eval)
            for k in KS:
                hit_counts[k].extend(hits[k])
                dcg_scores[k].extend(dcg[k])
                idcg_scores[k].extend(idcg[k])
            test_lengths.extend(lens)

    return _aggregate_metrics(hit_counts, dcg_scores, idcg_scores, test_lengths)


def print_results(results):
    """Print evaluation results."""
    print(f"  HR@5={results['hr@5']:.4f}, HR@10={results['hr@10']:.4f}, HR@20={results['hr@20']:.4f}")
    print(f"  NDCG@5={results['ndcg@5']:.4f}, NDCG@10={results['ndcg@10']:.4f}, NDCG@20={results['ndcg@20']:.4f}")
    print(f"  Recall@5={results['recall@5']:.4f}, Recall@10={results['recall@10']:.4f}, Recall@20={results['recall@20']:.4f}")
