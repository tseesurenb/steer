"""TiCoSeRec Evaluator - Optimized with batched evaluation."""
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


def evaluate(model, dataset_info, args, device, user_eval=None, batch_size=256):
    """Evaluate model on validation/test set with batched inference."""
    model.eval()

    user_train = dataset_info['user_train']
    user_eval = user_eval or dataset_info['user_val']
    train_matrix = dataset_info['train_matrix']

    # Get all item embeddings once
    item_embs = model.item_embedding.weight.detach()

    # Prepare user data
    valid_users = [u for u in user_eval if user_eval[u] and user_train.get(u)]
    if not valid_users:
        return {f'{m}@{k}': 0.0 for m in ['hr', 'ndcg', 'recall'] for k in args.topk}

    max_k = max(args.topk)
    results = {f'hr@{k}': 0.0 for k in args.topk}
    results.update({f'ndcg@{k}': 0.0 for k in args.topk})
    results.update({f'recall@{k}': 0.0 for k in args.topk})

    # Precompute log values for NDCG
    log_positions = 1.0 / np.log2(np.arange(2, max_k + 2))

    with torch.no_grad():
        # Process in batches
        for batch_start in range(0, len(valid_users), batch_size):
            batch_users = valid_users[batch_start:batch_start + batch_size]

            # Prepare sequences for batch
            seqs = []
            for user_id in batch_users:
                train_seq = user_train[user_id]
                seq = train_seq[-args.max_seq_length:]
                pad_len = args.max_seq_length - len(seq)
                seqs.append([0] * pad_len + seq)

            seq_tensor = torch.LongTensor(seqs).to(device)

            # Batch forward pass
            seq_out = model.transformer_encoder(seq_tensor)
            seq_emb = seq_out[:, -1, :]  # [batch, hidden]
            scores = torch.matmul(seq_emb, item_embs.T)  # [batch, n_items]

            # Mask padding item
            scores[:, 0] = -float('inf')

            # Process each user in batch
            scores_np = scores.cpu().numpy()
            for i, user_id in enumerate(batch_users):
                user_scores = scores_np[i].copy()

                # Mask training items
                train_items = train_matrix[user_id].indices
                user_scores[train_items] = -float('inf')

                target_items = user_eval[user_id]
                target_set = set(target_items)
                n_targets = len(target_items)

                # Get top-max_k once (most expensive operation)
                top_k_idx = np.argpartition(user_scores, -max_k)[-max_k:]
                top_k_sorted = top_k_idx[np.argsort(user_scores[top_k_idx])[::-1]]

                # Compute hits vector once
                hits_vec = np.array([1 if item in target_set else 0 for item in top_k_sorted])

                for k in args.topk:
                    hits_at_k = hits_vec[:k]
                    n_hits = hits_at_k.sum()

                    # HR@k
                    results[f'hr@{k}'] += n_hits / min(k, n_targets)

                    # NDCG@k (vectorized)
                    dcg = (hits_at_k * log_positions[:k]).sum()
                    idcg = _get_idcg(n_targets, k)
                    results[f'ndcg@{k}'] += dcg / idcg if idcg > 0 else 0

                    # Recall@k
                    results[f'recall@{k}'] += n_hits / n_targets if n_targets > 0 else 0

    # Average
    n_users = len(valid_users)
    for key in results:
        results[key] /= n_users

    return results


def print_results(results):
    """Print evaluation results."""
    for k in [5, 10, 20]:
        hr = results.get(f'hr@{k}', 0)
        ndcg = results.get(f'ndcg@{k}', 0)
        recall = results.get(f'recall@{k}', 0)
        print(f"  HR@{k}: {hr:.4f}  NDCG@{k}: {ndcg:.4f}  Recall@{k}: {recall:.4f}")
