import torch
import numpy as np

KS = [5, 10, 20]
MAX_K = max(KS)
DISCOUNT = 1.0 / np.log2(np.arange(2, MAX_K + 2))


def _get_valid_users(user_train, user_test, max_users=10000):
    """Get valid users with both train and test data."""
    valid = [u for u in user_train if u in user_test and user_test[u] and user_train[u]]
    if len(valid) > max_users:
        np.random.seed(42)
        valid = list(np.random.choice(valid, max_users, replace=False))
    return valid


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

    ndcg, hr, recall = {}, {}, {}
    for k in KS:
        hits = np.array(hit_counts[k])
        dcg = np.array(dcg_scores[k])
        idcg = np.array(idcg_scores[k])

        if n_valid > 0:
            hr[k] = np.sum(hits[valid_mask] > 0) / n_valid
            recall[k] = np.mean(hits[valid_mask] / np.maximum(test_lengths[valid_mask], 1))
            ndcg[k] = np.mean(dcg[valid_mask] / np.maximum(idcg[valid_mask], 1e-8))
        else:
            hr[k], recall[k], ndcg[k] = 0.0, 0.0, 0.0

    return ndcg, hr, recall


def _per_user_metrics(hit_counts, dcg_scores, idcg_scores, test_lengths, user_order):
    """Build per-user metric vectors (valid users only), aligned across models.

    Returns {'users': [...], 'ndcg@k': np.array, 'hr@k': np.array, 'recall@k': np.array}.
    Order follows user_order (the deterministic valid-user set), filtered to users with
    a non-empty test set — so two models evaluated on the same dataset produce vectors
    aligned index-for-index by user, suitable for a paired test.
    """
    test_lengths = np.array(test_lengths)
    valid = test_lengths > 0
    users = np.array(user_order)[valid]

    out = {'users': users.tolist()}
    for k in KS:
        hits = np.array(hit_counts[k])[valid]
        dcg = np.array(dcg_scores[k])[valid]
        idcg = np.array(idcg_scores[k])[valid]
        tl = test_lengths[valid]
        out[f'ndcg@{k}'] = dcg / np.maximum(idcg, 1e-8)
        out[f'hr@{k}'] = (hits > 0).astype(np.float64)
        out[f'recall@{k}'] = hits / np.maximum(tl, 1)
    return out


def _mask_positive_items(scores, batch_users, user_train, num_items, device):
    """Mask out already-interacted items."""
    for i, user_id in enumerate(batch_users):
        pos = [item - 1 for item in user_train[user_id] if 0 < item <= num_items]
        if pos:
            scores[i, torch.tensor(pos, dtype=torch.long, device=device)] = float('-inf')


def evaluate_fast(model, dataset_info, maxlen, device, batch_size=1024, user_eval=None,
                  max_users=None, chunk=16384, fp16=True):
    """Faster full-ranking eval (streaming top-k over item chunks; optional fp16).

    Identical metric definition to evaluate() — masks train items, ranks vs ALL items, NDCG/HR/Recall@{5,10,20}.
    Never materializes the [users x items] matrix (streams item chunks, keeps a running top-MAX_K per user).
    `max_users` caps the val user subsample (deterministic via _get_valid_users seed) for fast HP search;
    `fp16` casts the scoring matmul to half (accumulation/metrics stay exact). Headline eval should use full users.
    """
    model.eval()
    user_train = dataset_info['user_train']
    user_test = user_eval if user_eval is not None else dataset_info['user_test']
    num_items = dataset_info['num_items']

    valid_users = _get_valid_users(user_train, user_test, max_users=max_users or 10000)
    if not valid_users:
        empty = {k: 0.0 for k in KS}
        return empty, empty, empty

    with torch.no_grad():
        item_emb = model.get_item_embeddings()[torch.arange(1, num_items + 1, device=device)]
        if fp16:
            item_emb = item_emb.half()

    utc = dataset_info.get('user_train_count'); uta = dataset_info.get('user_train_age')
    hit_counts = {k: [] for k in KS}; dcg_scores = {k: [] for k in KS}
    idcg_scores = {k: [] for k in KS}; test_lengths = []
    NEG = torch.finfo(torch.float16 if fp16 else torch.float32).min

    with torch.no_grad():
        for b0 in range(0, len(valid_users), batch_size):
            bu = valid_users[b0:b0 + batch_size]; bl = len(bu)
            seqs = np.zeros((bl, maxlen), np.int32)
            sc = np.zeros((bl, maxlen), np.float32) if utc else None
            sa = np.zeros((bl, maxlen), np.float32) if uta else None
            prow, pcol = [], []
            for i, uid in enumerate(bu):
                its = user_train[uid]; L = min(len(its), maxlen)
                seqs[i, -L:] = its[-L:]
                if utc: sc[i, -L:] = utc[uid][-L:]
                if uta: sa[i, -L:] = uta[uid][-L:]
                for it in its:
                    if 0 < it <= num_items:
                        prow.append(i); pcol.append(it - 1)
            emb = model.forward(torch.from_numpy(seqs).long().to(device),
                                seq_count=torch.from_numpy(sc).to(device) if utc else None,
                                seq_age=torch.from_numpy(sa).to(device) if uta else None)[:, -1, :]
            if fp16: emb = emb.half()
            prow_t = torch.tensor(prow, dtype=torch.long, device=device)
            pcol_t = torch.tensor(pcol, dtype=torch.long, device=device)

            run_v = torch.full((bl, MAX_K), NEG, device=device, dtype=emb.dtype)
            run_i = torch.full((bl, MAX_K), -1, device=device, dtype=torch.long)
            for j in range(0, num_items, chunk):
                Vj = item_emb[j:j + chunk]
                S = emb @ Vj.t()                                   # [bl, c]
                if prow_t.numel():
                    m = (pcol_t >= j) & (pcol_t < j + Vj.shape[0])
                    if m.any():
                        S[prow_t[m], pcol_t[m] - j] = NEG
                kk = min(MAX_K, Vj.shape[0])
                vj, ij = torch.topk(S, kk, dim=1)
                cat_v = torch.cat([run_v, vj], dim=1)
                cat_i = torch.cat([run_i, ij + j], dim=1)
                run_v, sel = torch.topk(cat_v, MAX_K, dim=1)
                run_i = torch.gather(cat_i, 1, sel)
            topk = (run_i.cpu().numpy() + 1)
            hits, dcg, idcg, lens = _compute_batch_metrics(topk, bu, user_test)
            for k in KS:
                hit_counts[k].extend(hits[k]); dcg_scores[k].extend(dcg[k]); idcg_scores[k].extend(idcg[k])
            test_lengths.extend(lens)
    return _aggregate_metrics(hit_counts, dcg_scores, idcg_scores, test_lengths)


def evaluate(model, dataset_info, maxlen, device, batch_size=256, user_eval=None,
             per_user=False):
    """Evaluate model. user_eval overrides which set to evaluate on (val or test).

    If per_user=True, additionally returns a dict of per-user metric vectors aligned
    to the shared, deterministic valid-user set (seeded in _get_valid_users), enabling
    paired significance testing between models. Returns:
        (ndcg, hr, recall, per_user_dict)
    where per_user_dict = {'users': [uid,...], 'ndcg@k': np.array, 'hr@k': np.array, ...}
    (only for valid users with non-empty test sets, in a fixed order).
    """
    model.eval()

    user_train = dataset_info['user_train']
    user_test = user_eval if user_eval is not None else dataset_info['user_test']
    num_items = dataset_info['num_items']

    valid_users = _get_valid_users(user_train, user_test)
    if not valid_users:
        empty = {k: 0.0 for k in KS}
        if per_user:
            return empty, empty, empty, {'users': []}
        return empty, empty, empty

    all_items = torch.arange(1, num_items + 1, device=device)
    with torch.no_grad():
        item_emb = model.get_item_embeddings()[all_items]

    hit_counts = {k: [] for k in KS}
    dcg_scores = {k: [] for k in KS}
    idcg_scores = {k: [] for k in KS}
    test_lengths = []
    user_order = []

    # Dynamic features (passed if available, model ignores if unused)
    user_train_count = dataset_info.get('user_train_count')
    user_train_age = dataset_info.get('user_train_age')

    with torch.no_grad():
        for batch_start in range(0, len(valid_users), batch_size):
            batch_users = valid_users[batch_start:batch_start + batch_size]
            batch_len = len(batch_users)

            # Build sequences
            seqs = np.zeros((batch_len, maxlen), dtype=np.int32)
            seq_count_np = np.zeros((batch_len, maxlen), dtype=np.float32) if user_train_count else None
            seq_age_np = np.zeros((batch_len, maxlen), dtype=np.float32) if user_train_age else None

            for i, uid in enumerate(batch_users):
                items = user_train[uid]
                seq_len = min(len(items), maxlen)
                seqs[i, -seq_len:] = items[-seq_len:]
                if user_train_count:
                    seq_count_np[i, -seq_len:] = user_train_count[uid][-seq_len:]
                if user_train_age:
                    seq_age_np[i, -seq_len:] = user_train_age[uid][-seq_len:]

            # Forward pass
            seq_t = torch.from_numpy(seqs).long().to(device)
            seq_count_t = torch.from_numpy(seq_count_np).to(device) if user_train_count else None
            seq_age_t = torch.from_numpy(seq_age_np).to(device) if user_train_age else None

            seq_emb = model.forward(
                seq_t, seq_count=seq_count_t, seq_age=seq_age_t
            )[:, -1, :]

            scores = torch.matmul(seq_emb, item_emb.t())

            _mask_positive_items(scores, batch_users, user_train, num_items, device)

            _, topk = torch.topk(scores, MAX_K, dim=1)
            topk = topk.cpu().numpy() + 1

            hits, dcg, idcg, lens = _compute_batch_metrics(topk, batch_users, user_test)
            for k in KS:
                hit_counts[k].extend(hits[k])
                dcg_scores[k].extend(dcg[k])
                idcg_scores[k].extend(idcg[k])
            test_lengths.extend(lens)
            user_order.extend(batch_users)

    ndcg, hr, recall = _aggregate_metrics(hit_counts, dcg_scores, idcg_scores, test_lengths)

    if per_user:
        pu = _per_user_metrics(hit_counts, dcg_scores, idcg_scores, test_lengths, user_order)
        return ndcg, hr, recall, pu
    return ndcg, hr, recall
