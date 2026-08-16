"""Candidate-side scoring and re-ranker evaluation utilities."""
import copy
import numpy as np, torch

DAY = 86400.0

# long enough for every cutoff in `ks` (NDCG@20 needs 20 terms, not 10)
DISCOUNT = 1.0 / np.log2(np.arange(2, 66))


def user_scores(model, di, maxlen, device, users, bs=256):
    """SASRec scores over all items for each user in `users`. Returns [U, ni] + item_emb norms unused."""
    model.eval(); utr = di['user_train']; ni = di['num_items']
    allit = torch.arange(1, ni + 1, device=device)
    with torch.no_grad(): iemb = model.get_item_embeddings()[allit]
    utc = di.get('user_train_count'); uta = di.get('user_train_age')
    out = np.zeros((len(users), ni), dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, len(users), bs):
            bu = users[b0:b0 + bs]; bl = len(bu)
            seqs = np.zeros((bl, maxlen), np.int64)
            sc = np.zeros((bl, maxlen), np.float32) if utc else None
            sa = np.zeros((bl, maxlen), np.float32) if uta else None
            for i, u in enumerate(bu):
                its = utr[u]; L = min(len(its), maxlen); seqs[i, -L:] = its[-L:]
                if utc: sc[i, -L:] = utc[u][-L:]
                if uta: sa[i, -L:] = uta[u][-L:]
            emb = model.forward(torch.from_numpy(seqs).to(device),
                                seq_count=torch.from_numpy(sc).to(device) if utc else None,
                                seq_age=torch.from_numpy(sa).to(device) if uta else None)[:, -1, :]
            out[b0:b0 + bl] = torch.matmul(emb, iemb.t()).cpu().numpy()
    return out


def metrics_from_ranking(scores, users, utr, user_eval, ni, static_pop, k=10, ks=(10, 20)):
    """Full-ranking: mask train items, top-k, compute NDCG@k, coverage, avg-pop, tail-NDCG."""
    tail_mask = static_pop[1:ni + 1] <= np.median(static_pop[1:ni + 1])  # bottom-50% popularity items
    logpop = np.log1p(static_pop[1:ni + 1])
    ndcgs, tndcgs, recset, avgpop = [], [], set(), []
    uids = []          # the users behind `ndcgs`, in order -- needed to PAIR arms user-by-user
    kmax = max(max(ks), k)
    multi = {f'{m}@{kk}': [] for kk in ks for m in ('ndcg', 'hr')}
    for u, srow in zip(users, scores):
        s = srow.copy()
        for it in utr[u]:
            if 0 < it <= ni: s[it - 1] = -1e30
        big = np.argpartition(-s, kmax)[:kmax]
        big = big[np.argsort(-s[big])]                 # ranked once, reused for every cutoff
        topk = big[:k]
        tset = set(x - 1 for x in user_eval.get(u, []))
        if not tset: continue
        rel = np.array([1.0 if i in tset else 0.0 for i in topk])
        idcg = DISCOUNT[:min(len(tset), k)].sum()
        ndcgs.append((rel * DISCOUNT[:k]).sum() / (idcg + 1e-9))
        uids.append(u)
        for kk in ks:
            tk = big[:kk]
            r_ = np.array([1.0 if i in tset else 0.0 for i in tk])
            id_ = DISCOUNT[:min(len(tset), kk)].sum()
            multi[f'ndcg@{kk}'].append((r_ * DISCOUNT[:kk]).sum() / (id_ + 1e-9))
            multi[f'hr@{kk}'].append(1.0 if r_.sum() > 0 else 0.0)
        # tail-ndcg: idealized over tail target items only
        ttset = {i for i in tset if tail_mask[i]}
        if ttset:
            trel = np.array([1.0 if (i in tset and tail_mask[i]) else 0.0 for i in topk])
            tidcg = DISCOUNT[:min(len(ttset), k)].sum()
            tndcgs.append((trel * DISCOUNT[:k]).sum() / (tidcg + 1e-9))
        recset.update(topk.tolist()); avgpop.append(logpop[topk].mean())
    # `per_user` + `users_kept` let callers build USER-LEVEL paired bootstrap CIs. Seed-level CIs treat
    # 5-10 runs off the SAME cached backbone as independent, which they are not ("seeds
    # on the same cached backbone are not fully independent -- prefer user-level paired bootstraps").
    out = dict(ndcg=float(np.mean(ndcgs)), coverage=len(recset) / ni,
               avg_logpop=float(np.mean(avgpop)), tail_ndcg=float(np.mean(tndcgs)) if tndcgs else 0.0,
               per_user=np.asarray(ndcgs), users_kept=np.asarray(uids))
    for key, vals in multi.items():
        out[key] = float(np.mean(vals)) if vals else 0.0
        out[f'per_user_{key}'] = np.asarray(vals)
    return out


def build_rerank_data(scores, users, targets, Fmat, ni, negs=100, seed=0):
    rng = np.random.default_rng(seed); X, y = [], []
    for u, srow in zip(users, scores):
        t = targets.get(u)
        if not t: continue
        tgt = t[0]
        if not (0 < tgt <= ni): continue
        negi = rng.integers(1, ni + 1, size=negs)
        for i in np.concatenate([[tgt], negi]):
            X.append(np.concatenate([[srow[i - 1]], Fmat[i]])); y.append(1 if i == tgt else 0)
    return np.array(X, np.float32), np.array(y)


def rerank_scores(clf, scores, Fmat, ni, chunk=200000):
    """Re-ranker score per (user,item) = clf.decision/proba over [sasrec_score, item feats]."""
    U = scores.shape[0]; out = np.zeros((U, ni), np.float32)
    feats = Fmat[1:ni + 1]  # [ni, F]
    for u in range(U):
        X = np.concatenate([scores[u][:, None], feats], axis=1)
        out[u] = clf.predict_proba(X)[:, 1] if hasattr(clf, 'predict_proba') else clf.decision_function(X)
    return out
