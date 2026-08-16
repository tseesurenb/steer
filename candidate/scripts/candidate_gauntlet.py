"""E11 baseline GAUNTLET — the decisive Outcome A/B/C experiment (C-FR2).

Determines whether candidate-side dynamic item state is a METHOD (A), a MISSING-BASELINE
paper (B), or nothing (C). Trains SASRec, then compares, with full-ranking + causal features:

  SASRec                              (baseline)
  SASRec + recent-pop bias            (additive; E9)
  SASRec + momentum bias              (additive)
  LINEAR re-ranker  (LogReg over [sasrec_score, item temporal features])
  GBDT   re-ranker  (HistGradientBoosting over the same)   <- the go/no-go killer

Metrics per model: NDCG@10 + coverage@10 + avg recommended log-popularity + TAIL-NDCG@10
(bottom-50%-popularity items) — to expose "popularity chasing".

Decision:
  GBDT ≈ additive recent-pop  -> Outcome B (SASRec just needs a causal recent-pop bias)
  GBDT >> additive            -> interaction helps -> Outcome A territory (build interaction model)
  gains vanish / coverage+tail collapse -> Outcome C

Causal: all item features use only interactions with t < cutoff (val_cut / test_cut).
Usage: python candidate/scripts/candidate_gauntlet.py --dataset 30m --device mps --seeds 3
"""
import os, sys, argparse, copy
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, _SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import get_data_loaders
from evaluator import evaluate, _get_valid_users, _mask_positive_items, KS, MAX_K
from trainer import Trainer
from utils import set_seed, get_device, get_model, setup_model
from rerank_diagnostic import load_interactions, train_sasrec, DAY

# long enough for every cutoff in `ks` (NDCG@20 needs 20 terms, not 10)
DISCOUNT = 1.0 / np.log2(np.arange(2, 66))


def causal_item_features(items, ts, ni, cutoff, windows=(7, 30, 90)):
    """Per-item causal features at cutoff (index 1..ni). Returns [ni+1, F] matrix + names."""
    pre = ts < cutoff
    it, tt = items[pre], ts[pre]
    static = np.zeros(ni + 1); last_t = np.full(ni + 1, -1.0); first_t = np.full(ni + 1, -1.0)
    rec = {w: np.zeros(ni + 1) for w in windows}
    for i, t in zip(it, tt):
        if 0 < i <= ni:
            static[i] += 1
            if first_t[i] < 0: first_t[i] = t
            last_t[i] = t
            for w in windows:
                if t >= cutoff - w * DAY: rec[w][i] += 1
    staleness = np.where(last_t > 0, np.log1p((cutoff - last_t) / DAY), 0.0)
    age = np.where(first_t > 0, np.log1p((cutoff - first_t) / DAY), 0.0)
    momentum = np.log1p(rec[windows[0]]) - np.log1p(rec[windows[-1]] * windows[0] / windows[-1])
    F = np.stack([np.log1p(static), np.log1p(rec[7]), np.log1p(rec[30]), np.log1p(rec[90]),
                  staleness, age, momentum], axis=1)  # [ni+1, 7]
    names = ['log_static', 'log_rec7', 'log_rec30', 'log_rec90', 'staleness', 'age', 'momentum']
    return F, names, static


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
    """Full-ranking: mask train items, top-k, compute NDCG@k, coverage, avg-pop, tail-NDCG.

    `ks` additionally yields NDCG@k and HR@k at every cutoff in `ks`, both as means and as per-user
    arrays (`per_user_ndcg@20` etc). The v1 paper's main table reports HR and NDCG at 10 and 20, so a
    v2 table cannot replace it while only NDCG@10 exists. The primary `ndcg`/`per_user` keys still refer
    to `k` so existing callers are unaffected.
    """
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m'); ap.add_argument('--device', default='mps')
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    dev = get_device(args.device)
    folder = {'30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health'}.get(args.dataset, args.dataset)
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, Tt = load_interactions(dpath); rng0 = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * rng0; test_cut = Tt.min() + 0.95 * rng0
    print(f"[{args.dataset}] N={len(U)} span={rng0/DAY/365:.2f}y", flush=True)

    agg = {m: {'ndcg': [], 'coverage': [], 'avg_logpop': [], 'tail_ndcg': []}
           for m in ['SASRec', '+recentpop', '+momentum', 'LINEAR', 'GBDT']}
    for s in range(42, 42 + args.seeds):
        m, di, a = train_sasrec(args.dataset, s, dev, dpath); ni = di['num_items']
        Fv, names, spv = causal_item_features(I, Tt, ni, val_cut)
        Ft, _, spt = causal_item_features(I, Tt, ni, test_cut)
        uv, ut = di['user_val'], di['user_test']
        vu_v = _get_valid_users(di['user_train'], uv); vu_t = _get_valid_users(di['user_train'], ut)
        sc_v = user_scores(m, di, a.maxlen, dev, vu_v); sc_t = user_scores(m, di, a.maxlen, dev, vu_t)

        def zbias(col):  # additive bias = sasrec + beta*z(feature); beta tuned on val
            fz_v = (Fv[:, col] - Fv[:, col].mean()) / (Fv[:, col].std() + 1e-9)
            fz_t = (Ft[:, col] - Ft[:, col].mean()) / (Ft[:, col].std() + 1e-9)
            best_b, best = 0.0, -1
            for b in [0, .1, .2, .4, .8, 1.5, 3.0]:
                mv = metrics_from_ranking(sc_v + b * fz_v[1:ni + 1][None, :], vu_v, di['user_train'], uv, ni, spv)
                if mv['ndcg'] > best: best, best_b = mv['ndcg'], b
            return metrics_from_ranking(sc_t + best_b * fz_t[1:ni + 1][None, :], vu_t, di['user_train'], ut, ni, spt)

        r_sas = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)
        r_rec = zbias(names.index('log_rec7'))
        r_mom = zbias(names.index('momentum'))
        # learned re-rankers trained on val
        Xtr, ytr = build_rerank_data(sc_v, vu_v, uv, Fv, ni, seed=s)
        lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(Xtr, ytr)
        gbdt = make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1)).fit(Xtr, ytr)
        # FEATURE IMPORTANCE (standardized linear coefficients over [sasrec, item features])
        coefs = lin.named_steps['logisticregression'].coef_[0]
        fnames = ['sasrec'] + names
        imp = sorted(zip(fnames, coefs), key=lambda x: -abs(x[1]))
        print(f"    [seed{s}] feature importance (|coef|): " +
              ", ".join(f"{n}={c:+.2f}" for n, c in imp), flush=True)
        r_lin = metrics_from_ranking(rerank_scores(lin, sc_t, Ft, ni), vu_t, di['user_train'], ut, ni, spt)
        r_gbdt = metrics_from_ranking(rerank_scores(gbdt, sc_t, Ft, ni), vu_t, di['user_train'], ut, ni, spt)
        for nm, r in [('SASRec', r_sas), ('+recentpop', r_rec), ('+momentum', r_mom), ('LINEAR', r_lin), ('GBDT', r_gbdt)]:
            for kk in r: agg[nm][kk].append(r[kk])
        print(f"  seed{s}: " + " | ".join(f"{nm} nd={r['ndcg']:.4f} cov={r['coverage']:.2f} tail={r['tail_ndcg']:.4f}"
              for nm, r in [('SAS', r_sas), ('rec', r_rec), ('mom', r_mom), ('lin', r_lin), ('gbdt', r_gbdt)]), flush=True)

    print(f"\n{'='*70}\n[{args.dataset}] GAUNTLET ({args.seeds} seeds) — NDCG@10 / coverage / avg-logpop / tail-NDCG@10:")
    base = np.mean(agg['SASRec']['ndcg'])
    for nm in ['SASRec', '+recentpop', '+momentum', 'LINEAR', 'GBDT']:
        nd = np.array(agg[nm]['ndcg'])
        print(f"  {nm:<11} NDCG {nd.mean():.4f}±{nd.std():.4f} ({100*(nd.mean()-base)/base:+.1f}%) | "
              f"cov {np.mean(agg[nm]['coverage']):.3f} | logpop {np.mean(agg[nm]['avg_logpop']):.2f} | "
              f"tailNDCG {np.mean(agg[nm]['tail_ndcg']):.4f}")
    gb, rc = np.mean(agg['GBDT']['ndcg']), np.mean(agg['+recentpop']['ndcg'])
    print(f"\n  DECISION: GBDT {gb:.4f} vs +recentpop {rc:.4f}  -> "
          + ("A/method-territory (GBDT>>additive)" if gb > rc * 1.03 else "B/missing-baseline (GBDT≈additive: recent-pop explains it)"))
    print('='*70)


if __name__ == '__main__':
    main()
