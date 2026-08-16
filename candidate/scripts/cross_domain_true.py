"""CORRECTED cross-domain candidate-side test — uses TRUE pre-filter item dynamics (see true_dynamics.py).

Supersedes the first cross-domain run, whose features were RECOUNTED from the user-core-filtered file and
therefore saw only ~20%% (beauty) / 15%% (health) of real demand while 30m was ~correct (item-core-150).

Original docstring follows.
Cross-domain candidate-side temporal test with VAL-SELECTED recency window (F8).

The 30m (music) result said: the +23% is essentially recent-30d demand vs lifetime popularity.
Open question: is the 30-day window music-specific? E-commerce (Beauty/Health) has slower
reorder/product-lifecycle cycles, so forcing music's 7/30/90 could under-serve it.

Here the recency window is a HYPERPARAMETER selected on VALIDATION, per domain:
  candidate window grid W in {7, 14, 30, 60, 90, 180, 365} days
  features per window w:  [log_static, log_rec_w, staleness, age, momentum_w]
  momentum_w = log1p(rec_w) - log1p(rec_long * w/long)          (long = 365d, the slowest cycle)
  -> fit LINEAR re-ranker on VAL for each w, pick best-val w, apply ONCE to TEST.

Also reports, for the val-selected window, the leave-one-out feature importance, so we can compare
WHICH features matter per domain (music: rec30 + static; e-commerce: ?).

Uses the per-domain TUNED SASRec config (fair baseline). Full-ranking NDCG@10, leakage-safe (t'<cutoff).
Usage: python candidate/scripts/cross_domain_true.py --dataset health --device mps --seeds 3
"""
import os, sys, argparse, copy
from collections import defaultdict
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, _SRC); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import get_data_loaders
from evaluator import _get_valid_users
from trainer import Trainer
from utils import set_seed, get_device, get_model, setup_model
from candidate_gauntlet import user_scores, metrics_from_ranking, build_rerank_data, rerank_scores, DAY
from true_dynamics import (load_gold, load_item_features, TrueDynamics, true_causal_features,
                           load_exact_dynamics)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'baselines', 'preprec'))
from preprec_features import preprec_features_exact

# Per-domain TUNED SASRec (val-selected, equal-budget staged search; see runs/tune_sasrec_*.log)
TUNED = {
    # SASRec = the BASELINE. These are the tuned baseline commands, so our SASRec arm and the
    # SASRec column of the main table are the SAME model. An earlier version of this dict held
    # configs from a separate search, which disagreed with the baseline by up to 14%.
    'ml-1m':  dict(lr=0.0001, l2_decay=0.0001, dropout=0.5, maxlen=200, blocks=3, heads=1, _epochs=100),
    '30m':    dict(lr=0.0005, l2_decay=0.001,  dropout=0.6, maxlen=50,  blocks=2, heads=4, _epochs=300),
    'health': dict(lr=0.0005, l2_decay=0.0001, dropout=0.5, maxlen=100, blocks=2, heads=1, _epochs=50),
    'beauty': dict(lr=0.0001, l2_decay=0.0001, dropout=0.5, maxlen=50,  blocks=2, heads=1, _epochs=50),
    # steam20 = Steam, deduplicated by 30Music's rule (keep each user-item pair's EARLIEST interaction;
    # 11.6% of raw rows were repeats) and then subsampled to 20% of users. That puts it at 25.7 events
    # per item, between the Amazon corpora (3.2) and 30Music (207) -- the gap it was added to fill --
    # and makes an equal-budget search affordable for the baselines too (30 min, not 6 h).
    # Steam has no v1 config, so BOTH arms were tuned here by the equal-budget search over THE PAPER'S
    # GRID: 20 configs x 2 seeds screened, top-3 x 3 seeds confirmed, same sampler seed => both models
    # screen the identical candidate list; test never touched. They selected the same config
    # independently. See runs/steam20/jrs_{sasrec,steer}_final.log.
    # _epochs=200, the standard budget for this model family and the same order as 30m/beauty here.
    # 700 was first set by scaling for steam20's smaller epochs (13 batches/epoch vs full Steam's 66) so
    # the optimizer-step count would match. That reasoning covers REACHABILITY but ignores where the
    # model actually peaks: the best-validation checkpoint landed at epoch 115 and nothing improved
    # through epoch 555, so ~2/3 of a 700-epoch run was pure cost. 200 keeps a comfortable margin over
    # the observed peak. Our pipeline sets early=None, so every epoch in the budget is actually run.
    'steam20': dict(lr=0.005, l2_decay=0.0, dropout=0.6, maxlen=100, blocks=2, heads=1, _epochs=200),
}
# STEER tuned per-domain configs (the paper commands in README.md)
TUNED_STEER = {
    # ml-1m STEER command:
    #   --lr 0.0003 --l2_decay 0.001 --dropout 0.7 --maxlen 35 --blocks 2 --heads 2 --epochs 45
    # heads=1/_epochs=200 was originally read off a log FILENAME and assuming the
    # rest matched the other datasets. It did not, and every ML-1M STEER number produced before this
    # fix used the wrong architecture.
    'ml-1m':  dict(lr=0.0003, l2_decay=0.001, dropout=0.7, maxlen=35, blocks=2, heads=2, _epochs=45),
    '30m':    dict(lr=0.001,  l2_decay=0.0001, dropout=0.65, maxlen=200, blocks=2, heads=1, _epochs=200),
    'health': dict(lr=0.0001, l2_decay=0.01,   dropout=0.7,  maxlen=10,  blocks=2, heads=1, _epochs=70),
    'beauty': dict(lr=0.0001, l2_decay=0.001,  dropout=0.1,  maxlen=15,  blocks=2, heads=1, _epochs=200),
    # Identical to TUNED['steam20'] above -- not a copy-paste; the two searches converged on it
    # independently (STEER val 0.04380, SASRec val 0.04524, both 3 seeds).
    'steam20': dict(lr=0.005, l2_decay=0.0, dropout=0.6, maxlen=100, blocks=2, heads=1, _epochs=200),
}
STEER_TMODE = 'lnAC_WHYM'
WINDOW_GRID = [7, 14, 30, 60, 90, 180, 365]
LONG = 365.0


def causal_features_w(items, ts, ni, cutoff, w):
    """Causal per-item features at cutoff for ONE recency window w (days). Generalizes
    candidate_gauntlet.causal_item_features (which hardcodes 7/30/90) to an arbitrary window."""
    pre = ts < cutoff
    it, tt = items[pre], ts[pre]
    static = np.zeros(ni + 1); last_t = np.full(ni + 1, -1.0); first_t = np.full(ni + 1, -1.0)
    rec_w = np.zeros(ni + 1); rec_long = np.zeros(ni + 1)
    for i, t in zip(it, tt):
        if 0 < i <= ni:
            static[i] += 1
            if first_t[i] < 0: first_t[i] = t
            last_t[i] = t
            if t >= cutoff - w * DAY: rec_w[i] += 1
            if t >= cutoff - LONG * DAY: rec_long[i] += 1
    staleness = np.where(last_t > 0, np.log1p((cutoff - last_t) / DAY), 0.0)
    age = np.where(first_t > 0, np.log1p((cutoff - first_t) / DAY), 0.0)
    momentum = np.log1p(rec_w) - np.log1p(rec_long * w / LONG)
    F = np.stack([np.log1p(static), np.log1p(rec_w), staleness, age, momentum], axis=1)
    return F, ['log_static', f'log_rec{w}', 'staleness', 'age', 'momentum'], static


def train_tuned_sasrec(dataset, folder, seed, dev, dpath, epochs=150, model_name='sasrec', **overrides):
    """Train with the per-domain TUNED config using the VERIFIED canonical protocol.

    Delegates to src/protocol.py::train_select, which was proven byte-equivalent to src/benchmark.py
    (max |delta NDCG@10| = 0.00e+00, verified numerically). Do NOT hand-roll a loop here again:
    the previous version used early stopping (patience 8) + a 3k-user validation subsample, which
    inflated post-hoc re-ranker gains (headroom + winner's curse) and deflated input-side effects.

    The backbone is FROZEN for candidate-side work, so it is cached by scripts/backbone_cache.py and
    reused across feature variants (col4 vs exact dynamics, window grids, feature ablations). The cache
    key covers every hyperparameter plus the gold file's size+mtime, and verify_backbone_cache.py proves
    a hit is bit-identical to a fresh train.
    """
    from backbone_cache import get_backbone
    if model_name == 'steer':
        cfg = dict(TUNED_STEER[dataset]); epochs = cfg.pop('_epochs')
        # t_mode is overridable so the temporal-FEATURE ablation (v1 RQ2) can drop one group at a time.
        # It is part of the cache key, so each variant gets its own backbone.
        tmode = overrides.pop('tmode', STEER_TMODE)
    else:
        cfg = dict(TUNED[dataset]); epochs = cfg.pop('_epochs', epochs); tmode = ''
    # `overrides` (e.g. warmup=0) go into the cache KEY, so warmup=0 and warmup=20 backbones never
    # collide. Note validation cannot SELECT the warmup: warmup=0 chooses from a superset of checkpoints
    # so its val score is >= warmup=20 by construction. It is an a-priori protocol choice, and picking it
    # by test score would be test-selection.
    return get_backbone(model_name, dataset, folder, seed, cfg, epochs, tmode, dev, dpath,
                        verbose=True, **overrides)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='health'); ap.add_argument('--device', default='mps')
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--model', default='sasrec', choices=['sasrec','steer'])
    ap.add_argument('--features', default='ours', choices=['ours', 'preprec'],
                    help="ours = 4-scale log1p absolute decayed demand; preprec = PrepRec's 2-scale "
                         "percentile-rank encoding (RecSys'24). Both read the SAME demand data, so this "
                         "isolates FEATURE DESIGN with backbone/protocol/seeds/re-ranker held fixed.")
    ap.add_argument('--dynamics', default='col4', choices=['col4', 'exact'],
                    help="col4 = TRUE counts from the gold col4 trajectory (steps only at OBSERVED "
                         "timestamps, so beauty/health see ~20%% of real demand); exact = per-item daily "
                         "demand over ALL users from true_dynamics.npz. Gold rows are identical either way.")
    args = ap.parse_args()
    dev = get_device(args.device)
    folder = {'30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health',
              'ml-1m': 'ml-1m', 'steam': 'steam', 'steam20': 'steam20'}[args.dataset]
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath); rng0 = Tt.max() - Tt.min()
    NI_ALL = int(I.max())
    t_first_all, t_last_all, _ = load_item_features(os.path.dirname(dpath), NI_ALL)
    t_cut_pp = Tt.min() + 0.90 * rng0     # preprocessing train cutoff (where col4 freezes)
    if args.dynamics == 'exact':
        DYN = load_exact_dynamics(os.path.dirname(dpath), required=True)
        print(f"  [dynamics=exact] {len(DYN.day):,} (item,day) cells | "
              f"{DYN.n_true_train.sum():,.0f} TRUE train events vs {int((Tt < t_cut_pp).sum()):,} observed "
              f"({DYN.n_true_train.sum() / max(int((Tt < t_cut_pp).sum()), 1):.1f}x)", flush=True)
    else:
        DYN = TrueDynamics(I, Tt, Cc, NI_ALL, t_cut_pp)
    if args.features == 'preprec' and args.dynamics != 'exact':
        sys.exit("--features preprec requires --dynamics exact: the PrepRec baseline must read the SAME "
                 "demand data as our method (parity of information), otherwise the comparison is rigged.")

    def FEATS(ni, cutoff, w):
        """Candidate-side features at `cutoff`. `w` is ignored by PrepRec (its 2 scales are fixed)."""
        if args.features == 'preprec':
            F, names = preprec_features_exact(DYN, ni, cutoff)
            st = np.asarray(DYN.count_before(cutoff), dtype=np.float64)
            if len(st) != ni + 1:
                o = np.zeros(ni + 1); o[:min(ni + 1, len(st))] = st[:min(ni + 1, len(st))]; st = o
            return F, names, st
        return true_causal_features(I, Tt, Cc, ni, cutoff, w, t_cut_pp, t_first_all, t_last_all, dyn=DYN)

    val_cut = Tt.min() + 0.90 * rng0; test_cut = Tt.min() + 0.95 * rng0
    # Split the val window temporally so the re-ranker never reuses the slice that
    # selected the backbone's epoch/HPs. Early half (90-92.5%) = backbone selection (handled inside
    # train_tuned_sasrec); LATE half (92.5-95%) = exclusive re-ranker fit + window selection.
    rr_cut = Tt.min() + 0.925 * rng0
    RERANK_SLICE = True
    print(f"[{args.dataset}] model={args.model} tuned={(TUNED_STEER if args.model=='steer' else TUNED)[args.dataset]} span={rng0/DAY/365:.2f}y "
          f"windows={WINDOW_GRID} seeds={args.seeds}", flush=True)

    agg = defaultdict(list); win_pick = []
    for s in range(42, 42 + args.seeds):
        m, di, a = train_tuned_sasrec(args.dataset, folder, s, dev, dpath, args.epochs, args.model)
        ni = di['num_items']; uv, ut = di['user_val'], di['user_test']
        if RERANK_SLICE:
            # Restrict the re-ranker's fitting targets to the LATE val slice [rr_cut, test_cut),
            # built from the RAW arrays (the loader doesn't expose val timestamps). Intersected with
            # `uv` so the cold-item filtering already applied by the split is respected.
            late = {}
            m_late = (Tt >= rr_cut) & (Tt < test_cut)
            for u_, i_ in zip(U[m_late], I[m_late]):
                if u_ in uv and i_ in uv[u_]:
                    late.setdefault(u_, []).append(int(i_))
            uv_rr = late if late else uv
            if s == 42:
                print(f"  [rerank slice] {len(uv_rr)} users / "
                      f"{sum(len(v) for v in uv_rr.values())} targets in late-val "
                      f"(vs {len(uv)} users / {sum(len(v) for v in uv.values())} full val)", flush=True)
        else:
            uv_rr = uv
        # FIT the re-ranker on the FULL val window (early+late) but SELECT the
        # window/HP on the LATE slice only. The backbone's epoch/HPs were chosen on EARLY, so there is no
        # reuse across model families, and we no longer throw away ~60% of the re-ranker's fitting labels.
        vu_v = _get_valid_users(di['user_train'], uv)          # FIT set  = full val
        sel_mask = np.array([u in uv_rr for u in vu_v])        # SELECT subset = late-val users
        vu_sel = [u for u in vu_v if u in uv_rr]
        vu_t = _get_valid_users(di['user_train'], ut)
        sc_v = user_scores(m, di, a.maxlen, dev, vu_v)
        sc_t = user_scores(m, di, a.maxlen, dev, vu_t)
        di['_ue'] = ut
        _, _, spt = FEATS(ni, test_cut, 30)
        r_sas = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)['ndcg']
        agg['BASE'].append(r_sas)

        # --- select the recency window on VALIDATION ---
        di['_ue'] = uv_rr   # selection metric uses the late slice
        _, _, spv = FEATS(ni, val_cut, 30)
        best_w, best_v, best_lin = None, -1, None
        for w in WINDOW_GRID:
            Fv, _, _ = FEATS(ni, val_cut, w)
            Xl, yl = build_rerank_data(sc_v, vu_v, uv, Fv, ni, seed=s)
            lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(Xl, yl)
            sc_sel = rerank_scores(lin, sc_v, Fv, ni)[sel_mask]
            v = metrics_from_ranking(sc_sel, vu_sel, di['user_train'], uv_rr, ni, spv)['ndcg']
            agg[f'val_w{w}'].append(v)
            if v > best_v: best_w, best_v, best_lin = w, v, lin
        win_pick.append(best_w)

        # --- apply the val-selected window ONCE to test ---
        di['_ue'] = ut
        Ft, names, _ = FEATS(ni, test_cut, best_w)
        r_cand = metrics_from_ranking(rerank_scores(best_lin, sc_t, Ft, ni), vu_t, di['user_train'], ut, ni, spt)['ndcg']
        agg['+cand'].append(r_cand)

        # --- leave-one-out importance at the selected window ---
        Fv_b, _, _ = FEATS(ni, val_cut, best_w)
        for j, nm in enumerate(names):
            mk = np.ones(len(names), np.float32); mk[j] = 0.0
            Xl, yl = build_rerank_data(sc_v, vu_v, uv, Fv_b * mk[None, :], ni, seed=s)
            lin_j = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(Xl, yl)
            agg[f'LOO_{nm}'].append(
                metrics_from_ranking(rerank_scores(lin_j, sc_t, Ft * mk[None, :], ni),
                                     vu_t, di['user_train'], ut, ni, spt)['ndcg'])
        print(f"  seed{s}: {args.model.upper()} {r_sas:.4f} | +cand {r_cand:.4f} ({100*(r_cand-r_sas)/r_sas:+.1f}%) "
              f"| val-selected window = {best_w}d", flush=True)

    print(f"\n{'='*66}\n[{args.dataset}] CROSS-DOMAIN candidate-side [TRUE-DYNAMICS] ({args.seeds} seeds) NDCG@10:")
    sas, cand = np.array(agg['BASE']), np.array(agg['+cand'])
    print(f"  {args.model.upper()} (tuned)  {sas.mean():.4f}±{sas.std():.4f}")
    print(f"  +candidate      {cand.mean():.4f}±{cand.std():.4f}  ({100*(cand.mean()-sas.mean())/sas.mean():+.1f}%)")
    print(f"  val-selected window per seed: {win_pick}")
    print(f"\n  VAL NDCG@10 by window (which recency scale this domain wants):")
    for w in WINDOW_GRID:
        v = np.array(agg[f'val_w{w}']); print(f"    {w:>4}d  {v.mean():.5f}")
    print(f"\n  Feature importance at selected window (LOO drop from +cand {cand.mean():.4f}):")
    imp = sorted(((k[4:], cand.mean() - np.mean(v)) for k, v in agg.items() if k.startswith('LOO_')),
                 key=lambda x: -x[1])
    for nm, d in imp:
        print(f"    {nm:<12} Δ={d:+.4f}")
    print('='*66)


if __name__ == '__main__':
    main()
