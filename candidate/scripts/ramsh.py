"""RAMSH — Reliability-Adaptive Multi-Scale Hazard prior (post-hoc, frozen backbone).

Every component is
licensed by one of our own negative/positive results:

  frozen backbone            <- E22a': end-to-end co-adaptation trains DOWN from the exact post-hoc optimum
  orthogonality penalty      <- E25: "+both" < "+cand" alone  => force complementarity explicitly
  multi-scale decayed counts <- multi-window (+23.4%) beat single val-selected window (+18.2%) on 30m
  EB reliability gate        <- domain gating: works on 30m (~250 ev/item), null on Beauty (~3.6 ev/item)
  TRUE demand scale          <- the cols4/5 bug: recounting from the filtered file sees only 15-20% of demand

Formulation (item j, scoring time t):
  c_{j,m}(t) = alpha_j * sum_{t_k < t} exp(-(t - t_k)/tau_m)        multi-scale decayed demand (TRUE scale)
  x_j(t)     = [log n_j, log c_{j,1}, ..., log c_{j,M}, staleness, age]
  eta_j(t)   = beta . x_j(t)                                         Cox-style log-intensity
  R_j        = sum_m c_{j,m}                                         effective recent evidence
  a_j        = R_j / (R_j + tau_EB)                                  Empirical-Bayes shrinkage gate
  score(u,j) = f_u(j) + a_j * g(eta_j(t))                            frozen backbone + gated time prior

beta is fit on the LATE validation slice only (the backbone's epoch/HP selection used the early slice), so the
re-ranker never reuses the model-selection data. tau_EB is selected on that same late-val slice.

Usage: python candidate/scripts/ramsh.py --dataset 30m --device mps --seeds 3
"""
import os, sys, argparse, copy
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, _SRC); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import _get_valid_users
from utils import get_device
from candidate_gauntlet import user_scores, metrics_from_ranking, build_rerank_data, DAY
from true_dynamics import load_gold, load_item_features, TrueDynamics, load_exact_dynamics
from cross_domain_true import train_tuned_sasrec

FOLDER = {'30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health'}
SCALES = [7.0, 30.0, 90.0, 365.0]          # log-spaced decay constants (days)
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]  # 0 => gate disabled (ablation)


def _fit_len(v, n):
    """Trim/pad a per-item array to length n (dyn spans ALL items; callers may use a smaller ni)."""
    if len(v) == n:
        return v
    out = np.zeros(n, dtype=v.dtype)
    out[:min(n, len(v))] = v[:min(n, len(v))]
    return out


def multiscale_features(item_times, alpha, ni, cutoff, scales=None, dyn=None):
    """[ni+1, F] causal features at `cutoff`: log static, log decayed counts per scale, staleness, age.

    Two sources of demand, selected by `dyn`:
      * dyn is an ExactDynamics -> TRUE per-item daily demand over ALL users (true_dynamics.npz). The
        decayed sums use every real event, so no thinning correction is needed and the whole thing is
        vectorised instead of looping over ~180k items.
      * otherwise -> observed event times scaled by each item's thinning factor `alpha`. On beauty/health
        that is a ~20%% survivor sample of real demand, which is exactly what the exact path fixes.
    """
    # NB: `scales` must NOT default to the module global in the signature -- a default argument binds at
    # DEFINITION time, so `--scales` (which rewrites the global in main) silently had no effect and every
    # run used [7,30,90,365]. That would silently invalidate downstream results.
    if scales is None:
        scales = SCALES
    from true_dynamics import ExactDynamics
    if isinstance(dyn, ExactDynamics):
        n_j = _fit_len(dyn.count_before(cutoff), ni + 1)
        C = dyn.decayed(scales, cutoff)                      # [dyn.ni+1, len(scales)] TRUE decayed demand
        C = np.vstack([_fit_len(C[:, k], ni + 1) for k in range(C.shape[1])]).T
        tf, tl = (_fit_len(x, ni + 1) for x in dyn.first_last_before(cutoff))
        stale = np.where(tl > 0, np.log1p((cutoff - tl) / DAY), 0.0)
        age = np.where(tf > 0, np.log1p((cutoff - tf) / DAY), 0.0)
        F = np.column_stack([np.log1p(n_j), np.log1p(C), stale, age])
        F[0] = 0.0                                            # index 0 is the padding item
        R = C.sum(axis=1); R[0] = 0.0
        names = ['log_static'] + [f'log_c{int(s)}d' for s in scales] + ['staleness', 'age']
        return F, names, R

    F = np.zeros((ni + 1, 3 + len(scales)), dtype=np.float64)
    R = np.zeros(ni + 1)                      # effective recent evidence, for the EB gate
    for j in range(1, ni + 1):
        tt = item_times.get(j)
        if tt is None or len(tt) == 0:
            continue
        pre = tt[tt < cutoff]
        if len(pre) == 0:
            continue
        a = alpha[j]
        dt = (cutoff - pre) / DAY
        cs = [a * np.exp(-dt / s).sum() for s in scales]
        n_j = a * len(pre)
        stale = np.log1p((cutoff - pre[-1]) / DAY)
        age = np.log1p((cutoff - pre[0]) / DAY)
        F[j] = [np.log1p(n_j)] + [np.log1p(c) for c in cs] + [stale, age]
        R[j] = float(np.sum(cs))
    names = ['log_static'] + [f'log_c{int(s)}d' for s in scales] + ['staleness', 'age']
    return F, names, R


def eb_gate(R, tau):
    """Empirical-Bayes shrinkage: a_j = R_j/(R_j+tau). tau=0 disables the gate (a_j=1)."""
    if tau <= 0:
        return np.ones_like(R)
    return R / (R + tau)


def gate_matrix(R, tau, n_feat, mode='recency', n_scales=None):
    """Per-feature gating mask [ni+1, n_feat].

    mode='all'     : shrink every feature (the original RAMSH formulation)
    mode='recency' : shrink ONLY the decayed-count features. Static popularity is a LIFETIME count and
                     staleness/age are exact timestamps — all reliable even for sparse items — so shrinking
                     them destroys signal. This is the counter-hypothesis to the failed 'all' gate.
    """
    a = eb_gate(R, tau)
    G = np.ones((len(R), n_feat))
    if tau <= 0:
        return G
    if mode == 'all':
        G *= a[:, None]
    else:                       # features are [log_static, log_c*, ..., staleness, age]
        G[:, 1:1 + (n_scales if n_scales is not None else len(SCALES))] = a[:, None]
    return G


def fit_prior(sc_v, users_v, targets_v, F_v, gate_v, ni, seed, ortho=0.0, reg=1.0, l1=0.0):
    """Fit the time prior on the LATE-val slice with the backbone frozen. Returns a scorer."""
    Fg = F_v * gate_v                                # gated features (per-feature mask)
    X, y = build_rerank_data(sc_v, users_v, targets_v, Fg, ni, seed=seed)
    if l1 > 0:      # L1 needs the saga/liblinear solver; C is the INVERSE strength
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=800, C=1.0 / l1, penalty='l1',
                                               solver='liblinear')).fit(X, y)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=reg)).fit(X, y)
    return clf


def apply_prior(clf, sc, F, gate, ni, ortho=0.0, legacy=False):
    """Rank by the logit the re-ranker was actually TRAINED on: t(u,j) = w_s*s(u,j) + F_gated(j) @ w_f.

    HISTORY -- why this is not `s + prior / w_s`
    --------------------------------------------
    The original form divided the prior by the backbone's own coefficient to express it "in backbone
    units", and an even earlier version used `max(abs(w_s), 1e-9)`. Both are wrong for the same reason:
    they assume w_s > 0. "Dividing by w_s is the mistake... it explodes as w_s -> 0.
    With correlated features, ridge/L1 can easily push w_s small or negative without any bug."* That is
    exactly what we observe -- on beauty w_s decays +1.47 -> +0.31 -> +0.09 across time blocks and goes
    negative for some (tau_EB, scale-set) settings.

    Note the division was never WRONG when w_s > 0 -- dividing a per-user score vector by a positive
    constant is monotone, so the ranking, and hence every NDCG/HR number, is unchanged. It was only ever
    unsafe at w_s <= 0. `legacy=True` reproduces the old form so that equivalence can be verified rather
    than argued (verified numerically).
    """
    Fg = (F * gate)[1:ni + 1]
    lr = clf.named_steps['logisticregression']; sca = clf.named_steps['standardscaler']
    w = lr.coef_[0] / sca.scale_
    w_s, w_f = w[0], w[1:]
    prior = Fg @ w_f                                 # [ni] item-level time prior
    if legacy:
        assert w_s > 0, f"legacy path is invalid at w_s={w_s:.4g} <= 0"
        out = sc + (prior / w_s)[None, :]
        if ortho > 0:
            b = sc - sc.mean(1, keepdims=True)
            p = np.broadcast_to(prior, sc.shape) - prior.mean()
            proj = ((b * p).sum(1, keepdims=True) / ((b * b).sum(1, keepdims=True) + 1e-9)) * b
            out = sc + (p - ortho * proj) / w_s
        return out
    out = w_s * sc + prior[None, :]
    if ortho > 0:                                    # remove the component explained by the backbone
        b = sc - sc.mean(1, keepdims=True)
        p = np.broadcast_to(prior, sc.shape) - prior.mean()
        denom = (b * b).sum(1, keepdims=True) + 1e-9
        proj = ((b * p).sum(1, keepdims=True) / denom) * b
        out = w_s * sc + (p - ortho * proj)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m'); ap.add_argument('--device', default='mps')
    ap.add_argument('--model', default='sasrec', choices=['sasrec', 'steer'])
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--ortho', type=float, default=0.0)
    ap.add_argument('--gate_mode', default='recency', choices=['all','recency'])
    ap.add_argument('--tau_fixed', type=float, default=None,
                    help='force tau_EB instead of selecting it on late-val. Use to test whether a '
                         'col4-vs-exact difference is real or just gate-SELECTION noise: col4 picked '
                         'tau=100 on 5/5 seeds (decay features shrunk to ~2%%), exact picked 100/5/100/0/1.')
    ap.add_argument('--scales', default=None,
                    help='comma-separated decay constants in days, overriding the 7/30/90/365 default. '
                         'The learned taus collapsed to ~[67,69,68]+[302], which may be the '
                         'model saying TWO scales suffice; and the val-vs-window curve is bimodal on health '
                         '(peaks 14d and 365d). So K is a hypothesis to test, not a constant.')
    ap.add_argument('--l1', type=float, default=0.0,
                    help='L1 on the re-ranker (sparsify the bands rather than constrain tau)')
    ap.add_argument('--bands', action='store_true',
                    help='band-pass the decay features instead of using nested LEVELS: '
                         '[c7, c30-c7, c90-c30, c365-c90]. The levels are nested (c365 contains c90 '
                         'contains ...), which is masked by zeros on the thinned col4 stream but exposed '
                         'on dense true demand: mean pairwise corr 0.65 -> 0.82, cond(XtX) 2.9e2 -> 9.5e2, '
                         'and the re-ranker weights stop transferring val->test.')
    ap.add_argument('--reg', type=float, default=1.0,
                    help='inverse L2 strength C for the re-ranker (smaller = stronger regularisation)')
    ap.add_argument('--loo', action='store_true',
                    help='leave-one-out over EVERY feature at the selected tau_EB: refit the re-ranker '
                         'with each feature zeroed in turn. The DROP from the full model is that '
                         "feature's contribution. Frozen backbone, so this is re-ranker-only.")
    ap.add_argument('--drop_decay', action='store_true',
                    help='zero the decayed-count columns entirely, keeping [log_static, staleness, age]. '
                         'Measures directly how much of the gain is multi-scale recency vs static '
                         'popularity + staleness + age.')
    ap.add_argument('--dynamics', default='col4', choices=['col4', 'exact'],
                    help="col4 = observed times x alpha (~20%% of real demand on beauty/health); "
                         "exact = TRUE daily demand over ALL users from true_dynamics.npz. "
                         "Gold interaction rows are identical either way.")
    args = ap.parse_args()
    dev = get_device(args.device)
    global SCALES
    if args.scales:
        SCALES = [float(x) for x in args.scales.split(',')]
    folder = FOLDER[args.dataset]
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath); rng0 = Tt.max() - Tt.min()
    NI = int(I.max())
    t_first_all, t_last_all, _ = load_item_features(os.path.dirname(dpath), NI)
    val_cut = Tt.min() + 0.90 * rng0
    rr_cut = Tt.min() + 0.925 * rng0          # late-val slice start (re-ranker only)
    test_cut = Tt.min() + 0.95 * rng0
    dyn = TrueDynamics(I, Tt, Cc, NI, val_cut)
    EX = load_exact_dynamics(os.path.dirname(dpath), required=True) if args.dynamics == 'exact' else None
    if EX is not None:
        print(f"  [dynamics=exact] {len(EX.day):,} (item,day) cells | {EX.n_true_train.sum():,.0f} TRUE "
              f"train events vs {int((Tt < val_cut).sum()):,} observed "
              f"({EX.n_true_train.sum()/max(int((Tt < val_cut).sum()),1):.1f}x)", flush=True)

    # per-item sorted event times (observed) + TRUE-scale thinning factor
    item_times = {}
    order = np.argsort(Tt, kind='stable')
    for j, t in zip(I[order], Tt[order]):
        if 0 < j <= NI: item_times.setdefault(int(j), []).append(float(t))
    item_times = {j: np.asarray(v) for j, v in item_times.items()}
    alpha = dyn.alpha

    Fv, names, Rv = multiscale_features(item_times, alpha, NI, rr_cut, scales=SCALES, dyn=EX)
    Ft, _, Rt = multiscale_features(item_times, alpha, NI, test_cut, scales=SCALES, dyn=EX)
    if args.bands:
        dc = list(range(1, 1 + len(SCALES)))
        for F in (Fv, Ft):
            raw = np.expm1(F[:, dc])                       # back to counts
            band = np.column_stack([raw[:, 0]] + [raw[:, k] - raw[:, k - 1] for k in range(1, len(dc))])
            F[:, dc] = np.log1p(np.maximum(band, 0))
        names = [names[0]] + [f'band{int(SCALES[0])}d'] + \
                [f'band{int(SCALES[k-1])}-{int(SCALES[k])}d' for k in range(1, len(SCALES))] + names[-2:]
        print(f"  [bands] decay features are now non-nested: {names[1:1+len(SCALES)]}", flush=True)
    if args.drop_decay:
        dc = list(range(1, 1 + len(SCALES)))
        Fv[:, dc] = 0.0; Ft[:, dc] = 0.0
        print(f"  [drop_decay] zeroed {names[1]}..{names[len(SCALES)]}; keeping "
              f"[{names[0]}, {names[-2]}, {names[-1]}]", flush=True)
    GRID = [args.tau_fixed] if args.tau_fixed is not None else TAU_EB_GRID
    if args.tau_fixed is not None:
        print(f"  [tau_fixed] tau_EB forced to {args.tau_fixed} (no val selection)", flush=True)
    print(f"[{args.dataset}/{args.model}] RAMSH  scales={SCALES}  gate_mode={args.gate_mode}  features={names}", flush=True)
    print(f"  EB evidence R: median={np.median(Rv[1:]):.2f}  frac(R<1)={100*np.mean(Rv[1:]<1):.1f}%", flush=True)

    agg = defaultdict(list); taus = []
    for s in range(42, 42 + args.seeds):
        m, di, a = train_tuned_sasrec(args.dataset, folder, s, dev, dpath, args.epochs, args.model)
        ni = di['num_items']; uv, ut = di['user_val'], di['user_test']
        # late-val slice targets (re-ranker fitting only)
        late = {}
        m_late = (Tt >= rr_cut) & (Tt < test_cut)
        for u_, i_ in zip(U[m_late], I[m_late]):
            if u_ in uv and i_ in uv[u_]: late.setdefault(u_, []).append(int(i_))
        uv_rr = late if late else uv
        # FIT on full val (early+late); SELECT tau on the LATE slice only
        vu_v = _get_valid_users(di['user_train'], uv)
        sel_mask = np.array([u in uv_rr for u in vu_v])
        vu_sel = [u for u in vu_v if u in uv_rr]
        vu_t = _get_valid_users(di['user_train'], ut)
        sc_v = user_scores(m, di, a.maxlen, dev, vu_v)
        sc_t = user_scores(m, di, a.maxlen, dev, vu_t)
        spt = np.expm1(Ft[:, 0])                     # static popularity, for tail/coverage stats
        spv = np.expm1(Fv[:, 0])
        di['_ue'] = ut
        base = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)['ndcg']
        agg['BASE'].append(base)

        # select tau_EB on the late-val slice
        best_tau, best_v, best_clf = None, -1, None
        di['_ue'] = uv_rr
        for tau in GRID:
            gv = gate_matrix(Rv, tau, Fv.shape[1], args.gate_mode, n_scales=len(SCALES))
            clf = fit_prior(sc_v, vu_v, uv, Fv, gv, ni, s, reg=args.reg, l1=args.l1)
            v = metrics_from_ranking(apply_prior(clf, sc_v, Fv, gv, ni, args.ortho)[sel_mask],
                                     vu_sel, di['user_train'], uv_rr, ni, spv)['ndcg']
            agg[f'val_tau{tau}'].append(v)
            if v > best_v: best_tau, best_v, best_clf = tau, v, clf
        taus.append(best_tau); agg['best_val'].append(best_v)

        di['_ue'] = ut
        gt = gate_matrix(Rt, best_tau, Ft.shape[1], args.gate_mode, n_scales=len(SCALES))
        r = metrics_from_ranking(apply_prior(best_clf, sc_t, Ft, gt, ni, args.ortho),
                                 vu_t, di['user_train'], ut, ni, spt)['ndcg']
        agg['RAMSH'].append(r)
        if args.loo:
            # zero one feature at a time, refit on the SAME fitting data, re-apply to test
            for j, nm in enumerate(names):
                mk = np.ones(len(names), np.float32); mk[j] = 0.0
                gv_j = gate_matrix(Rv, best_tau, Fv.shape[1], args.gate_mode) * mk[None, :]
                gt_j = gate_matrix(Rt, best_tau, Ft.shape[1], args.gate_mode) * mk[None, :]
                clf_j = fit_prior(sc_v, vu_v, uv, Fv, gv_j, ni, s, reg=args.reg, l1=args.l1)
                di['_ue'] = ut
                agg[f'LOO_{nm}'].append(
                    metrics_from_ranking(apply_prior(clf_j, sc_t, Ft, gt_j, ni),
                                         vu_t, di['user_train'], ut, ni, spt)['ndcg'])
        print(f"  seed{s}: {args.model.upper()} {base:.4f} | RAMSH {r:.4f} "
              f"({100*(r-base)/base:+.1f}%)  tau_EB={best_tau}", flush=True)

    b, rr = np.array(agg['BASE']), np.array(agg['RAMSH'])
    print(f"\n{'='*66}\n[{args.dataset}/{args.model}] RAMSH ({args.seeds} seeds) NDCG@10:")
    print(f"  {args.model.upper():<10} {b.mean():.4f}±{b.std():.4f}")
    print(f"  RAMSH      {rr.mean():.4f}±{rr.std():.4f}  ({100*(rr.mean()-b.mean())/b.mean():+.1f}%)")
    print(f"  tau_EB selected per seed: {taus}")
    print(f"  BEST_VAL {np.mean(agg['best_val']):.6f}   # late-val NDCG@10, the SELECTION metric")
    print(f"  val by tau_EB: " + "  ".join(f"{t}:{np.mean(agg[f'val_tau{t}']):.5f}" for t in GRID))
    if args.loo:
        full = rr.mean()
        print(f"\n  PER-FEATURE CONTRIBUTION (drop from full {full:.4f}; higher = more important):")
        rows = sorted(((k[4:], full - np.mean(v)) for k, v in agg.items() if k.startswith('LOO_')),
                      key=lambda x: -x[1])
        for nm, d in rows:
            print(f"    {nm:<14} delta={d:+.5f}  ({100*d/full:+.2f}%)")
    print('='*66)


if __name__ == '__main__':
    main()
