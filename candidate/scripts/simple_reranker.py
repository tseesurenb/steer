"""Simple re-ranker baselines: backbone score plus ONE (or two) trivial item features.

The paper shows the 5-input candidate side beats the backbone
and that user-invariant rules without the score do not reach it. The missing middle is a trivial
re-ranker that KEEPS the score and adds one simple column. If score+log-popularity already
captures most of the gain, the lifecycle vector is over-engineered. This measures that directly.

Design:
  * datasets ml-1m / 30m / health, 10 seeds, cached t_mode='' STEER backbones from the fourway.
  * every arm fit with the published combiner protocol (fit_prior on val, hparams on late-val).
  * (w, tau_EB) retuned PER ARM on the late-val slice, same grids as the headline. Arms without
    the demand column have nothing to tune.
  * score-only is NOT fit: the backbone row IS score-only (monotone map).
  * report absolute deltas with seed CIs first; share-of-gain secondary, per-seed, NA if the
    full-minus-backbone CI includes zero.

Arms (single-window features: F columns = [log_static, log_c{w}d, staleness, age]):
  backbone          the cached backbone ranking, no fit
  +logn             score + log n_j                       (lifetime popularity)
  +stale            score + s_j
  +age              score + a_j
  +logc             score + log c_j(tau), tau_EB=0        (ungated demand, w tuned)
  +gc               score + g_j log c_j(tau)              (gated demand, w and tau_EB tuned)
  +logn+stale       score + [log n_j, s_j]                (no-demand foil)
  full              score + [log n, g log c, s, a]        (published candidate side, reproduced)

Usage: python candidate/scripts/simple_reranker.py --dataset 30m --seeds 10 --device cuda
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, _SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluator import _get_valid_users                                       # noqa: E402
from utils import get_device                                                 # noqa: E402
from candidate_gauntlet import user_scores, metrics_from_ranking             # noqa: E402
from true_dynamics import load_gold, TrueDynamics                            # noqa: E402
from cross_domain_true import train_tuned_sasrec                             # noqa: E402
from ramsh import multiscale_features, gate_matrix, fit_prior, apply_prior   # noqa: E402

FOLDER = {'30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health', 'ml-1m': 'ml-1m'}
WINDOW_GRID = [7., 14., 30., 60., 90., 180., 365.]
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]
METRICS = ('hr@10', 'ndcg@10', 'hr@20', 'ndcg@20')

# name -> (columns of the 4-col single-window F, does the demand column participate, gate tuned)
# column indices: 0 log_static, 1 log_c, 2 staleness, 3 age
ARMS = [
    ('+logn',       [0],          False, False),
    ('+stale',      [2],          False, False),
    ('+age',        [3],          False, False),
    ('+logc',       [1],          True,  False),
    ('+gc',         [1],          True,  True),
    ('+logn+stale', [0, 2],       False, False),
    ('full',        [0, 1, 2, 3], True,  True),
]


def build_item_times(I, Tt, ni):
    d = {}
    order = np.argsort(Tt, kind='stable')
    for j, t in zip(I[order], Tt[order]):
        if 0 < j <= ni:
            d.setdefault(int(j), []).append(float(t))
    return {j: np.asarray(v) for j, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m', choices=list(FOLDER))
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--out', default='runs/simple_reranker')
    a = ap.parse_args()

    dev = get_device(a.device)
    folder = FOLDER[a.dataset]
    ddir = os.path.join('data', 'gold', folder)
    dpath = os.path.join(ddir, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath)
    ni_all = int(I.max())
    span = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * span
    rr_cut = Tt.min() + 0.925 * span
    test_cut = Tt.min() + 0.95 * span

    dyn = TrueDynamics(I, Tt, Cc, ni_all, val_cut)
    it_real = build_item_times(I, Tt, ni_all)
    feats = {w: (multiscale_features(it_real, dyn.alpha, ni_all, val_cut, scales=[w]),
                 multiscale_features(it_real, dyn.alpha, ni_all, test_cut, scales=[w]))
             for w in WINDOW_GRID}

    print(f"\n[{a.dataset}] SIMPLE RE-RANKER BASELINES, {a.seeds} seeds, cached t_mode='' backbone")
    print(f"  every arm: published combiner protocol, (w, tau_EB) tuned PER ARM on late-val")
    print("=" * 100, flush=True)

    acc = defaultdict(lambda: defaultdict(list))
    picked = defaultdict(list)
    for s in range(42, 42 + a.seeds):
        m, di, ar = train_tuned_sasrec(a.dataset, folder, s, dev, dpath, a.epochs,
                                       'steer', tmode='', warmup=a.warmup)
        ni = di['num_items']
        uv, ut = di['user_val'], di['user_test']
        vu_v = _get_valid_users(di['user_train'], uv)
        vu_t = _get_valid_users(di['user_train'], ut)
        late = {}
        m_late = (Tt >= rr_cut) & (Tt < test_cut)
        for u_, i_ in zip(U[m_late], I[m_late]):
            if u_ in uv and i_ in uv[u_]:
                late.setdefault(u_, []).append(int(i_))
        uv_rr = late if late else uv
        sel_mask = np.array([u in uv_rr for u in vu_v])
        vu_sel = [u for u in vu_v if u in uv_rr]
        sc_v = user_scores(m, di, ar.maxlen, dev, vu_v)
        sc_t = user_scores(m, di, ar.maxlen, dev, vu_t)

        spt = np.expm1(feats[WINDOW_GRID[0]][1][0][:, 0])
        di['_ue'] = ut
        r = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)
        for k in METRICS:
            acc['backbone'][k].append(r[k])
        print(f"  seed{s} backbone NDCG@10 {r['ndcg@10']:.4f}", flush=True)

        for name, cols, uses_c, tunes_gate in ARMS:
            grid_w = WINDOW_GRID if uses_c else [WINDOW_GRID[0]]
            grid_t = TAU_EB_GRID if tunes_gate else [0.0]
            best = (-1.0, None, None, None)
            for w in grid_w:
                (Fv, _, Rv), (Ft, _, Rt) = feats[w]
                for tau in grid_t:
                    gv = gate_matrix(Rv, tau, Fv.shape[1], 'recency', n_scales=1)
                    Fv_sub = (Fv * gv)[:, cols]
                    ones_v = np.ones_like(Fv_sub)
                    clf = fit_prior(sc_v, vu_v, uv, Fv_sub, ones_v, ni, s)
                    di['_ue'] = uv_rr
                    v = metrics_from_ranking(
                        apply_prior(clf, sc_v, Fv_sub, ones_v, ni)[sel_mask],
                        vu_sel, di['user_train'], uv_rr, ni,
                        np.expm1(Fv[:, 0]))['ndcg@10']
                    if v > best[0]:
                        best = (v, clf, w, tau)
            _, clf, w_best, tau_best = best
            picked[name].append((w_best, tau_best))
            (_, _, _), (Ft, _, Rt) = feats[w_best]
            gt = gate_matrix(Rt, tau_best, Ft.shape[1], 'recency', n_scales=1)
            Ft_sub = (Ft * gt)[:, cols]
            ones_t = np.ones_like(Ft_sub)
            di['_ue'] = ut
            r = metrics_from_ranking(apply_prior(clf, sc_t, Ft_sub, ones_t, ni),
                                     vu_t, di['user_train'], ut, ni, spt)
            for k in METRICS:
                acc[name][k].append(r[k])
            extra = f" (w={int(w_best)}d, tau={tau_best:g})" if uses_c else ""
            print(f"    seed{s} {name:<12} NDCG@10 {r['ndcg@10']:.4f}{extra}", flush=True)

    order = ['backbone'] + [n for n, _, _, _ in ARMS]
    print("\n" + "=" * 100)
    print(f"[{a.dataset}] mean over {a.seeds} seeds")
    print(f"  {'arm':<14}{'HR@10':>14}{'NDCG@10':>14}{'HR@20':>14}{'NDCG@20':>14}")
    for t in order:
        cells = []
        for k in METRICS:
            v = np.asarray(acc[t][k])
            cells.append(f'{v.mean():.4f}+-{v.std(ddof=1) if v.size > 1 else 0.0:.4f}')
        print(f"  {t:<14}" + "".join(f'{c:>14}' for c in cells))

    print("\n  paired per-seed deltas vs backbone, NDCG@10 x 1e-3, 95% seed CI:")
    base = np.asarray(acc['backbone']['ndcg@10'])
    fullg = np.asarray(acc['full']['ndcg@10']) - base
    hw_f = 1.96 * fullg.std(ddof=1) / np.sqrt(fullg.size) if fullg.size > 1 else 0.0
    full_ok = (fullg.mean() - hw_f) > 0
    for t in order[1:]:
        d = np.asarray(acc[t]['ndcg@10']) - base
        hw = 1.96 * d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else 0.0
        beats = float((d > 0).mean())
        line = (f"    {t:<14}{1e3*d.mean():+.3f}  CI [{1e3*(d.mean()-hw):+.3f}, "
                f"{1e3*(d.mean()+hw):+.3f}]  beats backbone {100*beats:.0f}% of seeds")
        if full_ok and t != 'full':
            sh = d / fullg
            shw = 1.96 * sh.std(ddof=1) / np.sqrt(sh.size)
            line += f"  share of full gain {sh.mean():+.2f} CI [{sh.mean()-shw:+.2f}, {sh.mean()+shw:+.2f}]"
        elif t != 'full':
            line += "  share NA (full-vs-backbone CI includes 0)"
        print(line)
    for t in ('+logc', '+gc', 'full'):
        print(f"  (w, tau_EB) per seed, {t}: {[(int(w), x) for w, x in picked[t]]}")
    print("=" * 100)

    os.makedirs(a.out, exist_ok=True)
    dump = {t: {k: list(map(float, v)) for k, v in acc[t].items()} for t in order}
    with open(os.path.join(a.out, f'{a.dataset}.json'), 'w') as f:
        json.dump({'dataset': a.dataset, 'seeds': a.seeds,
                   'window_grid': WINDOW_GRID, 'tau_eb_grid': TAU_EB_GRID,
                   'picked': {t: [[float(w), float(x)] for w, x in picked[t]] for t in picked},
                   'rows': dump}, f, indent=2)
    print(f"  wrote {os.path.join(a.out, f'{a.dataset}.json')}")


if __name__ == '__main__':
    main()
