"""Popularity-only control: rank candidates by item demand features
ALONE, no backbone. Closes the stated limitation that the shuffle control was the only evidence the
candidate side is not a popularity rule.

Two user-invariant rules, each selected on the late-val slice where it has a knob:
  static : score_j = log(1 + n_j)                       (lifetime popularity, no knob)
  recency: score_j = g_j * log(1 + c_j(tau))            ((w, tau_EB) selected on late-val)

Both are deterministic given the split (no training), so one evaluation per dataset. Comparators come
from the tied fourway (backbone alone / + candidate side).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))

from evaluator import _get_valid_users                                  # noqa: E402
from utils import get_device                                            # noqa: E402
from candidate_gauntlet import metrics_from_ranking                     # noqa: E402
from true_dynamics import load_gold, TrueDynamics                       # noqa: E402
from cross_domain_true import train_tuned_sasrec                        # noqa: E402
from ramsh import multiscale_features, eb_gate                          # noqa: E402
from stages_fourway import build_item_times, FOLDER, WINDOW_GRID, TAU_EB_GRID  # noqa: E402


def rank_metrics(prior, users, utr, ue, ni, spop):
    sc = np.broadcast_to(prior[None, 1:ni + 1], (len(users), ni)).copy()
    return metrics_from_ranking(sc, users, utr, ue, ni, spop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m', choices=list(FOLDER))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--out', default='runs/pop_only')
    a = ap.parse_args()

    dev = get_device(a.device)
    folder = FOLDER[a.dataset]
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath)
    ni_all = int(I.max())
    span = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * span
    rr_cut = Tt.min() + 0.925 * span
    test_cut = Tt.min() + 0.95 * span

    # the split and eval sets are deterministic; the backbone is loaded only to reuse its data dict
    m, di, ar = train_tuned_sasrec(a.dataset, folder, 42, dev, dpath, a.epochs, 'steer',
                                   tmode='', warmup=20)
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
    vu_sel = [u for u in vu_v if u in uv_rr]

    dyn = TrueDynamics(I, Tt, Cc, ni_all, val_cut)
    it_real = build_item_times(I, Tt, ni_all)

    out = {'dataset': a.dataset}
    # static popularity: no knob
    (Fv0, _, _), (Ft0, _, _) = (multiscale_features(it_real, dyn.alpha, ni_all, c, scales=[7.0])
                                for c in (val_cut, test_cut))
    spt = np.expm1(Ft0[:, 0])
    r = rank_metrics(Ft0[:, 0], vu_t, di['user_train'], ut, ni, spt)
    out['static_pop'] = {'hr@10': r['hr@10'], 'ndcg@10': r['ndcg@10'],
                         'hr@20': r['hr@20'], 'ndcg@20': r['ndcg@20']}
    print(f"[{a.dataset}] static popularity  HR@10 {r['hr@10']:.4f}  NDCG@10 {r['ndcg@10']:.4f}",
          flush=True)

    # recency rule: (w, tau_EB) on late-val
    best = (-1.0, None)
    for w in WINDOW_GRID:
        (Fv, _, Rv), (Ft, _, Rt) = (multiscale_features(it_real, dyn.alpha, ni_all, c, scales=[w])
                                    for c in (val_cut, test_cut))
        for tau in TAU_EB_GRID:
            pv = eb_gate(Rv, tau) * Fv[:, 1]
            v = rank_metrics(pv, vu_sel, di['user_train'], uv_rr, ni,
                             np.expm1(Fv[:, 0]))['ndcg@10']
            if v > best[0]:
                best = (v, (w, tau, eb_gate(Rt, tau) * Ft[:, 1]))
    w_b, tau_b, pt = best[1]
    r = rank_metrics(pt, vu_t, di['user_train'], ut, ni, spt)
    out['recency_rule'] = {'w': w_b, 'tau_eb': tau_b, 'hr@10': r['hr@10'], 'ndcg@10': r['ndcg@10'],
                           'hr@20': r['hr@20'], 'ndcg@20': r['ndcg@20']}
    print(f"[{a.dataset}] recency rule (w={int(w_b)}d, tau_EB={tau_b:g})  "
          f"HR@10 {r['hr@10']:.4f}  NDCG@10 {r['ndcg@10']:.4f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f'{a.dataset}.json'), 'w'), indent=1)
    print(f"wrote {a.out}/{a.dataset}.json", flush=True)


if __name__ == '__main__':
    main()
