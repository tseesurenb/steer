"""Timestamp-shuffle negative control for the candidate side AS THE PAPER ACTUALLY RUNS IT.

The control targets RAMSH exactly as reported: multi-scale exponentially decayed demand at the
item's TRUE scale, fitted on the late validation slice. A shuffle control run against any other
re-ranker variant would not be evidence for the published numbers, because how demand over time
is measured is the one thing this control is about.

WHAT THE CONTROL DOES
---------------------
Permute interaction timestamps WITHIN the pre-boundary pool. Then:
  * which interactions fall before the boundary is unchanged, so every item's LIFETIME count is
    identical and so is the static popularity ranking,
  * the train/validation/test split is unchanged, and so is the backbone, which is trained once on
    real data and frozen for every arm,
  * only the fine temporal structure is destroyed: the decayed counts at 7, 30, 90 and 365 days,
    staleness and age.
If the candidate side's gain is genuinely about when demand happened, it has to collapse here. If it
survives, the gain was static popularity wearing a temporal costume.

The per-item scale correction alpha is computed from the REAL data and held fixed across arms. It
converts observed counts to true ones and is not a temporal quantity; letting it move with the
shuffle would change two things at once.

Usage:
    python candidate/scripts/shuffle_control_ramsh.py --dataset health --seeds 3 --device cuda
"""
import argparse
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
MULTI = [7., 30., 90., 365.]
TAU_EB = 0.0                      # the headline setting: reliability gate disabled


def build_item_times(I, Tt, ni):
    """item id -> its adoption timestamps, ascending."""
    d = {}
    order = np.argsort(Tt, kind='stable')
    for j, t in zip(I[order], Tt[order]):
        if 0 < j <= ni:
            d.setdefault(int(j), []).append(float(t))
    return {j: np.asarray(v) for j, v in d.items()}


def shuffled_times(Tt, boundary, seed):
    """Permute timestamps among interactions before `boundary`; leave the rest alone."""
    rng = np.random.default_rng(seed)
    out = Tt.copy()
    m = Tt < boundary
    pool = out[m]
    out[m] = pool[rng.permutation(len(pool))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='health', choices=list(FOLDER))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--backbone', default='steer', choices=['steer', 'sasrec'])
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    dev = get_device(a.device)
    folder = FOLDER[a.dataset]
    ddir = os.path.join('data', 'gold', folder)
    dpath = os.path.join(ddir, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath)
    ni_all = int(I.max())
    span = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * span
    rr_cut = Tt.min() + 0.925 * span                    # start of the late-validation slice
    test_cut = Tt.min() + 0.95 * span

    # alpha comes from the REAL data and is shared by every arm: it is a scale correction, not a
    # temporal signal, so the shuffle must not move it.
    dyn = TrueDynamics(I, Tt, Cc, ni_all, val_cut)
    it_real = build_item_times(I, Tt, ni_all)

    print(f"\n[{a.dataset}] TIMESTAMP-SHUFFLE CONTROL for the published candidate side (RAMSH)")
    print(f"  backbone={a.backbone} frozen  scales={MULTI}  tau_EB={TAU_EB}  seeds={a.seeds}")
    print("  shuffle permutes timestamps within the pre-boundary pool: lifetime counts and the "
          "split are unchanged, only recency is destroyed")
    print("=" * 92, flush=True)

    acc = defaultdict(list)
    for s in range(42, 42 + a.seeds):
        # features: real, and shuffled with a per-seed permutation
        it_shuf = build_item_times(I, shuffled_times(Tt, test_cut, s), ni_all)
        F = {}
        for tag, itm in (('real', it_real), ('shuf', it_shuf)):
            Fv, _, Rv = multiscale_features(itm, dyn.alpha, ni_all, val_cut, scales=MULTI)
            Ft, _, Rt = multiscale_features(itm, dyn.alpha, ni_all, test_cut, scales=MULTI)
            F[tag] = (Fv, Rv, Ft, Rt)

        m, di, ar = train_tuned_sasrec(a.dataset, folder, s, dev, dpath, a.epochs, a.backbone)
        ni = di['num_items']
        uv, ut = di['user_val'], di['user_test']
        vu_v = _get_valid_users(di['user_train'], uv)
        vu_t = _get_valid_users(di['user_train'], ut)
        sc_v = user_scores(m, di, ar.maxlen, dev, vu_v)
        sc_t = user_scores(m, di, ar.maxlen, dev, vu_t)

        spt = np.expm1(F['real'][2][:, 0])               # static popularity, for the tail breakdown
        di['_ue'] = ut
        base = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)['ndcg']
        acc['base'].append(base)

        # Score-only arm: fit the combiner on the backbone score ALONE. Ranking is then a monotone
        # function of the backbone score, so NDCG must equal the backbone's exactly. If it does not,
        # the difference between arms is fitting or calibration drift rather than the features, and
        # nothing else in this table can be trusted.
        Fz = np.zeros_like(F['real'][0])
        Gz = np.ones_like(Fz)
        clf_z = fit_prior(sc_v, vu_v, uv, Fz, Gz, ni, s)
        di['_ue'] = ut
        nd_z = metrics_from_ranking(apply_prior(clf_z, sc_t, np.zeros_like(F['real'][2]),
                                                np.ones_like(F['real'][2]), ni), vu_t,
                                    di['user_train'], ut, ni, spt)['ndcg']
        acc['scoreonly'].append(nd_z)

        names = ['score', 'log_static'] + [f'c{int(x)}d' for x in MULTI] + ['stale', 'age']
        row = [f"  seed{s}: backbone {base:.5f}"]
        clf_real = None
        for tag in ('real', 'shuf'):
            Fv, Rv, Ft, Rt = F[tag]
            gv = gate_matrix(Rv, TAU_EB, Fv.shape[1], 'recency', n_scales=len(MULTI))
            gt = gate_matrix(Rt, TAU_EB, Ft.shape[1], 'recency', n_scales=len(MULTI))
            clf = fit_prior(sc_v, vu_v, uv, Fv, gv, ni, s)
            if tag == 'real':
                clf_real = clf
            di['_ue'] = ut
            nd = metrics_from_ranking(apply_prior(clf, sc_t, Ft, gt, ni), vu_t,
                                      di['user_train'], ut, ni, spt)['ndcg']
            acc[tag].append(nd)
            row.append(f"{tag} {nd:.5f} ({100 * (nd - base) / base:+.1f}%)")
            # What the combiner decided to lean on. If the decayed-demand weights are large under
            # real time and collapse under shuffle, the mechanism is the recency signal itself and
            # not the mere presence of extra columns.
            w = (clf.named_steps['logisticregression'].coef_[0]
                 / clf.named_steps['standardscaler'].scale_)
            acc[f'w_{tag}'].append(w)
            print(f"      {tag:>4} weights: " +
                  "  ".join(f"{n}={v:+.3f}" for n, v in zip(names, w)), flush=True)

        # FROZEN-WEIGHT arm: fit on REAL validation features, then feed SHUFFLED features at test.
        # The refit arm above changes two things at once, because the combiner is also re-estimated on
        # noise and can pick up whatever spurious structure a finite validation slice offers. Freezing
        # the weights removes that second change, so what is left is purely "the numbers this model
        # relies on no longer carry real time". This is the stronger of the two and we report both.
        Fv_r, Rv_r, _, _ = F['real']
        _, _, Ft_s, Rt_s = F['shuf']
        gt_s = gate_matrix(Rt_s, TAU_EB, Ft_s.shape[1], 'recency', n_scales=len(MULTI))
        di['_ue'] = ut
        nd_fr = metrics_from_ranking(apply_prior(clf_real, sc_t, Ft_s, gt_s, ni), vu_t,
                                     di['user_train'], ut, ni, spt)['ndcg']
        acc['frozen'].append(nd_fr)
        row.append(f"frozen-w {nd_fr:.5f} ({100 * (nd_fr - base) / base:+.1f}%)")
        print(" | ".join(row), flush=True)

    def ci95(v):
        """Mean and half-width of a 95% interval across seeds (t is close enough to 2 here; we
        report the interval so the reader can see the spread, not to run a test on it)."""
        v = np.asarray(v, dtype=float)
        return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0

    b, r, sh, fr = (np.mean(acc[k]) for k in ('base', 'real', 'shuf', 'frozen'))
    g_real, g_shuf = 100 * (r - b) / b, 100 * (sh - b) / b
    g_froz = 100 * (fr - b) / b
    print("\n" + "=" * 92)
    print(f"[{a.dataset}] NDCG@10 over {a.seeds} seeds, frozen {a.backbone} backbone")
    print(f"  backbone alone              {b:.5f}")
    z = np.mean(acc['scoreonly'])
    print(f"  combiner on score only      {z:.5f}  (must equal the backbone; gap {abs(z - b):.2e})")
    print(f"  + candidate side, real time {r:.5f}  ({g_real:+.1f}%)")
    print(f"  + candidate side, shuffled  {sh:.5f}  ({g_shuf:+.1f}%)   [combiner refitted on shuffled]")
    print(f"  + candidate side, frozen w  {fr:.5f}  ({g_froz:+.1f}%)   [real-time combiner, shuffled "
          f"features at test]")
    print("\n  paired per-seed deltas against the same seed's backbone, NDCG@10 x 1e-3:")
    for tag, label in (('real', 'real time'), ('shuf', 'shuffled, refit'),
                       ('frozen', 'shuffled, frozen w')):
        d = 1e3 * (np.asarray(acc[tag]) - np.asarray(acc['base']))
        mu, hw = ci95(d)
        print(f"    {label:<20}{mu:+.3f}  95% CI [{mu - hw:+.3f}, {mu + hw:+.3f}]")
    names = ['score', 'log_static'] + [f'c{int(x)}d' for x in MULTI] + ['stale', 'age']
    wr, wsf = np.mean(acc['w_real'], axis=0), np.mean(acc['w_shuf'], axis=0)
    print("  mean combiner weights (real -> shuffled):")
    for k, n in enumerate(names):
        print(f"    {n:<11}{wr[k]:+.4f} -> {wsf[k]:+.4f}")
    if g_real > 0:
        kept = 100 * g_shuf / g_real
        print(f"  -> the shuffle leaves {kept:.0f}% of the gain standing "
              f"({'PASS, the gain is temporal' if kept < 25 else 'FAIL, the gain survives without real time'})")
    else:
        print("  -> no gain to destroy on this dataset; the control says nothing here")
    print("=" * 92)


if __name__ == '__main__':
    main()
