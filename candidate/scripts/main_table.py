"""Table 3 for the v2 paper: HR@10/@20 and NDCG@10/@20, 5 seeds, in v1's exact format + significance.

PROTOCOL (identical for every arm, and identical to the baselines in baselines/*/benchmark.py)
----------------------------------------------------------------------------------------------
  * global CHRONOLOGICAL split 90/5/5; cold items dropped from val/test
  * train to the budget, keep the BEST-VALIDATION checkpoint (NDCG@10), touch TEST once
  * FULL ranking over the catalogue, train items masked
  * evaluated on ALL valid test users -- the same convention v1 and the baseline scripts use.
    (Our earlier tables used the users common to every arm, needed for paired CIs, which shifted
     absolute values by up to 14% and made them non-comparable to the baseline columns.)
  * per-user scores are dumped so paired significance can be computed WITHOUT re-running anything

ARMS
  B  STEER               v1's own post-search config (TUNED_STEER), warmup=20
  D  STEER + candidate   post-hoc re-ranker on the FROZEN STEER backbone
                         recency window SELECTED ON VALIDATION from WINDOW_GRID, per dataset per seed

SASRec IS NOT COMPUTED HERE. It comes from baselines/sasrec/benchmark.py like every other baseline, so
the table contains exactly ONE SASRec number. Our pipeline enforces warmup=20 (STEER needs >=20 epochs);
the baseline runners do not, so each baseline takes its own best-validation checkpoint whenever it falls
-- DiffRec may peak in a handful of epochs, SASRec peaks early on sparse data. Forcing one warmup on all
models would handicap whichever model does not fit the rule. Computing SASRec through OUR pipeline gave
0.0027 on health versus 0.0035 through the baseline runner: the same model, two numbers, and the weaker
one would have inflated every gain we report.

WHY A SINGLE WINDOW RATHER THAN THE 4-SCALE BANK
  Multi-scale wins only on 30Music (+8.6%) and loses on health (-5.1%), ties on beauty, loses on ML-1M.
  Three of four datasets prefer the single window, its mechanism is not in question, and it avoids the
  unanswerable "why 7/30/90/365?". The bank is reported as an ABLATION (--bank multi) rather than as
  the method. The window is chosen on validation, never on test.

Usage:
  python candidate/scripts/main_table.py --dataset health --seeds 5 --device cuda
  python candidate/scripts/main_table.py --dataset health --seeds 5 --device cuda --bank multi   # ablation
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluator import _get_valid_users
from utils import get_device
from candidate_gauntlet import user_scores, metrics_from_ranking
from true_dynamics import load_gold, TrueDynamics
from ramsh import multiscale_features, gate_matrix, fit_prior, apply_prior
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'baselines', 'preprec'))
from cross_domain_true import train_tuned_sasrec

FOLDER = {'ml-1m': 'ml-1m', '30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health',
          'steam': 'steam', 'steam20': 'steam20'}
WINDOW_GRID = [7., 14., 30., 60., 90., 180., 365.]      # val-selected, never test-selected
MULTI = [7., 30., 90., 365.]                            # the ablation bank
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]              # selected on late-val, like the window
# NOTE: this was hardcoded to 0 ("the gate changed no verdict anywhere"), generalised from a
# rolling-origin analysis run on a different configuration. That was wrong for Beauty, where the
# headline run's own validation trace reads 0.0:0.00216 ... 20.0:0.00397 -- the gate nearly doubles
# validation there, and disabling it cost ~10% (0.0046 -> 0.0042). tau_EB is an ordinary hyperparameter;
# select it on validation like every other one.
METRICS = ('ndcg@10', 'hr@10', 'ndcg@20', 'hr@20')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='health')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--bank', default='single', choices=['single', 'multi'])
    ap.add_argument('--features', default='ours', choices=['ours', 'preprec'],
                    help="'preprec' swaps our decayed-demand features for PrepRec's percentile-ranked "
                         "popularity-dynamics representation, in the SAME candidate slot, on the SAME "
                         "frozen backbone, protocol and seeds. PrepRec is the closest "
                         "prior work, so this is the comparison that answers it. NOTE: this is their "
                         "REPRESENTATION reimplemented (baselines/preprec/preprec_features.py), not "
                         "their full pre-trained zero-shot model -- label it as such in the paper.")
    ap.add_argument('--out', default='runs/table3')
    ap.add_argument('--tau_eb', default='select',
                    help="'select' picks tau_EB on the late-val slice from the grid; or a fixed number.")
    ap.add_argument('--warmup', type=int, default=20,
                    help='min epoch eligible for best-val selection. STEER needs >=20 by prior testing; '
                         'run with 0 to quantify the effect. NOT selectable on validation (see below).')
    ap.add_argument('--backbone', default='steer', choices=['steer', 'sasrec'],
                    help="which frozen backbone the candidate side sits on. 'sasrec' uses the TUNED "
                         "SASRec config reported in Table III with no temporal features anywhere, so the "
                         "row answers the question the fourway cannot: does the published baseline plus "
                         "the candidate side match published STEER? The fourway's 'candidate side only' "
                         "row is NOT this -- it is STEER's architecture and STEER's hyperparameters with "
                         "t_mode blanked, not the separately searched SASRec.")
    ap.add_argument('--steer_cfg', default=None,
                    help="JSON dict overriding TUNED_STEER[dataset] for this run, e.g. "
                         "'{\"lr\":0.000199,\"l2_decay\":0.0001,\"dropout\":0.117,\"maxlen\":35}'. "
                         "Added for Beauty, whose reported config (maxlen=15) is not a point in the "
                         "search space the paper declares and had no joint search of its own; the "
                         "replay search in runs/jrs_steer_beauty.json selected the values above on "
                         "validation. Patching here rather than editing TUNED_STEER keeps every number "
                         "already produced from the old config reproducible.")
    a = ap.parse_args()

    if a.steer_cfg:
        import cross_domain_true as _cdt
        patch = json.loads(a.steer_cfg)
        before = dict(_cdt.TUNED_STEER[a.dataset])
        _cdt.TUNED_STEER[a.dataset] = {**before, **patch}
        print(f"  STEER CONFIG OVERRIDE for {a.dataset}\n"
              f"    was: {before}\n"
              f"    now: {_cdt.TUNED_STEER[a.dataset]}", flush=True)

    dev = get_device(a.device)
    folder = FOLDER[a.dataset]
    ddir = os.path.join('data', 'gold', folder)
    dpath = os.path.join(ddir, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath)
    NI = int(I.max())
    rng0 = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * rng0
    rr_cut = Tt.min() + 0.925 * rng0          # late-val slice: used ONLY to select the window
    test_cut = Tt.min() + 0.95 * rng0
    dyn = TrueDynamics(I, Tt, Cc, NI, val_cut)

    order = np.argsort(Tt, kind='stable')
    item_times = {}
    for j, t in zip(I[order], Tt[order]):
        if 0 < j <= NI:
            item_times.setdefault(int(j), []).append(float(t))
    item_times = {j: np.asarray(v) for j, v in item_times.items()}

    if a.features == 'preprec':
        # PrepRec has no window/bank hyperparameter -- one fixed representation, so a single arm.
        from preprec_features import preprec_plus_static
        def _pp(cut):
            # preprec_plus_static returns (F, names); the third slot is the EB evidence vector, which
            # PrepRec has no analogue for -- zeros disable the gate for this arm, which is correct since
            # their representation is already a percentile rank.
            F, names = preprec_plus_static(item_times, dyn.alpha, NI, cut)
            return F, names, np.zeros(len(F))
        grid = [None]
        feats = {None: (_pp(val_cut), _pp(test_cut), [90.])}
    else:
        grid = WINDOW_GRID if a.bank == 'single' else [None]
        feats = {}
        for w in grid:
            sc_set = [w] if a.bank == 'single' else MULTI
            feats[w] = (multiscale_features(item_times, dyn.alpha, NI, val_cut, scales=sc_set),
                        multiscale_features(item_times, dyn.alpha, NI, test_cut, scales=sc_set),
                        sc_set)

    print(f"[{a.dataset}] TABLE 3  seeds={a.seeds}  bank={a.bank}  tau_EB={a.tau_eb}  "
          f"backbone={a.backbone}\n"
          f"  rows: frozen {a.backbone} backbone, then {a.backbone}+candidate"
          + (f"  (window selected on late-val from {[int(x) for x in WINDOW_GRID]})"
             if a.bank == 'single' else f"  (fixed bank {[int(x) for x in MULTI]})"), flush=True)

    agg = defaultdict(lambda: defaultdict(list))     # agg[arm][metric] = [per-seed]
    peruser = defaultdict(dict)                      # peruser[arm][seed] = {user: ndcg@10}
    picked = []

    for s in range(42, 42 + a.seeds):
        for bb in (a.backbone,):
            m, di, ar = train_tuned_sasrec(a.dataset, folder, s, dev, dpath, a.epochs, bb,
                                           warmup=a.warmup)
            ni = di['num_items']
            uv, ut = di['user_val'], di['user_test']
            vu_t = _get_valid_users(di['user_train'], ut)
            sc_t = user_scores(m, di, ar.maxlen, dev, vu_t)
            spt = np.expm1(feats[grid[0]][1][0][:, 0])
            di['_ue'] = ut
            r = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)
            arm = 'B'
            for k in METRICS:
                agg[arm][k].append(r[k])
            peruser[arm][s] = dict(zip(r['users_kept'].tolist(), r['per_user'].tolist()))

            # The candidate side is backbone-agnostic, so baseline+re-ranker rows are
            # supported directly (--backbone sasrec).

            # ---- candidate side on the FROZEN steer backbone ----
            vu_v = _get_valid_users(di['user_train'], uv)
            sc_v = user_scores(m, di, ar.maxlen, dev, vu_v)
            late = {}
            m_late = (Tt >= rr_cut) & (Tt < test_cut)
            for u_, i_ in zip(U[m_late], I[m_late]):
                if u_ in uv and i_ in uv[u_]:
                    late.setdefault(u_, []).append(int(i_))
            uv_rr = late if late else uv
            sel_mask = np.array([u in uv_rr for u in vu_v])
            vu_sel = [u for u in vu_v if u in uv_rr]

            taus = TAU_EB_GRID if a.tau_eb == 'select' else [float(a.tau_eb)]
            best = (-1.0, None, None, None, None)
            for w in grid:
                (Fv, _, Rv), (Ft, _, Rt), sc_set = feats[w]
                for tau in taus:
                    gv = gate_matrix(Rv, tau, Fv.shape[1], 'recency', n_scales=len(sc_set))
                    clf = fit_prior(sc_v, vu_v, uv, Fv, gv, ni, s)
                    di['_ue'] = uv_rr
                    v = metrics_from_ranking(apply_prior(clf, sc_v, Fv, gv, ni)[sel_mask], vu_sel,
                                             di['user_train'], uv_rr, ni,
                                             np.expm1(Fv[:, 0]))['ndcg@10']
                    if v > best[0]:
                        best = (v, clf, w, sc_set, tau)
            _, clf, w_best, sc_set, tau_best = best
            picked.append((w_best, tau_best))
            (_, _, _), (Ft, _, Rt), _ = feats[w_best]
            gt = gate_matrix(Rt, tau_best, Ft.shape[1], 'recency', n_scales=len(sc_set))
            di['_ue'] = ut
            r = metrics_from_ranking(apply_prior(clf, sc_t, Ft, gt, ni), vu_t,
                                     di['user_train'], ut, ni, np.expm1(Ft[:, 0]))
            for k in METRICS:
                agg['D'][k].append(r[k])
            peruser['D'][s] = dict(zip(r['users_kept'].tolist(), r['per_user'].tolist()))
        print(f"  seed{s} done", flush=True)

    os.makedirs(a.out, exist_ok=True)
    tag = (f"{a.dataset}_" + ("preprec" if a.features == 'preprec' else a.bank)
           + ("" if a.warmup == 20 else f"_w{a.warmup}")
           + ("" if a.tau_eb == 'select' else f"_tau{a.tau_eb}"))
    with open(os.path.join(a.out, f'{tag}.json'), 'w') as f:
        json.dump({arm: {k: agg[arm][k] for k in METRICS} for arm in ('B', 'D')}, f, indent=1)
    # per-user grid for paired significance, computed later without re-running anything
    arms = ['B', 'D']
    common = sorted(set.intersection(*[set(peruser[x][s]) for x in arms for s in peruser[x]]))
    gridarr = np.array([[[peruser[x][s][u] for u in common] for s in sorted(peruser[x])]
                        for x in arms])
    np.savez_compressed(os.path.join(a.out, f'{tag}_peruser.npz'),
                        grid=gridarr, arms=np.array(arms), users=np.array(common))

    print(f"\n{'='*86}\n[{a.dataset}] TABLE 3  ({a.seeds} seeds, mean +/- std, all valid test users)"
          f"\n{'='*86}")
    print(f"  {'arm':<22}" + "".join(f"{k:>16}" for k in METRICS))
    for arm, nm in [('B', 'STEER'), ('D', 'STEER + candidate')]:
        row = "".join(f"{np.mean(agg[arm][k]):>10.4f}±{np.std(agg[arm][k]):<5.4f}" for k in METRICS)
        print(f"  {nm:<22}{row}")
    print(f"\n  gain of D over B:  " + "  ".join(
        f"{k}: {100*(np.mean(agg['D'][k])-np.mean(agg['B'][k]))/max(np.mean(agg['B'][k]),1e-12):+.1f}%"
        for k in METRICS))
    print("  (SASRec and all other baselines come from baselines/*/benchmark.py -- one number per model)")
    if a.bank == 'single':
        print(f"  (window, tau_EB) selected per seed: "
              f"{[(int(w) if w else None, t) for w, t in picked]}")
    print(f"  dumped -> {a.out}/{tag}.json  and  {tag}_peruser.npz")
    print('=' * 86)


if __name__ == '__main__':
    main()
