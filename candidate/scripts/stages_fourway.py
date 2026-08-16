"""Table VIII rebuilt as ONE experiment: the four placements of temporal information.

WHY THIS EXISTS
---------------
The published stage table is assembled from two different experiments. Its first two rows come from
runs/ablation_fix (fixed hyperparameters, 5 seeds) and its last row from the main benchmark (tuned,
10 seeds), so the step from "input side only" to "full STEER" changes the candidate side AND the seed
count AND the hyperparameter selection at the same time. It also has no row for the candidate side on
its own, so it cannot say whether the candidate side needs the input side or works without it.

The two-way grid in runs/headline/*_grid.npz does have a candidate-only arm, but it cannot be pasted
into that table: its arm A is a plain SASRec, whereas the stage table's first row is STEER's own
configuration with the temporal features switched off, and the two evaluate on different user sets
(grid "neither" is .0556 on 30Music where the stage table says .0526).

So all four rows are produced here, in one pass, at one configuration:

    neither          STEER config, t_mode=''            backbone only
    input only       STEER config, t_mode=lnAC_WHYM     backbone only
    candidate only   STEER config, t_mode=''            + RAMSH re-ranking
    both (full)      STEER config, t_mode=lnAC_WHYM     + RAMSH re-ranking

Row 3 minus row 1 is the candidate side alone. Row 4 minus row 2 is the candidate side on top of the
input side. Row 4 minus row 3 is what the input side adds once the candidate side is present. Each of
those differences now isolates exactly one thing, which is the property the current table lacks.

The two backbones are shared between rows: row 1 and row 3 use the SAME trained model, as do rows 2
and 4, so the candidate side is the only difference within each pair and the backbone cache is hit
twice per seed rather than trained twice.

Usage:
    python candidate/scripts/stages_fourway.py --dataset 30m --seeds 10 --device cuda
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
from cross_domain_true import train_tuned_sasrec, STEER_TMODE                # noqa: E402
from ramsh import multiscale_features, gate_matrix, fit_prior, apply_prior   # noqa: E402

FOLDER = {'30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health', 'ml-1m': 'ml-1m'}

# The candidate side must be the one the headline table reports, or the full-model row here will not
# match Table III and the two cannot sit in the same paper. scripts/main_table.py is what produced the
# headline, and it uses the SINGLE window bank with both the window and tau_EB selected on the late
# validation slice. An earlier version of this script used the fixed four-scale bank with the gate off,
# copied from the stale method section, and came in 0.005 NDCG@10 low on ML-1M as a result.
WINDOW_GRID = [7., 14., 30., 60., 90., 180., 365.]
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]
METRICS = ('hr@10', 'ndcg@10', 'hr@20', 'ndcg@20')

# Computation order, not display order. `both_full` runs BEFORE `candidate_only` so that under
# --fix_hparams the window and gate the full model selects can be handed to the candidate-only row.
#
# The input side's t_mode is a parameter, not a constant, because the two feature groups it can carry
# are not the same kind of thing. `lnAC` are ITEM-GLOBAL statistics (last time, user count, age,
# cumulative count); `WHYM` are CALENDAR features of the interaction itself. The published input side
# is both at once, so its null against the candidate side does not say which group was redundant --
# and the item-global half is precisely what the candidate side already carries. Passing
# --t_mode WHYM builds the input side out of calendar alone, which is the arm that separates
# "the user side is redundant" from "the user side was carrying the item's information".
def build_rows(t_mode):
    return [('neither',        '',      False),
            ('input_only',     t_mode,  False),
            ('both_full',      t_mode,  True),
            ('candidate_only', '',      True)]


ROWS = build_rows(STEER_TMODE)
DISPLAY = ['neither', 'input_only', 'candidate_only', 'both_full']

LABEL = {'neither': 'Neither side', 'input_only': 'Input side only',
         'candidate_only': 'Candidate side only', 'both_full': 'Both sides (full STEER)'}


def build_item_times(I, Tt, ni):
    """item id -> its adoption timestamps, ascending."""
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
    ap.add_argument('--fix_hparams', action='store_true',
                    help='give the candidate-only row the window and gate the FULL model selected, '
                         'so the two candidate rows differ only in the input side. Required for any '
                         'claim that a component is unnecessary; without it the contrast mixes the '
                         'component effect with a hyperparameter effect.')
    ap.add_argument('--out', default='runs/stages4')
    ap.add_argument('--steer_cfg', default=None,
                    help="JSON dict overriding TUNED_STEER[dataset], same flag as main_table.py. Needed "
                         "on Beauty, whose Table III config was re-selected by the joint search; "
                         "without it these rows no longer match the headline table.")
    ap.add_argument('--iattn', action='store_true',
                    help='interval-biased attention on the INPUT-side rows: subtract a per-head '
                         'learnable decay in log1p(days between positions) from every attention '
                         'logit. Mechanism-level time, the injection route the placement study '
                         'never covered. Applies to input_only and both_full rows only.')
    ap.add_argument('--t_mode', default=STEER_TMODE,
                    help="what the INPUT side carries. Default is the published lnAC_WHYM (item-global "
                         "statistics AND calendar). Pass WHYM for calendar only, which is the arm that "
                         "asks whether the input side's null against the candidate side comes from the "
                         "input side being useless or from it duplicating the item-global information "
                         "the candidate side already has. Only the input_only and both_full rows change; "
                         "the two t_mode='' rows are unaffected and hit the same backbone cache.")
    a = ap.parse_args()

    # steer.py splits t_mode into (item, cyclic) on '_' and on nothing else, so a bare calendar string
    # like 'WHYM' is read as an ITEM-feature string, matches none of 'fln'/'AC', leaves cyclic empty,
    # and silently trains the no-temporal model. That mistake silently voids ablation rows. The tell is
    # that the input-side row comes out byte-identical to the neither row. Refuse it instead.
    if a.t_mode and '_' not in a.t_mode and any(c in a.t_mode for c in 'HWMY'):
        ap.error(f"--t_mode {a.t_mode!r} contains calendar letters but no '_' separator, so they would "
                 f"be parsed as item features and silently ignored. Write '_{a.t_mode}' for calendar "
                 f"only, or 'lnAC_{a.t_mode}' to keep the item features too. (Item-features-only arms "
                 f"like 'lnC' are fine without an underscore.)")

    rows = build_rows(a.t_mode)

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
    ni_all = int(I.max())
    span = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * span
    rr_cut = Tt.min() + 0.925 * span          # late-val slice, used ONLY to select window and tau_EB
    test_cut = Tt.min() + 0.95 * span

    dyn = TrueDynamics(I, Tt, Cc, ni_all, val_cut)
    it_real = build_item_times(I, Tt, ni_all)
    feats = {w: (multiscale_features(it_real, dyn.alpha, ni_all, val_cut, scales=[w]),
                 multiscale_features(it_real, dyn.alpha, ni_all, test_cut, scales=[w]))
             for w in WINDOW_GRID}

    print(f"\n[{a.dataset}] FOUR PLACEMENTS OF TEMPORAL INFORMATION, one experiment")
    print(f"  STEER config throughout   t_mode='{a.t_mode}'   seeds={a.seeds}")
    print(f"  candidate side = SINGLE window from {[int(x) for x in WINDOW_GRID]} and tau_EB from "
          f"{TAU_EB_GRID}, both selected on the late-val slice (the headline setting)")
    print("  " + ("ABLATION MODE: candidate-only inherits the full model's window and gate, so the "
                  "two candidate rows differ only in the input side"
                  if a.fix_hparams else
                  "each row selects its own window and gate (best-of-each; NOT an isolated ablation)"))
    print("  rows 1 and 3 share one backbone; rows 2 and 4 share the other, so the candidate side "
          "is the only difference inside each pair")
    print("=" * 100, flush=True)

    acc = defaultdict(lambda: defaultdict(list))
    peruser = defaultdict(dict)          # peruser[row][seed] = {user: ndcg@10}
    picked = defaultdict(list)
    val_ndcg = defaultdict(list)         # val_ndcg[row][seed] = late-val ndcg@10 of the used setting
    for s in range(42, 42 + a.seeds):
        cache = {}
        forced = None
        for tag, tmode, use_cand in rows:
            # the memo key must include EVERYTHING that changes the backbone, not just t_mode --
            # keying by tmode alone would silently hand the plain backbone to variant rows
            row_iattn = bool(a.iattn and tag in ('input_only', 'both_full'))
            key = (tmode, row_iattn)
            if key not in cache:
                kw = dict(tmode=tmode, warmup=a.warmup)
                if row_iattn:
                    kw['iattn'] = True
                m, di, ar = train_tuned_sasrec(a.dataset, folder, s, dev, dpath, a.epochs,
                                               'steer', **kw)
                ni = di['num_items']
                uv, ut = di['user_val'], di['user_test']
                vu_v = _get_valid_users(di['user_train'], uv)
                vu_t = _get_valid_users(di['user_train'], ut)
                # the late-val users, which is where the window and gate are chosen
                late = {}
                m_late = (Tt >= rr_cut) & (Tt < test_cut)
                for u_, i_ in zip(U[m_late], I[m_late]):
                    if u_ in uv and i_ in uv[u_]:
                        late.setdefault(u_, []).append(int(i_))
                uv_rr = late if late else uv
                cache[key] = (di, ni, uv, ut, vu_v, vu_t, uv_rr,
                              np.array([u in uv_rr for u in vu_v]),
                              [u for u in vu_v if u in uv_rr],
                              user_scores(m, di, ar.maxlen, dev, vu_v),
                              user_scores(m, di, ar.maxlen, dev, vu_t))
            di, ni, uv, ut, vu_v, vu_t, uv_rr, sel_mask, vu_sel, sc_v, sc_t = cache[key]

            if use_cand:
                # Under --fix_hparams the candidate-only row inherits the window and gate that the
                # FULL model selected, so the two candidate rows differ in exactly one thing: the
                # input side. Without it each row selects its own window on its own validation, and a
                # difference between them mixes the component effect with a hyperparameter effect.
                # That is fine for "best of each", wrong for a claim that a component is unnecessary.
                grid_w = [forced[0]] if (a.fix_hparams and forced) else WINDOW_GRID
                grid_t = [forced[1]] if (a.fix_hparams and forced) else TAU_EB_GRID
                best = (-1.0, None, None, None)
                for w in grid_w:
                    (Fv, _, Rv), (Ft, _, Rt) = feats[w]
                    for tau in grid_t:
                        gv = gate_matrix(Rv, tau, Fv.shape[1], 'recency', n_scales=1)
                        # The combiner is always refitted: the two backbones give different score
                        # distributions, so reusing weights would compare miscalibrated systems.
                        clf = fit_prior(sc_v, vu_v, uv, Fv, gv, ni, s)
                        di['_ue'] = uv_rr
                        v = metrics_from_ranking(apply_prior(clf, sc_v, Fv, gv, ni)[sel_mask],
                                                 vu_sel, di['user_train'], uv_rr, ni,
                                                 np.expm1(Fv[:, 0]))['ndcg@10']
                        if v > best[0]:
                            best = (v, clf, w, tau)
                _, clf, w_best, tau_best = best
                if tag == 'both_full':
                    forced = (w_best, tau_best)
                picked[tag].append((w_best, tau_best))
                # late-val NDCG@10 of the selected setting. Stored because promoting ANY arm to the
                # headline requires showing validation would have chosen it -- test-side wins are not
                # selectable, and without this number that check cannot be run after the fact.
                val_ndcg[tag].append(float(best[0]))
                (_, _, _), (Ft, _, Rt) = feats[w_best]
                gt = gate_matrix(Rt, tau_best, Ft.shape[1], 'recency', n_scales=1)
                di['_ue'] = ut
                scored, spt = apply_prior(clf, sc_t, Ft, gt, ni), np.expm1(Ft[:, 0])
            else:
                di['_ue'] = ut
                scored, spt = sc_t, np.expm1(feats[WINDOW_GRID[0]][1][0][:, 0])

            r = metrics_from_ranking(scored, vu_t, di['user_train'], ut, ni, spt)
            for k in METRICS:
                acc[tag][k].append(r[k])
            # Per-user NDCG@10, kept so the contrasts below can be tested across USERS rather than
            # across seeds. Ten seeds measure training randomness on one fixed test set; on ML-1M that
            # set is 161 users, so a seed-level interval says nothing about whether the effect would
            # hold on other users. The user-level bootstrap addresses this.
            peruser[tag][s] = dict(zip(r['users_kept'].tolist(), r['per_user'].tolist()))
            extra = f"  (w={int(picked[tag][-1][0])}d, tau_EB={picked[tag][-1][1]:g})" if use_cand else ""
            print(f"  seed{s} {LABEL[tag]:<24} HR@10 {r['hr@10']:.4f}  "
                  f"NDCG@10 {r['ndcg@10']:.4f}{extra}", flush=True)

    print("\n" + "=" * 100)
    print(f"[{a.dataset}] mean over {a.seeds} seeds")
    print(f"  {'row':<26}{'HR@10':>16}{'NDCG@10':>16}{'HR@20':>16}{'NDCG@20':>16}")
    for tag in DISPLAY:
        cells = []
        for k in METRICS:
            v = np.asarray(acc[tag][k])
            cells.append(f'{v.mean():.4f}+-{v.std(ddof=1) if v.size > 1 else 0.0:.4f}')
        print(f"  {LABEL[tag]:<26}" + "".join(f'{c:>16}' for c in cells))
    for tag in ('candidate_only', 'both_full'):
        if picked[tag]:
            print(f"  (window, tau_EB) per seed, {LABEL[tag]}: "
                  f"{[(int(w), t) for w, t in picked[tag]]}")

    CONTRASTS = [('candidate_only', 'neither', 'candidate side alone'),
                 ('both_full', 'input_only', 'candidate side on top of input side'),
                 ('both_full', 'candidate_only', 'input side on top of candidate side'),
                 ('input_only', 'neither', 'input side alone')]

    print("\n  paired differences, NDCG@10, across SEEDS (training randomness only):")
    for hi, lo, what in CONTRASTS:
        d = np.asarray(acc[hi]['ndcg@10']) - np.asarray(acc[lo]['ndcg@10'])
        hw = 1.96 * d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else 0.0
        print(f"    {what:<38}{d.mean():+.5f}  95% CI [{d.mean()-hw:+.5f}, {d.mean()+hw:+.5f}]")

    # User-level paired bootstrap: average each user's NDCG over seeds first, then resample USERS.
    # This is the interval that speaks to whether the effect would hold on a different population,
    # which is what a claim about the method needs. Seed-level intervals cannot do that.
    rng = np.random.default_rng(0)
    print("\n  paired differences, NDCG@10, across USERS (10k bootstrap, seed-averaged per user):")
    boot_out = {}
    for hi, lo, what in CONTRASTS:
        common = set.intersection(*[set(peruser[t][s]) for t in (hi, lo) for s in peruser[t]])
        users = sorted(common)
        if not users:
            print(f"    {what:<38}no shared users"); continue
        dif = np.array([np.mean([peruser[hi][s][u] - peruser[lo][s][u] for s in peruser[hi]])
                        for u in users])
        idx = rng.integers(0, len(dif), size=(10000, len(dif)))
        bs = dif[idx].mean(axis=1)
        lo_ci, hi_ci = np.percentile(bs, [2.5, 97.5])
        win = float((dif > 0).mean())
        verdict = 'excludes 0' if lo_ci > 0 or hi_ci < 0 else 'contains 0'
        boot_out[what] = dict(delta=float(dif.mean()), lo=float(lo_ci), hi=float(hi_ci),
                              n_users=len(dif), win_rate=win)
        print(f"    {what:<38}{dif.mean():+.5f}  95% CI [{lo_ci:+.5f}, {hi_ci:+.5f}]  "
              f"n={len(dif):,}  win {100*win:.1f}%  {verdict}")
    print("=" * 100)

    os.makedirs(a.out, exist_ok=True)
    dump = {t: {k: list(map(float, v)) for k, v in acc[t].items()} for t in DISPLAY}
    with open(os.path.join(a.out, f'{a.dataset}.json'), 'w') as f:
        json.dump({'dataset': a.dataset, 'seeds': a.seeds, 't_mode': a.t_mode,
                   'bank': 'single', 'window_grid': WINDOW_GRID, 'tau_eb_grid': TAU_EB_GRID,
                   'fix_hparams': bool(a.fix_hparams),
                   'picked': {t: [[float(w), float(x)] for w, x in picked[t]] for t in picked},
                   'val_ndcg': {t: v for t, v in val_ndcg.items()},
                   'rows': dump, 'user_bootstrap': boot_out}, f, indent=2)
    print(f"  wrote {os.path.join(a.out, f'{a.dataset}.json')}")


if __name__ == '__main__':
    main()
