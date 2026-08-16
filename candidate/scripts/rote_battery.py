"""RoTE + the published candidate side .

RoTE is the best user-clock baseline. If the item clock still adds on top of it, no amount
of user-side temporal machinery substitutes for scoring-time item state, which is the
two-clock thesis in one experiment.

Per seed: train RoTE with its TUNED config (best_configs.py, the Table 2 numbers), keep the
best-val checkpoint, export full-catalogue score matrices for validation and test users, and
run the published candidate side unchanged: single window from {7..365}d and tau_EB from
{0..100} selected on the late-val slice, logistic combiner, test touched once.

Safety: asserts that RoTE's split (its own data.py) matches the load_gold split used to build
the lifecycle features, user by user. Both read the byte-identical gold file (md5 verified),
so item indices align by construction.

Usage: python candidate/scripts/rote_cand.py --dataset 30m --seeds 10 --device cuda
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

_DT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_DT, 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import _get_valid_users                                       # noqa: E402
from utils import get_device                                                 # noqa: E402
from candidate_gauntlet import metrics_from_ranking                          # noqa: E402
from true_dynamics import load_gold, TrueDynamics                            # noqa: E402
from ramsh import multiscale_features, gate_matrix, fit_prior, apply_prior   # noqa: E402

# Both trees own top-level modules named `data` and `models`, so the rote adapter is imported
# in a sandbox: dual_test's entries are swapped out of sys.modules, rote's are imported fresh,
# then dual_test's are restored. rb keeps references to its own data/models internally.
_ROTE = os.path.join(os.path.dirname(_DT), 'baselines', 'rote')
_CLASH = lambda n: n in ('data', 'models') or n.startswith('models.')        # noqa: E731
_saved = {n: sys.modules.pop(n) for n in list(sys.modules) if _CLASH(n)}
_rp = [os.path.join(_ROTE, 'code'), _ROTE]
for _q in reversed(_rp):
    sys.path.insert(0, _q)
import benchmark as rb                                                       # noqa: E402
for _n in [n for n in sys.modules if _CLASH(n)]:
    sys.modules.pop(_n)
sys.modules.update(_saved)
for _q in _rp:
    sys.path.remove(_q)
RoTESASRec = rb.RoTESASRec
rote_get_data = rb.get_data

FOLDER = {'30m': '30m', 'health': 'aws-health', 'ml-1m': 'ml-1m', 'beauty': 'aws-beauty'}
CFG = {  # baselines/best_configs.py, the configs behind Table 2's RoTE rows
    '30m':    dict(lr=0.000952, l2_decay=0.0,   dropout=0.5805, maxlen=200, epochs=200),
    'health': dict(lr=0.000563, l2_decay=0.01,  dropout=0.3182, maxlen=20,  epochs=200),
    'ml-1m':  dict(lr=0.000952, l2_decay=0.0,   dropout=0.5805, maxlen=200, epochs=200),
    'beauty': dict(lr=0.000242, l2_decay=0.001, dropout=0.5873, maxlen=10,  epochs=200),
}
WINDOW_GRID = [7., 14., 30., 60., 90., 180., 365.]
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]
METRICS = ('hr@10', 'ndcg@10', 'hr@20', 'ndcg@20')


@torch.no_grad()
def score_matrix(model, di, maxlen, users, batch=128):
    """Raw full-catalogue scores [len(users), ni], rows in `users` order, col j-1 = item j."""
    user_train, user_ts, ni = di['user_train'], di['user_train_ts'], di['num_items']
    all_items = np.arange(1, ni + 1)
    out = np.zeros((len(users), ni), dtype=np.float32)
    for s in range(0, len(users), batch):
        bu = users[s:s + batch]
        seq = np.zeros((len(bu), maxlen), dtype=np.int64)
        tsq = np.zeros((len(bu), maxlen), dtype=np.int64)
        for r, u in enumerate(bu):
            it, ts = user_train[u], user_ts[u]
            n = min(len(it), maxlen)
            seq[r, -n:] = it[-n:]
            tsq[r, -n:] = ts[-n:]
        out[s:s + len(bu)] = model.predict(None, seq, tsq, all_items).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m', choices=list(CFG))
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--first_seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='runs/rote_cand')
    a = ap.parse_args()
    cfg = CFG[a.dataset]
    dev = get_device(a.device)
    folder = FOLDER[a.dataset]
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')

    # ---- lifecycle features from the gold file (identical to the published candidate side) ----
    U, I, Tt, Cc, Aa = load_gold(dpath)
    ni_all = int(I.max())
    span = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * span
    rr_cut = Tt.min() + 0.925 * span
    test_cut = Tt.min() + 0.95 * span
    dyn = TrueDynamics(I, Tt, Cc, ni_all, val_cut)
    it_times = {}
    order = np.argsort(Tt, kind='stable')
    for j, t in zip(I[order], Tt[order]):
        if 0 < j <= ni_all:
            it_times.setdefault(int(j), []).append(float(t))
    it_times = {j: np.asarray(v) for j, v in it_times.items()}
    feats = {w: (multiscale_features(it_times, dyn.alpha, ni_all, val_cut, scales=[w]),
                 multiscale_features(it_times, dyn.alpha, ni_all, test_cut, scales=[w]))
             for w in WINDOW_GRID}

    # ---- RoTE data via its own pipeline, then assert the splits agree ----
    ra = SimpleNamespace(dataset=folder, data_dir='data/gold', train_ratio=0.90, val_ratio=0.05,
                         variant='rote', hidden_units=64, num_blocks=2, num_heads=1,
                         dropout=cfg['dropout'], maxlen=cfg['maxlen'], lr=cfg['lr'],
                         l2_decay=cfg['l2_decay'], epochs=cfg['epochs'], eval_every=10,
                         batch_size=128, device=str(dev),
                         year_base=1e6, month_base=1e4, day_base=1e2,
                         year_weight=1.5, month_weight=1.0, day_weight=0.5)
    di = rote_get_data(ra)
    assert di['num_items'] == ni_all, f"item count mismatch {di['num_items']} vs {ni_all}"
    # reference split under the SAME rules as the protocol: users need a train prefix, and
    # cold items (absent from the train pool) are dropped from val and test targets
    train_users = set(U[Tt < val_cut].tolist())
    train_item_set = set(I[Tt < val_cut].tolist())
    gold_val, gold_test = {}, {}
    for u, i, t in zip(U, I, Tt):
        if int(u) not in train_users or int(i) not in train_item_set:
            continue
        if val_cut <= t < test_cut:
            gold_val.setdefault(int(u), []).append(int(i))
        elif t >= test_cut:
            gold_test.setdefault(int(u), []).append(int(i))
    for name, mine, theirs in (('val', gold_val, di['user_val']),
                               ('test', gold_test, di['user_test'])):
        mk = {u for u, v in mine.items() if v}
        tk = {u for u, v in theirs.items() if v}
        assert mk == tk, f"{name} user sets differ: {len(mk)} vs {len(tk)}"
        for u in list(mk)[:2000]:
            assert sorted(mine[u]) == sorted(theirs[u]), f"{name} targets differ for user {u}"
    print("split check PASSED: RoTE's split matches the gold split user-for-user", flush=True)

    uv, ut = di['user_val'], di['user_test']
    vu_v = _get_valid_users(di['user_train'], uv)
    vu_t = _get_valid_users(di['user_train'], ut)
    late = {}
    m_late = (Tt >= rr_cut) & (Tt < test_cut)
    for u_, i_ in zip(U[m_late], I[m_late]):
        if u_ in uv and i_ in uv[u_]:
            late.setdefault(int(u_), []).append(int(i_))
    uv_rr = late if late else uv
    sel_mask = np.array([u in uv_rr for u in vu_v])
    vu_sel = [u for u in vu_v if u in uv_rr]

    print(f"\n[{a.dataset}] RoTE + candidate side, {a.seeds} seeds, tuned config {cfg}", flush=True)
    acc = defaultdict(lambda: defaultdict(list))
    picked = []
    for s in range(a.first_seed, a.first_seed + a.seeds):
        rb.set_seed(s)
        rng = np.random.RandomState(s)
        margs = SimpleNamespace(device=dev, hidden_units=64, num_blocks=2, num_heads=1,
                                dropout_rate=cfg['dropout'], maxlen=cfg['maxlen'],
                                norm_first=False, year_base=1e6, month_base=1e4, day_base=1e2,
                                year_weight=1.5, month_weight=1.0, day_weight=0.5)
        model = RoTESASRec(0, di['num_items'], margs).to(dev)
        for p in model.parameters():
            if p.dim() > 1:
                torch.nn.init.xavier_normal_(p)
        opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], betas=(0.9, 0.98),
                               weight_decay=cfg['l2_decay'])
        bce = torch.nn.BCEWithLogitsLoss()
        best_val, best_state, best_ep = -1.0, None, 0
        for ep in range(1, cfg['epochs'] + 1):
            model.train()
            for seq, tsq, pos, neg in rb.build_batches(di['user_train'], di['user_train_ts'],
                                                       di['num_items'], cfg['maxlen'], 128, rng):
                pl, nl = model(None, seq, tsq, pos, neg)
                tgt = torch.as_tensor(pos, device=dev) != 0
                loss = bce(pl[tgt], torch.ones_like(pl[tgt])) + \
                    bce(nl[tgt], torch.zeros_like(nl[tgt]))
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 10 == 0 or ep == cfg['epochs']:
                model.eval()
                v = rb.evaluate(model, di, cfg['maxlen'], dev, True, uv)['ndcg@10']
                if v > best_val:
                    best_val, best_ep = v, ep
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()

        sc_v = score_matrix(model, di, cfg['maxlen'], vu_v)
        sc_t = score_matrix(model, di, cfg['maxlen'], vu_t)
        spt = np.expm1(feats[WINDOW_GRID[0]][1][0][:, 0])
        ni = di['num_items']
        di['_ue'] = ut
        r = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)
        for k in METRICS:
            acc['rote'][k].append(r[k])
        base = r['ndcg@10']

        best = (-1.0, None, None, None)
        for w in WINDOW_GRID:
            (Fv, _, Rv), (Ft, _, Rt) = feats[w]
            for tau in TAU_EB_GRID:
                gv = gate_matrix(Rv, tau, Fv.shape[1], 'recency', n_scales=1)
                clf = fit_prior(sc_v, vu_v, uv, Fv, gv, ni, s)
                di['_ue'] = uv_rr
                v = metrics_from_ranking(apply_prior(clf, sc_v, Fv, gv, ni)[sel_mask], vu_sel,
                                         di['user_train'], uv_rr, ni,
                                         np.expm1(Fv[:, 0]))['ndcg@10']
                if v > best[0]:
                    best = (v, clf, w, tau)
        _, clf, w_b, tau_b = best
        picked.append((w_b, tau_b))
        (_, _, _), (Ft, _, Rt) = feats[w_b]
        gt = gate_matrix(Rt, tau_b, Ft.shape[1], 'recency', n_scales=1)
        di['_ue'] = ut
        r = metrics_from_ranking(apply_prior(clf, sc_t, Ft, gt, ni), vu_t,
                                 di['user_train'], ut, ni, spt)
        for k in METRICS:
            acc['rote_cand'][k].append(r[k])
        print(f"  seed{s}: RoTE {base:.5f} (best_ep {best_ep}) -> +cand {r['ndcg@10']:.5f} "
              f"(w={int(w_b)}d, tau={tau_b:g})", flush=True)

        # ---------------- validation battery ----------------
        os.makedirs(a.out, exist_ok=True)
        if ni <= 10000:   # score dumps only for small catalogues; 139k/182k-item
                          # matrices are ~2 GB per seed and can fill the disk
            np.savez_compressed(os.path.join(a.out, f'scores_{a.dataset}_s{s}.npz'),
                                sc_v=sc_v.astype(np.float16), sc_t=sc_t.astype(np.float16),
                                vu_v=np.array(vu_v), vu_t=np.array(vu_t))
        # 1. coefficient audit: unscaled weights, backbone-score coefficient first
        lr_ = clf.named_steps['logisticregression']
        sca_ = clf.named_steps['standardscaler']
        wts = lr_.coef_[0] / sca_.scale_
        names = ['score', 'log_n', 'g_logc', 'stale', 'age']
        print("      coefs: " + "  ".join(f"{n}={v:+.4f}" for n, v in zip(names, wts)), flush=True)
        # 2. clock-only ranking: same fitted combiner, backbone weight forced to zero
        (_, _, _), (Ft_b2, _, Rt_b2) = feats[w_b]
        gt_b2 = gate_matrix(Rt_b2, tau_b, Ft_b2.shape[1], 'recency', n_scales=1)
        prior = ((Ft_b2 * gt_b2)[1:ni + 1] @ wts[1:])[None, :]
        di['_ue'] = ut
        r_co = metrics_from_ranking(np.repeat(prior, len(vu_t), axis=0), vu_t,
                                    di['user_train'], ut, ni, spt)
        acc['clock_only'][ 'ndcg@10'].append(r_co['ndcg@10'])
        # 3. locked hyperparameters (w=7d, tau=20): no selection at all
        (Fv_l, _, Rv_l), (Ft_l, _, Rt_l) = feats[7.]
        gv_l = gate_matrix(Rv_l, 20.0, Fv_l.shape[1], 'recency', n_scales=1)
        gt_l = gate_matrix(Rt_l, 20.0, Ft_l.shape[1], 'recency', n_scales=1)
        clf_l = fit_prior(sc_v, vu_v, uv, Fv_l, gv_l, ni, s)
        di['_ue'] = ut
        r_l = metrics_from_ranking(apply_prior(clf_l, sc_t, Ft_l, gt_l, ni), vu_t,
                                   di['user_train'], ut, ni, spt)
        acc['locked'][ 'ndcg@10'].append(r_l['ndcg@10'])
        # 4. timestamp shuffle within the pre-test pool, refit at the selected (w, tau)
        rng_sh = np.random.default_rng(s)
        Tt_sh = Tt.copy()
        m_pre = Tt < test_cut
        pool = Tt_sh[m_pre]
        Tt_sh[m_pre] = pool[rng_sh.permutation(len(pool))]
        it_sh = {}
        order_sh = np.argsort(Tt_sh, kind='stable')
        for j_, t_ in zip(I[order_sh], Tt_sh[order_sh]):
            if 0 < j_ <= ni_all:
                it_sh.setdefault(int(j_), []).append(float(t_))
        it_sh = {k_: np.asarray(v_) for k_, v_ in it_sh.items()}
        Fv_s, _, Rv_s = multiscale_features(it_sh, dyn.alpha, ni_all, val_cut, scales=[w_b])
        Ft_s, _, Rt_s = multiscale_features(it_sh, dyn.alpha, ni_all, test_cut, scales=[w_b])
        gv_s = gate_matrix(Rv_s, tau_b, Fv_s.shape[1], 'recency', n_scales=1)
        gt_s = gate_matrix(Rt_s, tau_b, Ft_s.shape[1], 'recency', n_scales=1)
        clf_s = fit_prior(sc_v, vu_v, uv, Fv_s, gv_s, ni, s)
        di['_ue'] = ut
        r_s = metrics_from_ranking(apply_prior(clf_s, sc_t, Ft_s, gt_s, ni), vu_t,
                                   di['user_train'], ut, ni, spt)
        acc['shuffled'][ 'ndcg@10'].append(r_s['ndcg@10'])
        print(f"      battery: clock_only {r_co['ndcg@10']:.5f}  locked(7d,20) {r_l['ndcg@10']:.5f}  "
              f"shuffled {r_s['ndcg@10']:.5f}", flush=True)
        del model, best_state
        torch.cuda.empty_cache()

    print("\n" + "=" * 90)
    for arm in ('clock_only', 'locked', 'shuffled'):
        if acc[arm]['ndcg@10']:
            v = np.array(acc[arm]['ndcg@10'])
            print(f"  BATTERY {arm:<11} NDCG@10 {v.mean():.5f}+-{v.std(ddof=1):.5f}")
    A = np.array(acc['rote']['ndcg@10']); B = np.array(acc['rote_cand']['ndcg@10'])
    d = B - A
    hw = 1.96 * d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else 0.0
    print(f"[{a.dataset}] RoTE {A.mean():.5f}+-{A.std(ddof=1):.5f}  "
          f"+cand {B.mean():.5f}+-{B.std(ddof=1):.5f}")
    print(f"  paired Delta NDCG@10: {d.mean():+.5f}  95% CI [{d.mean()-hw:+.5f}, {d.mean()+hw:+.5f}]"
          f"  gain {100*d.mean()/max(A.mean(),1e-12):+.1f}%")
    print(f"  (w, tau) per seed: {[(int(w), t) for w, t in picked]}")
    print("=" * 90)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f'{a.dataset}.json'), 'w') as f:
        json.dump({t: {k: list(map(float, v)) for k, v in acc[t].items()} for t in acc} |
                  {'picked': [[float(w), float(t)] for w, t in picked], 'config': cfg}, f, indent=1)
    print(f"wrote {a.out}/{a.dataset}.json")


if __name__ == '__main__':
    main()
