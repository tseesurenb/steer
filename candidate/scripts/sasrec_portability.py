"""SASRec + candidate clock for the portability table, 10 seeds, SAME harness and SAME
validation-selected configurations as Table 2's SASRec rows.

Replaces the earlier main_table.py-path SASRec rows, whose base numbers came from a
different tuned configuration and evaluation path and therefore disagreed with Table 2
Base rows here must reproduce Table 2's
SASRec values by construction, exactly as the RoTE rows already do via their own adapter.

Usage: python candidate/scripts/sasrec_portability.py --dataset 30m --seeds 10 --device cuda
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

_DT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_DT, 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import _get_valid_users                                       # noqa: E402
from candidate_gauntlet import metrics_from_ranking                          # noqa: E402
from true_dynamics import load_gold, TrueDynamics                            # noqa: E402
from ramsh import multiscale_features, gate_matrix, fit_prior, apply_prior   # noqa: E402

_SA = os.path.join(os.path.dirname(_DT), 'baselines', 'sasrec')
_CLASH = ('data', 'model', 'models', 'trainer', 'evaluator', 'config', 'utils')
_saved = {n: sys.modules.pop(n) for n in list(sys.modules)
          if n in _CLASH or any(n.startswith(c + '.') for c in _CLASH)}
sys.path.insert(0, _SA)
import benchmark as sb                                                       # noqa: E402
from config import get_config as sa_config                                   # noqa: E402
from data import get_data_loaders as sa_loaders                              # noqa: E402
from model import SASRec as HostModel                                        # noqa: E402
from trainer import Trainer as SaTrainer                                     # noqa: E402
from evaluator import evaluate as sa_evaluate                                # noqa: E402
for _n in [n for n in list(sys.modules)
           if n in _CLASH or any(n.startswith(c + '.') for c in _CLASH)]:
    sys.modules.pop(_n)
sys.modules.update(_saved)
sys.path.remove(_SA)

FOLDER = {'ml-1m': 'ml-1m', '30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health'}
FLAGS = {  # the exact validation-selected commands behind Table 2's SASRec rows
    'ml-1m':  '--lr 0.000861 --l2_decay 0.0001 --dropout 0.1016 --maxlen 100 --blocks 2 --heads 1 --epochs 100',
    '30m':    '--lr 0.000957 --l2_decay 0.0001 --dropout 0.4903 --maxlen 100 --blocks 2 --heads 1 --epochs 300 --batch_size 512',
    'beauty': '--lr 0.000488 --l2_decay 0.001 --dropout 0.1811 --maxlen 35 --blocks 2 --heads 1 --epochs 50',
    'health': '--lr 0.00043 --l2_decay 0.001 --dropout 0.125 --maxlen 20 --blocks 2 --heads 1 --epochs 50',
}
WINDOW_GRID = [7., 14., 30., 60., 90., 180., 365.]
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]


@torch.no_grad()
def score_matrix(model, di, args, dev, users, batch=256):
    user_train, ni = di['user_train'], di['num_items']
    all_items = torch.arange(1, ni + 1, device=dev)
    out = np.zeros((len(users), ni), dtype=np.float32)
    for s0 in range(0, len(users), batch):
        bu = users[s0:s0 + batch]
        seqs = np.zeros((len(bu), args.maxlen), dtype=np.int64)
        for r, u in enumerate(bu):
            items = user_train[u]
            n = min(len(items), args.maxlen)
            seqs[r, -n:] = items[-n:]
        out[s0:s0 + len(bu)] = model.predict(
            torch.from_numpy(seqs).to(dev), all_items).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m', choices=list(FOLDER))
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='runs/sasrec_portability')
    a = ap.parse_args()
    folder = FOLDER[a.dataset]
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

    sys.argv = ['sasrec_portability', '--dataset', folder] + FLAGS[a.dataset].split() + ['--runs', '1']
    sa = sa_config()

    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, Tt, Cc, Aa = load_gold(dpath)
    ni_all = int(I.max())
    span = Tt.max() - Tt.min()
    val_cut = Tt.min() + 0.90 * span
    rr_cut = Tt.min() + 0.925 * span
    test_cut = Tt.min() + 0.95 * span
    dyn = TrueDynamics(I, Tt, Cc, ni_all, val_cut)
    it = {}
    for j, t in zip(I[np.argsort(Tt, kind='stable')], np.sort(Tt)):
        if 0 < j <= ni_all:
            it.setdefault(int(j), []).append(float(t))
    it = {j: np.asarray(v) for j, v in it.items()}
    feats = {w: (multiscale_features(it, dyn.alpha, ni_all, val_cut, scales=[w]),
                 multiscale_features(it, dyn.alpha, ni_all, test_cut, scales=[w]))
             for w in WINDOW_GRID}

    tr_u = set(U[Tt < val_cut].tolist())
    tr_i = set(I[Tt < val_cut].tolist())
    gold_val, gold_test = {}, {}
    for u, i, t in zip(U, I, Tt):
        if int(u) not in tr_u or int(i) not in tr_i:
            continue
        if val_cut <= t < test_cut:
            gold_val.setdefault(int(u), []).append(int(i))
        elif t >= test_cut:
            gold_test.setdefault(int(u), []).append(int(i))

    print(f"\n[{a.dataset}] SASRec (Table 2 valsel config) + candidate clock, {a.seeds} seeds")
    print(f"  config: {FLAGS[a.dataset]}")
    print("=" * 96, flush=True)

    acc = {'base': {'ndcg@10': [], 'hr@10': []}, 'cand': {'ndcg@10': [], 'hr@10': []}}
    picked = []
    checked = False
    for seed in range(42, 42 + a.seeds):
        sb.set_seed(seed)
        train_loader, di = sa_loaders(sa)
        if not checked:
            assert di['num_items'] == ni_all
            for name, mine, theirs in (('val', gold_val, di['user_val']),
                                       ('test', gold_test, di['user_test'])):
                mk = {u for u, v in mine.items() if v}
                tk = {u for u, v in theirs.items() if v and u in di['user_train']}
                assert mk == tk, f"{name} user sets differ: {len(mk)} vs {len(tk)}"
            print("split check PASSED", flush=True)
            checked = True
        model = HostModel(di['num_items'], sa).to(dev)
        trainer = SaTrainer(model, train_loader, sa, dev)
        best_ndcg, best_state, best_ep = 0.0, None, 0
        for ep in range(1, sa.epochs + 1):
            trainer.train_epoch()
            if ep % sa.eval_every == 0:
                r = sa_evaluate(model, di, sa, dev)
                if r['ndcg@10'] > best_ndcg:
                    best_ndcg, best_ep = r['ndcg@10'], ep
                    best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        os.makedirs(a.out, exist_ok=True)
        torch.save(best_state, os.path.join(a.out, f'ckpt_{a.dataset}_s{seed}.pt'))

        uv, ut = di['user_val'], di['user_test']
        vu_v = _get_valid_users(di['user_train'], uv)
        vu_t = _get_valid_users(di['user_train'], ut)
        late = {}
        m_late = (Tt >= rr_cut) & (Tt < test_cut)
        for u_, i_ in zip(U[m_late], I[m_late]):
            if u_ in uv and int(i_) in uv[u_]:
                late.setdefault(int(u_), []).append(int(i_))
        uv_rr = late if late else uv
        sel = np.array([u in uv_rr for u in vu_v])
        vu_sel = [u for u in vu_v if u in uv_rr]
        sc_v = score_matrix(model, di, sa, dev, vu_v)
        sc_t = score_matrix(model, di, sa, dev, vu_t)
        spt = np.expm1(feats[7.][1][0][:, 0])
        ni = di['num_items']
        di['_ue'] = ut
        r0 = metrics_from_ranking(sc_t, vu_t, di['user_train'], ut, ni, spt)
        acc['base']['ndcg@10'].append(r0['ndcg@10'])
        acc['base']['hr@10'].append(r0['hr@10'])

        best = (-1., None, None, None)
        for w in WINDOW_GRID:
            (Fv, _, Rv), (Ft, _, Rt) = feats[w]
            for tau in TAU_EB_GRID:
                gv = gate_matrix(Rv, tau, Fv.shape[1], 'recency', n_scales=1)
                clf = fit_prior(sc_v, vu_v, uv, Fv, gv, ni, seed)
                di['_ue'] = uv_rr
                v = metrics_from_ranking(apply_prior(clf, sc_v, Fv, gv, ni)[sel], vu_sel,
                                         di['user_train'], uv_rr, ni,
                                         np.expm1(Fv[:, 0]))['ndcg@10']
                if v > best[0]:
                    best = (v, clf, w, tau)
        _, clf, w_b, t_b = best
        picked.append((w_b, t_b))
        (Fv, _, Rv), (Ft, _, Rt) = feats[w_b]
        gt = gate_matrix(Rt, t_b, Ft.shape[1], 'recency', n_scales=1)
        di['_ue'] = ut
        r1 = metrics_from_ranking(apply_prior(clf, sc_t, Ft, gt, ni), vu_t,
                                  di['user_train'], ut, ni, spt)
        acc['cand']['ndcg@10'].append(r1['ndcg@10'])
        acc['cand']['hr@10'].append(r1['hr@10'])
        print(f"  seed{seed}: base {r0['ndcg@10']:.5f} -> +cand {r1['ndcg@10']:.5f} "
              f"(w={int(w_b)}d, tau={t_b:g}, best_ep {best_ep})", flush=True)
        del model, trainer, best_state
        torch.cuda.empty_cache()

    b = np.array(acc['base']['ndcg@10']); c = np.array(acc['cand']['ndcg@10'])
    d = c - b
    hw = 1.96 * d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else 0.0
    print("\n" + "=" * 96)
    print(f"[{a.dataset}] SASRec {b.mean():.5f}+-{b.std(ddof=1):.5f}  "
          f"+cand {c.mean():.5f}+-{c.std(ddof=1):.5f}")
    print(f"  paired Delta NDCG@10 {d.mean():+.5f}  CI [{d.mean()-hw:+.5f}, {d.mean()+hw:+.5f}]")
    print(f"  (w, tau) per seed: {[(int(w), t) for w, t in picked]}")
    json.dump({k: {m: list(map(float, v)) for m, v in acc[k].items()} for k in acc} |
              {'picked': [[float(w), float(t)] for w, t in picked], 'flags': FLAGS[a.dataset]},
              open(os.path.join(a.out, f'{a.dataset}.json'), 'w'), indent=1)
    print(f"wrote {a.out}/{a.dataset}.json")


if __name__ == '__main__':
    main()
