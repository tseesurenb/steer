"""Diagnostic: can a candidate-side item bias improve a tuned SASRec?

Train a tuned SASRec, then at scoring time add a CANDIDATE-side item bias:
    score(u,i) = sasrec(u,i) + beta * z(bias_i(t_cutoff))
Bias variants (all causal, computed only from interactions before the cutoff):
    - static  : lifetime popularity  (SASRec already learns this -> expect ~0 gain)
    - recentW : popularity in the last W days before cutoff (DYNAMIC -> the real test)
    - recency : -log staleness (how recently the item was interacted with)
beta (and window) selected on VALIDATION NDCG@10, applied ONCE to TEST.
Reports seed-level ΔNDCG@10 vs plain SASRec (beta=0) + paired significance.

If recentW beats static AND beats plain SASRec -> item-global DYNAMIC signal is real
-> SASRec can be beaten, and building the full temporal model is worth it.

Usage: python candidate/scripts/rerank_diagnostic.py --dataset 30m --device mps --seeds 3
"""
import os, sys, argparse, copy
import numpy as np, torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, _SRC)
from data import get_data_loaders
from evaluator import evaluate, _get_valid_users, _compute_batch_metrics, _mask_positive_items, _aggregate_metrics, KS, MAX_K
from trainer import Trainer
from significance import paired_bootstrap, format_verdict
from utils import set_seed, get_device, get_model, setup_model

CFG = dict(lr=0.0005, l2_decay=0.001, dropout=0.5, maxlen=50, blocks=2, heads=1)
DAY = 86400.0


def load_interactions(path):
    U, I, Tt = [], [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                U.append(int(p[0])); I.append(int(p[1])); Tt.append(int(p[2]))
    return np.array(U), np.array(I), np.array(Tt)


def item_bias_vectors(items, ts, num_items, cutoff, windows):
    """Causal per-item bias vectors at `cutoff` (index 1..num_items -> row 1..)."""
    pre = ts < cutoff
    it, tt = items[pre], ts[pre]
    static = np.zeros(num_items + 1)
    recent = {w: np.zeros(num_items + 1) for w in windows}
    last_t = np.full(num_items + 1, -1.0)
    for i, t in zip(it, tt):
        if 0 < i <= num_items:
            static[i] += 1
            last_t[i] = max(last_t[i], t)
            for w in windows:
                if t >= cutoff - w * DAY:
                    recent[w][i] += 1
    recency = np.where(last_t > 0, -np.log1p((cutoff - last_t) / DAY), 0.0)
    return static, recent, recency


def z(v):
    lv = np.log1p(np.maximum(v, 0)) if v.min() >= 0 else v
    m, s = lv.mean(), lv.std() + 1e-9
    return (lv - m) / s


def eval_biased(model, di, maxlen, device, bias_vec, beta, user_eval, per_user=False, bs=256):
    """Full-ranking eval with score += beta * bias_vec[candidate]. Mirrors evaluator.evaluate."""
    model.eval()
    utr = di['user_train']; ute = user_eval; ni = di['num_items']
    vu = _get_valid_users(utr, ute)
    allit = torch.arange(1, ni + 1, device=device)
    with torch.no_grad(): iemb = model.get_item_embeddings()[allit]
    bias = torch.tensor(bias_vec[1:ni + 1], dtype=torch.float32, device=device) * beta
    utc = di.get('user_train_count'); uta = di.get('user_train_age')
    hc = {k: [] for k in KS}; dc = {k: [] for k in KS}; ic = {k: [] for k in KS}; tl = []; order = []
    with torch.no_grad():
        for b0 in range(0, len(vu), bs):
            bu = vu[b0:b0 + bs]; bl = len(bu)
            seqs = np.zeros((bl, maxlen), np.int64)
            sc = np.zeros((bl, maxlen), np.float32) if utc else None
            sa = np.zeros((bl, maxlen), np.float32) if uta else None
            for i, u in enumerate(bu):
                its = utr[u]; L = min(len(its), maxlen); seqs[i, -L:] = its[-L:]
                if utc: sc[i, -L:] = utc[u][-L:]
                if uta: sa[i, -L:] = uta[u][-L:]
            st = torch.from_numpy(seqs).to(device)
            emb = model.forward(st, seq_count=torch.from_numpy(sc).to(device) if utc else None,
                                seq_age=torch.from_numpy(sa).to(device) if uta else None)[:, -1, :]
            scores = torch.matmul(emb, iemb.t()) + bias.unsqueeze(0)
            _mask_positive_items(scores, bu, utr, ni, device)
            _, tk = torch.topk(scores, MAX_K, dim=1); tk = tk.cpu().numpy() + 1
            h, dd, ii, ln = _compute_batch_metrics(tk, bu, ute)
            for k in KS: hc[k] += h[k]; dc[k] += dd[k]; ic[k] += ii[k]
            tl += ln; order += bu
    ndcg, hr, rec = _aggregate_metrics(hc, dc, ic, tl)
    if per_user:
        tl = np.array(tl); valid = tl > 0
        pu = {'users': list(np.array(order)[valid])}
        for k in KS:
            pu[f'ndcg@{k}'] = np.array(dc[k])[valid] / np.maximum(np.array(ic[k])[valid], 1e-8)
            pu[f'hr@{k}'] = (np.array(hc[k])[valid] > 0).astype(float)
        return ndcg, hr, pu
    return ndcg, hr


def train_sasrec(dataset, seed, device, data_path, epochs=120):
    set_seed(seed)
    a = argparse.Namespace(model='sasrec', dataset=dataset, dataset_folder=dataset if dataset != 'beauty' else 'aws-beauty',
        dim=64, batch_size=512, t_mode='', t_tau=DAY, no_pos=False, i_idx=False, u_tsabs=False,
        u_tsrel='none', i_tsabs=False, i_tsrel=False, seed=seed, eval=5, warmup=20,
        split=[90, 5, 5], train_ratio=.9, val_ratio=.05, test_ratio=.05, epochs=epochs, **CFG)
    tl, di = get_data_loaders(data_path, a); a.num_users = di['num_users']
    m = get_model('sasrec', di['num_items'], a).to(device); setup_model(m, a, di, device)
    tr = Trainer(m, tl, a, device); uv = di['user_val']
    best = -1; bstate = None; noimp = 0
    for ep in range(1, epochs + 1):
        tr.train_epoch()
        if ep % 5 == 0:
            nd, _, _ = evaluate(m, di, a.maxlen, device, user_eval=uv)
            if ep >= 20 and nd[10] > best: best = nd[10]; bstate = copy.deepcopy(m.state_dict()); noimp = 0
            elif ep >= 20: noimp += 1
            if noimp >= 8: break
    if bstate: m.load_state_dict(bstate)
    return m, di, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='30m'); ap.add_argument('--device', default='mps')
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    dev = get_device(args.device)
    folder = {'30m': '30m', 'beauty': 'aws-beauty', 'health': 'aws-health'}.get(args.dataset, args.dataset)
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, Tt = load_interactions(dpath)
    tmin, tmax = Tt.min(), Tt.max(); rng = tmax - tmin
    val_cut = tmin + 0.90 * rng; test_cut = tmin + 0.95 * rng
    WINDOWS = [7, 30, 90]
    print(f"[{args.dataset}] interactions={len(U)} span={rng/DAY/365:.2f}y  val_cut/test_cut set", flush=True)

    rows = {'plain': [], 'static': [], 'recent': [], 'recency': []}
    pu_plain, pu_best = [], []
    for s in range(42, 42 + args.seeds):
        m, di, a = train_sasrec(args.dataset, s, dev, dpath)
        ni = di['num_items']
        st_v, rc_v, ry_v = item_bias_vectors(I, Tt, ni, val_cut, WINDOWS)
        st_t, rc_t, ry_t = item_bias_vectors(I, Tt, ni, test_cut, WINDOWS)
        uv, ut = di['user_val'], di['user_test']

        def sweep(biasfn_v, biasfn_t):
            bestb, bestv = 0.0, -1
            for beta in [0, .05, .1, .2, .4, .8, 1.5, 3.0]:
                nd, _ = eval_biased(m, di, a.maxlen, dev, biasfn_v, beta, uv)
                if nd[10] > bestv: bestv, bestb = nd[10], beta
            ndt, _ = eval_biased(m, di, a.maxlen, dev, biasfn_t, bestb, ut)
            return ndt[10], bestb

        nd_plain, _, pup = eval_biased(m, di, a.maxlen, dev, st_t, 0.0, ut, per_user=True)
        rows['plain'].append(nd_plain[10]); pu_plain.append(pup)
        ndS, bS = sweep(z(st_v), z(st_t)); rows['static'].append(ndS)
        # pick best window on val for recent
        bestw, bestwv = WINDOWS[0], -1
        for w in WINDOWS:
            nd, _ = eval_biased(m, di, a.maxlen, dev, z(rc_v[w]), 0.4, uv)
            if nd[10] > bestwv: bestwv, bestw = nd[10], w
        ndR, bR = sweep(z(rc_v[bestw]), z(rc_t[bestw])); rows['recent'].append(ndR)
        _, _, pur = eval_biased(m, di, a.maxlen, dev, z(rc_t[bestw]), bR, ut, per_user=True)
        pu_best.append(pur)
        ndY, bY = sweep(ry_v, ry_t); rows['recency'].append(ndY)
        print(f"  seed{s}: plain={nd_plain[10]:.4f} static={ndS:.4f}(b{bS}) "
              f"recent{bestw}d={ndR:.4f}(b{bR}) recency={ndY:.4f}(b{bY})", flush=True)

    print("\n" + "=" * 60 + f"\n[{args.dataset}] SEED-LEVEL TEST NDCG@10 (mean±std, {args.seeds} seeds):")
    for k in ['plain', 'static', 'recent', 'recency']:
        v = np.array(rows[k]); print(f"  {k:<9} {v.mean():.4f} ± {v.std():.4f}")
    # pooled paired bootstrap: recent vs plain
    def pool(pus):
        o = {'users': []}; keys = [x for x in pus[0] if x != 'users']
        for kk in keys: o[kk] = []
        for si, p in enumerate(pus):
            o['users'] += [f"{si}_{u}" for u in p['users']]
            for kk in keys: o[kk].append(np.asarray(p[kk]))
        for kk in keys: o[kk] = np.concatenate(o[kk])
        return o
    res = paired_bootstrap(pool(pu_best), pool(pu_plain), 'ndcg@10')
    print("\n" + format_verdict(res, 'SASRec+recentPop', 'SASRec'))
    print("=" * 60)


if __name__ == '__main__':
    main()
