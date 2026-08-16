"""RoTE-SASRec (SIGIR'26) under THIS paper's protocol, not the one its own repo ships with.

WHY AN ADAPTER RATHER THAN THE UPSTREAM RUNNER
RoTE's repository splits leave-one-out (`partition_by_leave_one_out`), which is exactly the protocol
this paper argues against: it lets a model train on interactions that occur after the ones it is tested
on. Running the upstream script would produce a number that cannot sit in the same table. So the model
is imported unmodified and driven here with the repo-standard pieces instead:

  * the same chronological 90/5/5 split every other baseline uses (data.py, copied from TALE's, which
    is model-agnostic),
  * full ranking over the whole catalogue with the user's train items masked,
  * best-validation checkpoint on NDCG@10, test evaluated once.

WHY IT IS THE RIGHT BASELINE HERE
RoTE decomposes each timestamp into coarse-to-fine calendar levels (year / month / day) and injects them
into self-attention through rotary transformations. That is the published 2026 counterpart of STEER's
cyclic block, so the comparison isolates HOW calendar structure is injected -- rotary phase on the
attention scores versus additive routed embeddings -- rather than whether temporal information helps at
all. The repo also ships a plain SASRec, so the model's own reported gain can be reproduced under our
split as a sanity check.

Timestamps are raw Unix seconds: modules/temporal_decomposition.py divides by 86400 internally, so gold
column 3 is fed through unchanged.

Usage:
    python baselines/rote/benchmark.py --dataset aws-health --runs 10 --variant rote
    python baselines/rote/benchmark.py --dataset aws-health --runs 10 --variant sasrec
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'code'))
sys.path.insert(0, HERE)

from data import get_data                                    # noqa: E402  (chronological split)
from models.sasrec.rote import RoTESASRec                     # noqa: E402
from models.sasrec.baseline import SASRec as PlainSASRec      # noqa: E402

KS = (5, 10, 20)
MAXK = max(KS)


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_batches(user_train, user_ts, num_items, maxlen, batch_size, rng):
    """One epoch of (seq, time_seq, pos, neg), padded left, exactly as SASRec-style training expects."""
    users = [u for u, s in user_train.items() if len(s) > 1]
    rng.shuffle(users)
    for start in range(0, len(users), batch_size):
        chunk = users[start:start + batch_size]
        seq = np.zeros((len(chunk), maxlen), dtype=np.int64)
        tsq = np.zeros((len(chunk), maxlen), dtype=np.int64)
        pos = np.zeros((len(chunk), maxlen), dtype=np.int64)
        neg = np.zeros((len(chunk), maxlen), dtype=np.int64)
        for r, u in enumerate(chunk):
            items, ts = user_train[u], user_ts[u]
            nxt = items[-1]
            idx = maxlen - 1
            seen = set(items)
            for i, t in zip(reversed(items[:-1]), reversed(ts[:-1])):
                seq[r, idx] = i
                tsq[r, idx] = t
                pos[r, idx] = nxt
                if nxt != 0:
                    j = rng.randint(1, num_items + 1)
                    while j in seen:
                        j = rng.randint(1, num_items + 1)
                    neg[r, idx] = j
                nxt = i
                idx -= 1
                if idx == -1:
                    break
        yield seq, tsq, pos, neg


@torch.no_grad()
def evaluate(model, di, maxlen, dev, use_time, user_eval, batch=128):
    """Full ranking over the catalogue with train items masked -- identical to the other baselines."""
    user_train, num_items = di['user_train'], di['num_items']
    user_ts = di['user_train_ts']
    users = [u for u in user_eval if user_eval[u] and u in user_train and user_train[u]]
    if not users:
        return {f'{m}@{k}': 0.0 for m in ('hr', 'ndcg') for k in KS}
    if len(users) > 10000:                       # same cap and seed as evaluator.py elsewhere
        np.random.seed(42)
        users = list(np.random.choice(users, 10000, replace=False))
    all_items = np.arange(1, num_items + 1)
    disc = 1.0 / np.log2(np.arange(2, MAXK + 2))
    acc = {f'{m}@{k}': [] for m in ('hr', 'ndcg') for k in KS}
    for s in range(0, len(users), batch):
        bu = users[s:s + batch]
        seq = np.zeros((len(bu), maxlen), dtype=np.int64)
        tsq = np.zeros((len(bu), maxlen), dtype=np.int64)
        for r, u in enumerate(bu):
            it, ts = user_train[u], user_ts[u]
            n = min(len(it), maxlen)
            seq[r, -n:] = it[-n:]
            tsq[r, -n:] = ts[-n:]
        scores = (model.predict(None, seq, tsq, all_items) if use_time
                  else model.predict(None, seq, all_items)).cpu().numpy()
        for r, u in enumerate(bu):
            row = scores[r].copy()
            for it in user_train[u]:
                if 0 < it <= num_items:
                    row[it - 1] = -np.inf
            top = np.argpartition(-row, MAXK)[:MAXK]
            top = top[np.argsort(-row[top])] + 1
            tgt = set(user_eval[u])
            for k in KS:
                hit = [1.0 if i in tgt else 0.0 for i in top[:k]]
                idcg = disc[:min(len(tgt), k)].sum()
                acc[f'hr@{k}'].append(1.0 if sum(hit) > 0 else 0.0)
                acc[f'ndcg@{k}'].append(float(np.dot(hit, disc[:k]) / (idcg + 1e-9)))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def run_once(a, di, seed, dev):
    set_seed(seed)
    rng = np.random.RandomState(seed)
    use_time = a.variant == 'rote'
    margs = SimpleNamespace(device=dev, hidden_units=a.hidden_units, num_blocks=a.num_blocks,
                            num_heads=a.num_heads, dropout_rate=a.dropout, maxlen=a.maxlen,
                            norm_first=False, year_base=a.year_base, month_base=a.month_base,
                            day_base=a.day_base, year_weight=a.year_weight,
                            month_weight=a.month_weight, day_weight=a.day_weight)
    Model = RoTESASRec if use_time else PlainSASRec
    model = Model(0, di['num_items'], margs).to(dev)
    for p in model.parameters():
        if p.dim() > 1:
            torch.nn.init.xavier_normal_(p)
    # weight_decay is L2 in Adam's parameterisation. Without it the search's l2_decay dimension
    # would be sampled and then silently ignored, making a quarter of the shared space inert.
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98),
                           weight_decay=getattr(a, 'l2_decay', 0.0))
    bce = torch.nn.BCEWithLogitsLoss()

    best_val, best_state, best_ep = -1.0, None, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        for seq, tsq, pos, neg in build_batches(di['user_train'], di['user_train_ts'],
                                                di['num_items'], a.maxlen, a.batch_size, rng):
            pl, nl = (model(None, seq, tsq, pos, neg) if use_time
                      else model(None, seq, pos, neg))
            tgt = torch.as_tensor(pos, device=dev) != 0
            loss = bce(pl[tgt], torch.ones_like(pl[tgt])) + bce(nl[tgt], torch.zeros_like(nl[tgt]))
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            model.eval()
            v = evaluate(model, di, a.maxlen, dev, use_time, di['user_val'])['ndcg@10']
            if v > best_val:
                best_val, best_ep = v, ep
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(f"    ep{ep}: loss={loss.item():.4f} val NDCG@10={v:.4f}"
                  + (" *" if ep == best_ep else ""), flush=True)
    model.load_state_dict(best_state)
    model.eval()
    r = evaluate(model, di, a.maxlen, dev, use_time, di['user_test'])
    print(f"  seed{seed}: best_ep={best_ep} " +
          " ".join(f"{m}@{k}={r[f'{m}@{k}']:.4f}" for k in (10, 20) for m in ('hr', 'ndcg')), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--variant', default='rote', choices=['rote', 'sasrec'])
    ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--eval_every', type=int, default=10)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--maxlen', type=int, default=50)
    ap.add_argument('--hidden_units', type=int, default=64)
    ap.add_argument('--num_blocks', type=int, default=2)
    ap.add_argument('--num_heads', type=int, default=1)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--l2_decay', type=float, default=0.0)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--device', default='cuda')
    # RoTE's own defaults from configs/rote_sasrec.yaml
    ap.add_argument('--year_base', type=float, default=1e6)
    ap.add_argument('--month_base', type=float, default=1e4)
    ap.add_argument('--day_base', type=float, default=1e2)
    ap.add_argument('--year_weight', type=float, default=1.5)
    ap.add_argument('--month_weight', type=float, default=1.0)
    ap.add_argument('--day_weight', type=float, default=0.5)
    ap.add_argument('--data_dir', default=os.path.join('data', 'gold'))
    ap.add_argument('--train_ratio', type=float, default=0.90)
    ap.add_argument('--val_ratio', type=float, default=0.05)
    a = ap.parse_args()

    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    di = get_data(a)
    name = 'RoTE-SASRec' if a.variant == 'rote' else 'SASRec (RoTE repo)'
    print(f"\n{name} | {a.dataset} | chronological 90/5/5, full ranking, best-val checkpoint")
    print("=" * 72)
    res = []
    for i in range(a.runs):
        print(f"\nRun {i+1}/{a.runs} (seed={a.seed+i})")
        res.append(run_once(a, di, a.seed + i, dev))

    print("\n" + "=" * 72)
    print(f"BENCHMARK RESULTS ({a.runs} runs): {name} | {a.dataset}")
    print("=" * 72)
    for k in ('hr@10', 'ndcg@10', 'hr@20', 'ndcg@20'):
        v = [r[k] for r in res]
        print(f"{k:<16}{np.mean(v):>9.4f}{np.std(v):>9.4f}   [{', '.join(f'{x:.4f}' for x in v)}]")


if __name__ == '__main__':
    main()
