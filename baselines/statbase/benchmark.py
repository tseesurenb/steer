"""Benchmark the statistics-only rankers under the paper's protocol.

These follow K1-POI (KDD'26), which reports that counting baselines built from the training split reach
"performance comparable to many carefully designed methods". They are deterministic -- no seeds, no
training -- so a single run is the complete result, exactly as for TALE.

RecentPop's window is selected on VALIDATION from the same grid the candidate side uses, and the
selected window is then evaluated once on test. No statistic is ever computed from val or test data;
only the choice of window uses validation.

Usage:
    python baselines/statbase/benchmark.py --dataset aws-health --model recentpop
    python baselines/statbase/benchmark.py --dataset aws-health --model all
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import get_data
from evaluator import evaluate
from model import MODELS

WINDOWS = [7.0, 14.0, 30.0, 60.0, 90.0, 180.0, 365.0]
KS = [5, 10, 20]


def build(name, di, args, window=None):
    kw = dict(num_items=di['num_items'], user_train=di['user_train'],
              user_train_ts=di['user_train_ts'])
    if name == 'recentpop':
        kw['window'] = window
    return MODELS[name](**kw)


def run(name, di, args):
    if name == 'recentpop':
        # window chosen on validation only
        best, best_val = None, -1.0
        for w in WINDOWS:
            m = build(name, di, args, window=w)
            v = evaluate(m, di, args)['ndcg@10']
            print(f"    window={w:>5.0f}d  val NDCG@10={v:.4f}")
            if v > best_val:
                best, best_val = w, v
        print(f"    -> selected window={best:.0f}d on validation (val NDCG@10={best_val:.4f})")
        model = build(name, di, args, window=best)
        extra = f" (window={best:.0f}d)"
    else:
        model = build(name, di, args)
        extra = ""
    res = evaluate(model, di, args, user_eval=di['user_test'])
    print(f"  {name}{extra}: " + "  ".join(f"{m}@{k}={res[f'{m}@{k}']:.4f}"
                                           for k in (10, 20) for m in ('hr', 'ndcg')))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--model', default='all')
    ap.add_argument('--maxlen', type=int, default=50)
    # The split ratios and data root must match every other baseline exactly, or these numbers cannot
    # sit in the same table. They are the repo-wide defaults used by data.py in each baseline.
    ap.add_argument('--data_dir', default=os.path.join('data', 'gold'))
    ap.add_argument('--train_ratio', type=float, default=0.90)
    ap.add_argument('--val_ratio', type=float, default=0.05)
    a = ap.parse_args()

    di = get_data(a)
    names = list(MODELS) if a.model == 'all' else [a.model]
    print(f"\nSTATISTICS-ONLY BASELINES | {a.dataset} | deterministic, no training\n" + "=" * 64)
    out = {}
    for n in names:
        print(f"\n{n}")
        out[n] = run(n, di, a)

    print("\n" + "=" * 78)
    print(f"{'model':<14}" + "".join(f"{m}@{k:<7}" for k in (10, 20) for m in ('hr', 'ndcg')))
    print("-" * 78)
    for n, r in out.items():
        print(f"{n:<14}" + "".join(f"{r[f'{m}@{k}']:<11.4f}" for k in (10, 20) for m in ('hr', 'ndcg')))
    print("=" * 78)


if __name__ == '__main__':
    main()
