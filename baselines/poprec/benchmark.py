"""Popularity baselines .

This is that baseline, in three strengths, all NON-PERSONALIZED (one ranking for everyone, minus the
user's train items). If a model that ignores the user entirely comes close to a sequential recommender,
that is important to know.

  MostPop     rank by LIFETIME interaction count before the cutoff
  RecentPop   rank by count in the last W days, W SELECTED ON VALIDATION from the same grid our
              method uses -- this is the strong version, and the honest competitor to candidate-side
              recency features
  DecayPop    rank by exponentially decayed demand sum(exp(-dt/tau)), tau selected on validation

All features are strictly causal (events with t < cutoff only), matching the main protocol. These are
deterministic given the data -- no trainable parameters, so results are identical across seeds and are
reported without a std, exactly as v1 reported TALE.

Usage: python baselines/poprec/benchmark.py --dataset aws-health --device cuda
"""
import argparse
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, os.path.join(_ROOT, 'scripts'))

from evaluator import _get_valid_users
from candidate_gauntlet import metrics_from_ranking
from true_dynamics import load_gold
from data import get_data_loaders

DAY = 86400.0
WINDOWS = [7., 14., 30., 60., 90., 180., 365.]
TAUS = [7., 30., 90., 365.]
METRICS = ('hr@10', 'ndcg@10', 'hr@20', 'ndcg@20')


def counts_before(I, T, ni, cutoff, window=None, tau=None):
    """Causal per-item score at `cutoff`: lifetime count, windowed count, or decayed demand."""
    m = T < cutoff
    it, tt = I[m], T[m]
    s = np.zeros(ni + 1)
    if tau is not None:
        np.add.at(s, it, np.exp(-(cutoff - tt) / (tau * DAY)))
    elif window is not None:
        k = tt >= cutoff - window * DAY
        np.add.at(s, it[k], 1.0)
    else:
        np.add.at(s, it, 1.0)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='aws-health')
    ap.add_argument('--device', default='cuda')      # accepted for interface parity; unused
    ap.add_argument('--runs', type=int, default=5)   # accepted for parity; the models are deterministic
    a = ap.parse_args()

    folder = a.dataset
    dpath = os.path.join('data', 'gold', folder, f'{folder}-time.txt')
    U, I, T, C, A = load_gold(dpath)
    ni_all = int(I.max())
    rng0 = T.max() - T.min()
    val_cut = T.min() + 0.90 * rng0
    test_cut = T.min() + 0.95 * rng0

    class _A:
        pass
    ar = _A()
    ar.maxlen, ar.batch_size = 50, 512
    ar.train_ratio, ar.val_ratio = 0.90, 0.05
    ar.t_mode, ar.seed, ar.num_workers = '', 42, 0
    _, di = get_data_loaders(dpath, ar)
    ni = di['num_items']
    uv, ut = di['user_val'], di['user_test']
    vu_v = _get_valid_users(di['user_train'], uv)
    vu_t = _get_valid_users(di['user_train'], ut)
    pop_life = counts_before(I, T, ni, test_cut)

    def score_rows(vec, users):
        return np.tile(vec[1:ni + 1][None, :], (len(users), 1))

    def evaluate(vec_val_fn, vec_test_fn, label, grid):
        """Pick the hyperparameter on VALIDATION, then evaluate once on test."""
        best, best_v = None, -1.0
        for g in grid:
            di['_ue'] = uv
            v = metrics_from_ranking(score_rows(vec_val_fn(g), vu_v), vu_v,
                                     di['user_train'], uv, ni, pop_life)['ndcg@10']
            if v > best_v:
                best, best_v = g, v
        di['_ue'] = ut
        r = metrics_from_ranking(score_rows(vec_test_fn(best), vu_t), vu_t,
                                 di['user_train'], ut, ni, pop_life)
        print(f"  {label:<12}" + "".join(f"{k}={r[k]:.4f}  " for k in METRICS)
              + (f"(selected {best:g}d on val)" if best is not None else ""), flush=True)
        return r

    print(f"[{folder}] POPULARITY BASELINES (non-personalized, causal, deterministic)", flush=True)
    res = {}
    di['_ue'] = ut
    r = metrics_from_ranking(score_rows(counts_before(I, T, ni, test_cut), vu_t), vu_t,
                             di['user_train'], ut, ni, pop_life)
    print(f"  {'MostPop':<12}" + "".join(f"{k}={r[k]:.4f}  " for k in METRICS), flush=True)
    res['MostPop'] = r
    res['RecentPop'] = evaluate(lambda w: counts_before(I, T, ni, val_cut, window=w),
                                lambda w: counts_before(I, T, ni, test_cut, window=w),
                                'RecentPop', WINDOWS)
    res['DecayPop'] = evaluate(lambda t: counts_before(I, T, ni, val_cut, tau=t),
                               lambda t: counts_before(I, T, ni, test_cut, tau=t),
                               'DecayPop', TAUS)

    print(f"\n{'-'*60}")
    for name in ('MostPop', 'RecentPop', 'DecayPop'):
        d = res[name]
        for k in METRICS:
            # same bracket format the other baseline runners emit, so assemble_table3.py can parse it
            print(f"{k:<16} {d[k]:.4f}     0.0000     [{', '.join(f'{d[k]:.4f}' for _ in range(a.runs))}]"
                  f"   # {name}")
        print('-' * 60)
    print("\nNOTE: deterministic given the data -- no trainable parameters, so every seed is identical\n"
          "(v1 reported TALE the same way).")


if __name__ == '__main__':
    main()
