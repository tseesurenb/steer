"""Paired significance testing for model comparison.

Consumes the per-user metric dicts produced by evaluator.evaluate(..., per_user=True)
and computes a paired-bootstrap 95% CI on the difference (A - B) of a metric, plus a
Wilcoxon signed-rank test when scipy is available.

A "clear win" for A over B on a metric = the paired-bootstrap CI on the mean difference
excludes zero (and lies above it). This is the verdict engine for the design-space study.

Usage:
    from significance import paired_bootstrap
    res = paired_bootstrap(pu_A, pu_B, metric='ndcg@10')
    print(res['mean_diff'], res['ci'], res['significant'])
"""
import numpy as np


def _align(pu_a, pu_b, metric):
    """Align two per-user dicts by user id; return paired arrays (a, b)."""
    if metric not in pu_a or metric not in pu_b:
        raise KeyError(f"metric '{metric}' not in per-user dicts")
    a_map = dict(zip(pu_a['users'], pu_a[metric]))
    b_map = dict(zip(pu_b['users'], pu_b[metric]))
    common = [u for u in pu_a['users'] if u in b_map]  # preserve A's order
    if not common:
        raise ValueError("no overlapping users between the two evaluations")
    a = np.array([a_map[u] for u in common], dtype=np.float64)
    b = np.array([b_map[u] for u in common], dtype=np.float64)
    return a, b, common


def paired_bootstrap(pu_a, pu_b, metric='ndcg@10', n_boot=10000, alpha=0.05, seed=42):
    """Paired bootstrap over users on the difference (A - B) of `metric`.

    Args:
        pu_a, pu_b: per-user dicts from evaluate(per_user=True) for models A and B.
        metric: e.g. 'ndcg@10', 'hr@10'.
        n_boot: bootstrap resamples.
        alpha: 1 - confidence (0.05 -> 95% CI).
        seed: RNG seed for reproducibility.

    Returns dict:
        mean_a, mean_b, mean_diff, rel_improve (%), ci (low, high),
        p_boot (two-sided bootstrap p), significant (CI excludes 0), n_users,
        wilcoxon_p (or None if scipy unavailable).
    """
    a, b, common = _align(pu_a, pu_b, metric)
    d = a - b
    n = len(d)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)

    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    mean_diff = float(d.mean())

    # two-sided bootstrap p: reflect the mass on the far side of zero
    frac_le0 = float(np.mean(boot_means <= 0))
    p_boot = 2 * min(frac_le0, 1 - frac_le0)
    p_boot = min(p_boot, 1.0)

    mean_a, mean_b = float(a.mean()), float(b.mean())
    rel = 100.0 * mean_diff / mean_b if mean_b != 0 else float('nan')

    wilcoxon_p = None
    try:
        from scipy.stats import wilcoxon
        if np.any(d != 0):
            wilcoxon_p = float(wilcoxon(a, b, zero_method='wilcox').pvalue)
    except Exception:
        wilcoxon_p = None

    return {
        'metric': metric,
        'n_users': n,
        'mean_a': mean_a,
        'mean_b': mean_b,
        'mean_diff': mean_diff,
        'rel_improve': rel,
        'ci': (lo, hi),
        'p_boot': p_boot,
        'wilcoxon_p': wilcoxon_p,
        'significant': (lo > 0) or (hi < 0),  # CI excludes zero (either direction)
        'a_wins': lo > 0,                     # A significantly better than B
    }


def holm_correction(pvals, alpha=0.05):
    """Holm-Bonferroni: return boolean array of which hypotheses are rejected.

    Use across the set of primary comparisons (e.g. one per dataset) to control FWER.
    """
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        thresh = alpha / (m - rank)
        if pvals[i] <= thresh:
            reject[i] = True
        else:
            break  # once one fails, all larger p-values fail
    return reject


def format_verdict(res, name_a='A', name_b='B'):
    """One-line human-readable verdict for a comparison result."""
    lo, hi = res['ci']
    star = '' if res['significant'] else '  (n.s.)'
    w = f", wilcoxon p={res['wilcoxon_p']:.1e}" if res['wilcoxon_p'] is not None else ''
    return (f"{name_a} vs {name_b} [{res['metric']}]: "
            f"{res['mean_a']:.4f} vs {res['mean_b']:.4f}  "
            f"Δ={res['mean_diff']:+.4f} ({res['rel_improve']:+.1f}%)  "
            f"95% CI [{lo:+.4f}, {hi:+.4f}]  p_boot={res['p_boot']:.1e}{w}{star}")
