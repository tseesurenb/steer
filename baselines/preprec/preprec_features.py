"""PrepRec popularity-dynamics features, ported to OUR protocol (fair-comparison baseline).

WHY: PrepRec (RecSys 2024) is the closest prior art to our candidate-side method, so a fair
popularity-dynamics baseline is required for any temporal claim.

WHY PORT RATHER THAN RUN THEIR REPO: PrepRec splits **leave-one-out per user**; we split **globally
chronologically**. Numbers from their pipeline are not comparable to ours. Porting the representation and
running it through our harness isolates the thing we actually want to compare — the FEATURE DESIGN —
with split, evaluation, tuning budget and seeds held identical.

THEIR METHOD (from baselines/preprec/upstream/data/data.py):
    counter[item] += weight ** (last_period - period)        # weight = 0.5, exponential decay over periods
    perc          = 100 * rankdata(counter, "average") / n   # PERCENTILE RANK across items at that time
    coarse period = 366/12 ~= 30.5 d  (t1_size = 10 periods)
    fine   period = 366/62 ~=  5.9 d  (t2_size =  5 periods)
    items unseen in the window get percentile 0

DIFFERENCES FROM OURS (this is what the experiment measures):
    PrepRec : 2 scales, PERCENTILE-RANK encoded (relative, transferable)
    ours    : 4 scales, log1p of the ABSOLUTE decayed count
Everything else — backbone, split, metric, tuning, seeds — is held fixed.
"""
import numpy as np
from scipy.stats import rankdata

DAY = 86400.0
COARSE_DAYS = 366 / 12      # ~30.5 d — their t1_cutoff
FINE_DAYS = 366 / 62        # ~5.9 d  — their t2_cutoff
WEIGHT = 0.5                # their --weight: decay per PERIOD (not per day)


def preprec_features(item_times, alpha, ni, cutoff,
                     coarse_days=COARSE_DAYS, fine_days=FINE_DAYS, weight=WEIGHT):
    """[ni+1, 2] causal PrepRec-style features at `cutoff`: percentile-ranked coarse & fine popularity.

    Args:
        item_times: {item_id: sorted np.array of event timestamps}
        alpha:      per-item thinning factor (TRUE-demand scaling; see scripts/true_dynamics.py)
        ni:         number of items
        cutoff:     scoring time; only events with t < cutoff are used (strictly causal, as in PrepRec)

    Returns [ni+1, 2] = [coarse_percentile, fine_percentile], each in [0, 100]; 0 for unseen items.
    """
    coarse = np.zeros(ni + 1)
    fine = np.zeros(ni + 1)
    seen = np.zeros(ni + 1, dtype=bool)

    for j in range(1, ni + 1):
        tt = item_times.get(j)
        if tt is None or len(tt) == 0:
            continue
        pre = tt[tt < cutoff]                      # strictly causal
        if len(pre) == 0:
            continue
        seen[j] = True
        a = alpha[j]
        # period index counted BACK from the cutoff, then decayed by weight**periods (their formulation)
        cp = np.floor((cutoff - pre) / (coarse_days * DAY))
        fp = np.floor((cutoff - pre) / (fine_days * DAY))
        coarse[j] = a * np.sum(weight ** cp)
        fine[j] = a * np.sum(weight ** fp)

    out = np.zeros((ni + 1, 2))
    for col, vals in ((0, coarse), (1, fine)):
        v = vals[1:][seen[1:]]
        if len(v) == 0:
            continue
        perc = 100.0 * rankdata(v, method='average') / len(v)   # percentile rank across SEEN items
        full = np.zeros(ni)
        full[seen[1:]] = perc                                    # unseen items -> percentile 0
        out[1:, col] = full
    return out, ['preprec_coarse_pct', 'preprec_fine_pct']


def preprec_features_exact(dyn, ni, cutoff,
                           coarse_days=COARSE_DAYS, fine_days=FINE_DAYS, weight=WEIGHT):
    """PrepRec features computed from the SAME true daily demand our method uses (parity of information).

    WHY THIS EXISTS: fairness requires that the popularity-dynamics baseline see exactly
    the data we see. Feeding PrepRec the thinned observed stream while our method reads
    `true_dynamics.npz` would handicap it and invalidate the comparison. Here both read the side-channel,
    so the ONLY thing that differs is the feature design:

        PrepRec : 2 scales (~30.5d, ~5.9d), decay per PERIOD, PERCENTILE-RANK encoded
        ours    : 4 scales (7/30/90/365d), decay per DAY, log1p of the ABSOLUTE decayed count

    Strictly causal: only day bins strictly before `cutoff` contribute (dyn.decayed enforces this).
    """
    from scipy.stats import rankdata as _rank
    d0 = dyn._day_of(cutoff)
    m = dyn.day < d0
    out = np.zeros((ni + 1, 2))
    if not m.any():
        return out, ['preprec_coarse_pct', 'preprec_fine_pct']
    dt_days = (d0 - dyn.day[m]).astype(np.float64)
    it, c = dyn.item[m], dyn.count[m]
    seen = np.zeros(ni + 1, dtype=bool)
    seen[:] = np.bincount(np.clip(it, 0, ni), minlength=ni + 1) > 0
    for col, per in ((0, coarse_days), (1, fine_days)):
        # their formulation: decay by weight ** (number of whole PERIODS back from the cutoff)
        w = weight ** np.floor(dt_days / per)
        v = np.bincount(np.clip(it, 0, ni), weights=c * w, minlength=ni + 1)[:ni + 1]
        s = seen[1:]
        if not s.any():
            continue
        perc = 100.0 * _rank(v[1:][s], method='average') / int(s.sum())
        full = np.zeros(ni)
        full[s] = perc                                       # unseen items keep percentile 0
        out[1:, col] = full
    return out, ['preprec_coarse_pct', 'preprec_fine_pct']


def preprec_plus_static(item_times, alpha, ni, cutoff):
    """PrepRec percentiles + log lifetime popularity (a fairer, slightly stronger variant).

    Our own leave-one-out ablation found lifetime popularity carries part of the signal (Δ+0.0017 on 30m),
    and PrepRec's percentiles are purely relative. Including it avoids handicapping the baseline through an
    omission we already know matters — i.e. this is the *strong* version of the baseline, per TRAIN_EVAL §7.
    """
    F, names = preprec_features(item_times, alpha, ni, cutoff)
    static = np.zeros((ni + 1, 1))
    for j in range(1, ni + 1):
        tt = item_times.get(j)
        if tt is not None and len(tt):
            static[j, 0] = np.log1p(alpha[j] * int((tt < cutoff).sum()))
    return np.hstack([F, static]), names + ['log_static']
