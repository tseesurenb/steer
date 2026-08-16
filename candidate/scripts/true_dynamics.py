"""TRUE causal item dynamics — uses the preserved pre-filter statistics instead of recounting.

WHY THIS EXISTS:
  The gold format is `UserID ItemID Timestamp CumulativeCount Age` where col4/col5 are the TRUE item
  dynamics computed BEFORE user/item filtering (see data/preprocessing.md "Item Stats BEFORE Any
  Filtering"), and item_features.txt holds the TRUE `t_first t_last n_users` per item.
  The earlier candidate-side code (`load_interactions` + `causal_item_features`) read only cols 1-3 and
  RECOUNTED popularity from the FILTERED file. Measured damage (median observed/true popularity):
      30m 1.19 (fine — item-core-150 keeps items dense)   beauty 0.20   health 0.15
  So temporal features on beauty/health were built from ~15-20% of real demand => noise, while 30m was
  effectively correct. Any cross-domain comparison built on that is invalid.

WHAT THIS DOES
  Reconstructs each item's TRUE cumulative-demand trajectory from col4, then answers
  "true demand of item j in the window (C-w, C]" as a difference of true counts — which INCLUDES the
  interactions of users removed by the core filter.

  col4 is live only up to the preprocessing train cutoff (t_cut, = 90% of span; verified: it freezes
  afterwards). Past t_cut we extrapolate with the item's own thinning factor
      alpha_j = true_count_j(t_cut) / observed_count_j(t_cut)      (>=1, estimated on train only)
  applied to the observed increments. All features at cutoff C use only interactions with t < C.
"""
import os
import numpy as np

DAY = 86400.0


def load_gold(path):
    """Read the FULL gold format: user, item, ts, true_cumcount(col4), true_age(col5)."""
    U, I, T, C, A = [], [], [], [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                U.append(int(p[0])); I.append(int(p[1])); T.append(int(p[2]))
                C.append(float(p[3])); A.append(float(p[4]))
            elif len(p) >= 3:
                U.append(int(p[0])); I.append(int(p[1])); T.append(int(p[2]))
                C.append(0.0); A.append(0.0)
    return (np.array(U), np.array(I), np.array(T, dtype=np.float64),
            np.array(C, dtype=np.float64), np.array(A, dtype=np.float64))


def load_item_features(dataset_dir, ni):
    """TRUE per-item t_first / t_last / n_users (pre-filter). Rows: ItemID t_first t_last n_users."""
    t_first = np.zeros(ni + 1); t_last = np.zeros(ni + 1); n_users = np.zeros(ni + 1)
    p = os.path.join(dataset_dir, 'item_features.txt')
    with open(p) as f:
        for line in f:
            q = line.split()
            if len(q) < 4 or line.startswith('#'):
                continue
            try:
                iid = int(q[0])
            except ValueError:
                continue
            if 0 < iid <= ni:
                t_first[iid] = float(q[1]); t_last[iid] = float(q[2]); n_users[iid] = float(q[3])
    return t_first, t_last, n_users


class TrueDynamics:
    """Per-item TRUE cumulative-demand trajectory, queryable at any cutoff."""

    def __init__(self, items, ts, cum, ni, t_cut):
        self.ni = ni; self.t_cut = t_cut
        order = np.argsort(ts, kind='stable')
        it, tt, cc = items[order], ts[order], cum[order]
        self.traj_t = {}   # item -> sorted timestamps (pre-t_cut, where col4 is live)
        self.traj_c = {}   # item -> TRUE cumulative count at those timestamps
        self.post_t = {}   # item -> observed timestamps at/after t_cut (col4 frozen -> extrapolate)
        pre = tt < t_cut
        # pre-cutoff trajectory (true counts)
        bt, bc = {}, {}
        for i, t, c in zip(it[pre], tt[pre], cc[pre]):
            if 0 < i <= ni:
                bt.setdefault(i, []).append(t); bc.setdefault(i, []).append(c)
        self.traj_t = {i: np.asarray(v) for i, v in bt.items()}
        self.traj_c = {i: np.maximum.accumulate(np.asarray(bc[i])) for i in bt}
        # post-cutoff observed events (used only via alpha extrapolation)
        pt = {}
        for i, t in zip(it[~pre], tt[~pre]):
            if 0 < i <= ni:
                pt.setdefault(i, []).append(t)
        self.post_t = {i: np.asarray(v) for i, v in pt.items()}
        # thinning factor alpha_j on TRAIN only: true_count / observed_count
        self.alpha = np.ones(ni + 1)
        for i, tc in self.traj_c.items():
            obs = len(self.traj_t[i])
            if obs > 0 and tc[-1] > 0:
                self.alpha[i] = max(1.0, float(tc[-1]) / obs)

    def count_at(self, i, t):
        """TRUE cumulative demand of item i strictly before time t."""
        if i not in self.traj_t and i not in self.post_t:
            return 0.0
        base = 0.0
        if i in self.traj_t:
            tt = self.traj_t[i]
            k = np.searchsorted(tt, min(t, self.t_cut), side='left')
            base = float(self.traj_c[i][k - 1]) if k > 0 else 0.0
        if t > self.t_cut and i in self.post_t:
            extra = int(np.searchsorted(self.post_t[i], t, side='left'))
            base += self.alpha[i] * extra          # scale thinned observations to true scale
        return base


class ExactDynamics:
    """TRUE per-item demand at DAY resolution, from `true_dynamics.npz` (built by
    data/prep/extract_true_dynamics.py from the unfiltered raw dump).

    Why this beats `TrueDynamics` above: col4 gives the true cumulative COUNT, but it only steps at
    OBSERVED timestamps — on beauty that is 3.4 steps to describe 41.2 real events, so any recency window
    is estimated from a ~20% survivor sample and the post-cutoff part needs an `alpha` extrapolation.
    Here every event of every user is present with its own day, so counts are exact and no alpha is needed.

    Gold interaction rows are NOT involved — this is a side file. Non-temporal models never open it.

    CAUSALITY: `count_before(t)` and `decayed(taus, t)` use only days strictly before `t`. The stored
    array spans the full window on purpose (a candidate scored at time c may legitimately see everything
    before c); never read a whole row.
    """

    SHIFT = 2 ** 21          # must match extract_true_dynamics.py's packing

    def __init__(self, path):
        z = np.load(path)
        self.t_min, self.t_max = int(z['t_min']), int(z['t_max'])
        self.t_cut, self.day0 = int(z['t_cut']), int(z['day0'])
        self.indptr = z['indptr'].astype(np.int64)
        self.day = z['day'].astype(np.int64)
        self.count = z['count'].astype(np.float64)
        self.n_true_train = z['n_true_train'].astype(np.float64)
        self.ni = len(self.indptr) - 2
        row_len = np.diff(self.indptr)
        self.item = np.repeat(np.arange(self.ni + 1), row_len)     # gold id per stored cell
        self.key = self.item * self.SHIFT + self.day               # already globally sorted
        self.cum = np.concatenate([[0.0], np.cumsum(self.count)])  # prefix sums for O(1) row queries
        self.starts = self.indptr[:-1]                             # row start per gold id
        self.alpha = np.ones(self.ni + 1)                          # counts are exact; no thinning fix-up

    def _day_of(self, t):
        return int((t - self.day0) // DAY)

    def count_before(self, t):
        """[ni+1] TRUE cumulative demand of every item strictly before `t`. Fully vectorised."""
        d = self._day_of(t)
        probe = np.arange(self.ni + 1) * self.SHIFT + d
        k = np.searchsorted(self.key, probe, side='left')           # first cell with day >= d, per row
        return self.cum[k] - self.cum[self.starts]

    def count_at(self, i, t):
        """Scalar form, interface-compatible with TrueDynamics.count_at."""
        if not (0 < i <= self.ni):
            return 0.0
        lo, hi = self.starts[i], self.indptr[i + 1]
        if hi <= lo:
            return 0.0
        k = lo + int(np.searchsorted(self.day[lo:hi], self._day_of(t), side='left'))
        return float(self.cum[k] - self.cum[lo])

    def decayed(self, taus_days, cutoff):
        """[ni+1, len(taus)] multi-scale decayed demand  c_j(t) = sum_e exp(-dt_e / tau)  on TRUE demand.

        This is the quantity the multi-scale component actually wants and the one that was previously
        inestimable on beauty/health.
        """
        d = self._day_of(cutoff)
        m = self.day < d
        if not m.any():
            return np.zeros((self.ni + 1, len(taus_days)))
        dt = (d - self.day[m]).astype(np.float64)
        it, c = self.item[m], self.count[m]
        out = np.zeros((self.ni + 1, len(taus_days)))
        for k, tau in enumerate(taus_days):
            out[:, k] = np.bincount(it, weights=c * np.exp(-dt / float(tau)), minlength=self.ni + 1)
        return out

    def first_last_before(self, t):
        """[ni+1] x2 TRUE first / last event day-times strictly before `t` (epoch seconds, day-resolved)."""
        d = self._day_of(t)
        probe = np.arange(self.ni + 1) * self.SHIFT + d
        k = np.searchsorted(self.key, probe, side='left')
        tf = np.zeros(self.ni + 1); tl = np.zeros(self.ni + 1)
        has = k > self.starts
        idx = np.where(has)[0]
        tf[idx] = self.day0 + self.day[self.starts[idx]] * DAY
        tl[idx] = self.day0 + self.day[k[idx] - 1] * DAY
        return tf, tl


def load_exact_dynamics(dataset_dir, required=False):
    """Return ExactDynamics if `true_dynamics.npz` is present, else None (callers fall back to col4)."""
    p = os.path.join(dataset_dir, 'true_dynamics.npz')
    if os.path.exists(p):
        return ExactDynamics(p)
    if required:
        raise FileNotFoundError(f"{p} not found — run data/prep/extract_true_dynamics.py")
    return None


def true_causal_features(items, ts, cum, ni, cutoff, w, t_cut, t_first, t_last, dyn=None, long_w=365.0):
    """Causal per-item features at `cutoff` for recency window `w` (days), on the TRUE demand scale.

    Returns [ni+1, 5]: log_static, log_rec_w, staleness, age, momentum  (+ names, + static for tail stats).
    All quantities use only information before `cutoff`.
    """
    d = dyn if dyn is not None else TrueDynamics(items, ts, cum, ni, t_cut)

    if isinstance(d, ExactDynamics):
        # EXACT path: every event of every user is present at day resolution, so counts are exact and
        # first/last come from the data itself rather than from item_features + an alpha extrapolation.
        # Also fully vectorised — no per-item Python loop over ~180k items.
        # ExactDynamics spans ALL items in the gold file; callers may pass a smaller ni
        # (di['num_items']). Trim/pad so the returned arrays are always [ni+1].
        def _f(v):
            if len(v) == ni + 1:
                return v
            o = np.zeros(ni + 1, dtype=v.dtype)
            o[:min(ni + 1, len(v))] = v[:min(ni + 1, len(v))]
            return o
        static = _f(d.count_before(cutoff))
        rec_w = np.maximum(static - _f(d.count_before(cutoff - w * DAY)), 0)
        rec_l = np.maximum(static - _f(d.count_before(cutoff - long_w * DAY)), 0)
        tf, tl = (_f(x) for x in d.first_last_before(cutoff))
    else:
        idx = np.arange(ni + 1)
        static = np.array([d.count_at(i, cutoff) for i in idx])
        rec_w = static - np.array([d.count_at(i, cutoff - w * DAY) for i in idx])
        rec_l = static - np.array([d.count_at(i, cutoff - long_w * DAY) for i in idx])
        rec_w = np.maximum(rec_w, 0); rec_l = np.maximum(rec_l, 0)
        # TRUE first/last from the preserved item_features (pre-filter), clipped to be causal
        tf = np.where((t_first > 0) & (t_first < cutoff), t_first, 0.0)
        tl = np.where((t_last > 0) & (t_last < cutoff), t_last, 0.0)
        # if the true last event is after the cutoff, fall back to the last observed pre-cutoff event
        for i in idx:
            if tl[i] == 0 and i in d.traj_t:
                tt = d.traj_t[i]
                k = np.searchsorted(tt, cutoff, side='left')
                if k > 0: tl[i] = tt[k - 1]
    age = np.where(tf > 0, np.log1p((cutoff - tf) / DAY), 0.0)
    staleness = np.where(tl > 0, np.log1p((cutoff - tl) / DAY), 0.0)
    momentum = np.log1p(rec_w) - np.log1p(rec_l * w / long_w)
    F = np.stack([np.log1p(static), np.log1p(rec_w), staleness, age, momentum], axis=1)
    names = ['log_static', f'log_rec{int(w)}', 'staleness', 'age', 'momentum']
    return F, names, static
