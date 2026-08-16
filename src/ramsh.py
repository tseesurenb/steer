"""RAMSH — Reliability-Adaptive Multi-Scale Hazard prior (post-hoc, frozen backbone)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from candidate_ranking import build_rerank_data, DAY

SCALES = [7.0, 30.0, 90.0, 365.0]          # log-spaced decay constants (days)
TAU_EB_GRID = [0.0, 1.0, 5.0, 20.0, 100.0]  # 0 => gate disabled (ablation)


def _fit_len(v, n):
    """Trim/pad a per-item array to length n (dyn spans ALL items; callers may use a smaller ni)."""
    if len(v) == n:
        return v
    out = np.zeros(n, dtype=v.dtype)
    out[:min(n, len(v))] = v[:min(n, len(v))]
    return out


def multiscale_features(item_times, alpha, ni, cutoff, scales=None, dyn=None):
    """[ni+1, F] causal features at `cutoff`: log static, log decayed counts per scale, staleness, age."""
    # `scales` must not default to the module global in the signature: a default argument binds at
    # definition time, so callers overriding SCALES would silently be ignored.
    if scales is None:
        scales = SCALES
    from item_demand_dynamics import ExactDynamics
    if isinstance(dyn, ExactDynamics):
        n_j = _fit_len(dyn.count_before(cutoff), ni + 1)
        C = dyn.decayed(scales, cutoff)                      # [dyn.ni+1, len(scales)] TRUE decayed demand
        C = np.vstack([_fit_len(C[:, k], ni + 1) for k in range(C.shape[1])]).T
        tf, tl = (_fit_len(x, ni + 1) for x in dyn.first_last_before(cutoff))
        stale = np.where(tl > 0, np.log1p((cutoff - tl) / DAY), 0.0)
        age = np.where(tf > 0, np.log1p((cutoff - tf) / DAY), 0.0)
        F = np.column_stack([np.log1p(n_j), np.log1p(C), stale, age])
        F[0] = 0.0                                            # index 0 is the padding item
        R = C.sum(axis=1); R[0] = 0.0
        names = ['log_static'] + [f'log_c{int(s)}d' for s in scales] + ['staleness', 'age']
        return F, names, R

    F = np.zeros((ni + 1, 3 + len(scales)), dtype=np.float64)
    R = np.zeros(ni + 1)                      # effective recent evidence, for the EB gate
    for j in range(1, ni + 1):
        tt = item_times.get(j)
        if tt is None or len(tt) == 0:
            continue
        pre = tt[tt < cutoff]
        if len(pre) == 0:
            continue
        a = alpha[j]
        dt = (cutoff - pre) / DAY
        cs = [a * np.exp(-dt / s).sum() for s in scales]
        n_j = a * len(pre)
        stale = np.log1p((cutoff - pre[-1]) / DAY)
        age = np.log1p((cutoff - pre[0]) / DAY)
        F[j] = [np.log1p(n_j)] + [np.log1p(c) for c in cs] + [stale, age]
        R[j] = float(np.sum(cs))
    names = ['log_static'] + [f'log_c{int(s)}d' for s in scales] + ['staleness', 'age']
    return F, names, R


def eb_gate(R, tau):
    """Empirical-Bayes shrinkage: a_j = R_j/(R_j+tau). tau=0 disables the gate (a_j=1)."""
    if tau <= 0:
        return np.ones_like(R)
    return R / (R + tau)


def gate_matrix(R, tau, n_feat, mode='recency', n_scales=None):
    """Per-feature gating mask [ni+1, n_feat]."""
    a = eb_gate(R, tau)
    G = np.ones((len(R), n_feat))
    if tau <= 0:
        return G
    if mode == 'all':
        G *= a[:, None]
    else:                       # features are [log_static, log_c*, ..., staleness, age]
        G[:, 1:1 + (n_scales if n_scales is not None else len(SCALES))] = a[:, None]
    return G


def fit_prior(sc_v, users_v, targets_v, F_v, gate_v, ni, seed, ortho=0.0, reg=1.0, l1=0.0):
    """Fit the time prior on the LATE-val slice with the backbone frozen. Returns a scorer."""
    Fg = F_v * gate_v                                # gated features (per-feature mask)
    X, y = build_rerank_data(sc_v, users_v, targets_v, Fg, ni, seed=seed)
    if l1 > 0:      # L1 needs the saga/liblinear solver; C is the INVERSE strength
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=800, C=1.0 / l1, penalty='l1',
                                               solver='liblinear')).fit(X, y)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=reg)).fit(X, y)
    return clf


def apply_prior(clf, sc, F, gate, ni, ortho=0.0, legacy=False):
    """Rank by the logit the re-ranker was actually TRAINED on: t(u,j) = w_s*s(u,j) + F_gated(j) @ w_f."""
    Fg = (F * gate)[1:ni + 1]
    lr = clf.named_steps['logisticregression']; sca = clf.named_steps['standardscaler']
    w = lr.coef_[0] / sca.scale_
    w_s, w_f = w[0], w[1:]
    prior = Fg @ w_f                                 # [ni] item-level time prior
    if legacy:
        assert w_s > 0, f"legacy path is invalid at w_s={w_s:.4g} <= 0"
        out = sc + (prior / w_s)[None, :]
        if ortho > 0:
            b = sc - sc.mean(1, keepdims=True)
            p = np.broadcast_to(prior, sc.shape) - prior.mean()
            proj = ((b * p).sum(1, keepdims=True) / ((b * b).sum(1, keepdims=True) + 1e-9)) * b
            out = sc + (p - ortho * proj) / w_s
        return out
    out = w_s * sc + prior[None, :]
    if ortho > 0:                                    # remove the component explained by the backbone
        b = sc - sc.mean(1, keepdims=True)
        p = np.broadcast_to(prior, sc.shape) - prior.mean()
        denom = (b * b).sum(1, keepdims=True) + 1e-9
        proj = ((b * p).sum(1, keepdims=True) / denom) * b
        out = w_s * sc + (p - ortho * proj)
    return out
