"""Statistics-only rankers: no training, no parameters, no gradients.

WHY THESE EXIST
The paper's own fair-comparison rule requires a popularity/recency-aware baseline for any temporal
claim. K1-POI (KDD'26) makes the same point empirically:
counting baselines built from the training split alone reach "performance comparable to many carefully
designed methods", so a temporal model that cannot beat them has not demonstrated much.

RECENTPOP IS THE ONE THAT MATTERS. STEER's candidate side re-ranks by recent-window item demand, so
RecentPop is that signal stripped of everything else -- no backbone, no sequence model, no learning. It
is the tightest possible control on the paper's central mechanism.

WHAT IS DELIBERATELY ABSENT
K1-POI also reports "User Popularity" (rank items by the user's own visit counts). That baseline does
not transfer to this protocol: next-item evaluation masks every item the user already consumed, so a
user's own counts are zero for every candidate that can still be scored. It would rank by ties alone.
Rather than report a degenerate number, it is omitted and the reason recorded here.

CAUSALITY
Every count comes from the TRAIN split only. Nothing reads validation or test interactions, and no
statistic is computed at or after the evaluation cutoff.
"""
from collections import defaultdict

import numpy as np
import torch

DAY = 86400.0


class _Base:
    """Scores every item for a batch of users. `predict` matches the interface evaluate() expects."""

    def predict(self, seq, all_items):
        raise NotImplementedError

    def _tile(self, scores, batch):
        """A user-independent ranking: the same score vector for every row in the batch."""
        return torch.from_numpy(scores).float().unsqueeze(0).repeat(batch, 1)


class GlobalPop(_Base):
    """Rank by how many distinct users adopted the item in train. The classic non-personalised floor."""

    def __init__(self, num_items, user_train, **kw):
        c = np.zeros(num_items, dtype=np.float64)
        for items in user_train.values():
            for it in items:
                if 0 < it <= num_items:
                    c[it - 1] += 1.0
        self.scores = c

    def predict(self, seq, all_items):
        return self._tile(self.scores, seq.shape[0])


class RecentPop(_Base):
    """Rank by adoptions inside the LAST `window` days of the train split.

    This is exactly the quantity STEER's candidate side re-ranks with, computed directly from counts.
    The window is chosen on VALIDATION from the same grid the candidate side uses, never on test.
    """

    def __init__(self, num_items, user_train, user_train_ts, window=90.0, **kw):
        t_max = max((ts[-1] for ts in user_train_ts.values() if len(ts)), default=0.0)
        cutoff = t_max - window * DAY
        c = np.zeros(num_items, dtype=np.float64)
        for u, items in user_train.items():
            ts = user_train_ts.get(u, [])
            for it, t in zip(items, ts):
                if 0 < it <= num_items and t >= cutoff:
                    c[it - 1] += 1.0
        self.scores = c
        self.window = window

    def predict(self, seq, all_items):
        return self._tile(self.scores, seq.shape[0])


class Markov1(_Base):
    """Rank by first-order transition counts from the user's LAST train item.

    Backs off to global popularity, scaled below the smallest real transition count so that a genuine
    transition always outranks a popularity tie-break rather than competing with it.
    """

    def __init__(self, num_items, user_train, **kw):
        self.num_items = num_items
        self.trans = defaultdict(lambda: defaultdict(float))
        for items in user_train.values():
            for a, b in zip(items, items[1:]):
                if 0 < a <= num_items and 0 < b <= num_items:
                    self.trans[a][b] += 1.0
        pop = np.zeros(num_items, dtype=np.float64)
        for items in user_train.values():
            for it in items:
                if 0 < it <= num_items:
                    pop[it - 1] += 1.0
        self.backoff = pop / (pop.max() + 1e-9) * 0.5      # strictly below any count of 1

    def _row(self, last):
        s = self.backoff.copy()
        for b, c in self.trans.get(last, {}).items():
            s[b - 1] += c
        return s

    def predict(self, seq, all_items):
        rows = [self._row(int(r[-1])) for r in seq]
        return torch.from_numpy(np.stack(rows)).float()


class Markov1User(Markov1):
    """Markov1 with a user-specific transition table layered on top of the global one.

    Sparse corpora give most users no repeated context, so this usually falls back to global Markov-1;
    it is included because K1-POI reports it and because the gap between the two says how much
    personalised transition evidence a corpus actually carries.
    """

    def __init__(self, num_items, user_train, **kw):
        super().__init__(num_items, user_train, **kw)
        self.user_trans = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        for u, items in user_train.items():
            for a, b in zip(items, items[1:]):
                if 0 < a <= num_items and 0 < b <= num_items:
                    self.user_trans[u][a][b] += 1.0
        self._users = None

    def set_users(self, users):
        """evaluate() passes only sequences, so the caller supplies the batch's user ids."""
        self._users = users

    def predict(self, seq, all_items):
        rows = []
        for i, r in enumerate(seq):
            last = int(r[-1])
            s = self._row(last)
            if self._users is not None:
                for b, c in self.user_trans.get(self._users[i], {}).get(last, {}).items():
                    s[b - 1] += 10.0 * c          # personal evidence dominates the global table
            rows.append(s)
        return torch.from_numpy(np.stack(rows)).float()


MODELS = {'globalpop': GlobalPop, 'recentpop': RecentPop,
          'markov1': Markov1, 'markov1user': Markov1User}
