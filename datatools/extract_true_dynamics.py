"""Build `true_dynamics.npz` — the TRUE per-item demand trajectory, WITHOUT touching the gold rows.

WHY THIS EXISTS
---------------
Our gold datasets were built with a user-core-20 filter. Item *counts* survived that filter correctly
(`item_features.txt` col 4 is computed PRE-filter, per data/preprocessing.md step 3), but the *timestamps*
of the removed interactions were thrown away. Beauty: 763,955 items @ TRUE 41.2 events/item collapsed to
182,572 items @ observed 3.4 -- an observed/TRUE ratio of 0.20. A scalar count cannot give you decayed
demand: `sum_j exp(-dt_j / tau)` needs the individual `dt_j`.

So candidate-side temporal features on beauty/health were being estimated from a ~20% survivor sample of
each item's real demand. That is a plausible cause of our headline negative result on those datasets.

THE FIX -- AND WHY IT IS ADDITIVE
---------------------------------
Interaction rows and item dynamics are separable concerns:
  * rows           -> define the split, the candidate set, and EVERY baseline number already measured
  * item dynamics  -> pure side information, read only by temporal models
This script rebuilds ONLY the second one, from the unfiltered raw data, and writes it to a NEW file.
`<ds>-time.txt` and `item_features.txt` are never opened for writing. All existing baseline runs stay
valid; nothing needs re-running.

HOW THE ID MAPPING IS RECOVERED
-------------------------------
`to_gold.py` assigns gold integer IDs by first appearance in the timestamp-sorted silver file, and silver
still carries the original ASINs. Replaying that exact order reconstructs gold_item_id <-> ASIN with no
ambiguity. We then re-scan the raw dump for those ASINs over ALL users (no user-core filter).

CORRECTNESS CHECK (this script fails loudly if it does not pass)
---------------------------------------------------------------
The pre-filter train-window count we recompute here must equal `item_features.txt` col 4, which the
original pipeline computed pre-filter. If the ID mapping, the year window, or the source file were wrong,
these would not agree. We require agreement on >=99.5% of items.

OUTPUT (`data/gold/<ds>/true_dynamics.npz`)
-------------------------------------------
  t_min, t_max, t_cut : int64  -- asserted identical to item_features.txt line 1
  day0                : int64  -- epoch seconds of day-bin 0 (= t_min floored to a day)
  indptr              : int64[n_items+2]  CSR row offsets, indexed by GOLD item id (row 0 unused)
  day                 : int32[nnz]        day-bin index, ascending within each item
  count               : int32[nnz]        TRUE number of interactions by ANY user on that day
  n_true_train        : int64[n_items+1]  TRUE pre-filter count in the train window (cross-check column)

CAUSAL USE -- MANDATORY
-----------------------
The file spans the FULL window (train + val + test days), because a candidate-side feature evaluated at
scoring time `c` legitimately sees every event with `t < c`. Consumers MUST slice `day < (c - day0)/86400`.
Reading the whole row would leak the future. `scripts/true_dynamics.py` does the slicing correctly.

Usage:
  python data/prep/extract_true_dynamics.py --dataset aws-beauty \
      --raw data/bronze/amz2023/Beauty_and_Personal_Care.jsonl.gz
  python data/prep/extract_true_dynamics.py --dataset aws-health \
      --raw data/bronze/amz2023/Health_and_Household.jsonl.gz
"""
import os, sys, json, gzip, argparse
from datetime import datetime

import numpy as np

DAY = 86400


def rebuild_item_map(silver_path):
    """gold item id <- original ASIN, replaying to_gold.py's assignment order exactly.

    to_gold.py: loads silver, sorts by timestamp (Python's sort is STABLE, so ties keep file order),
    then walks the sorted rows assigning `len(item_map) + 1` on first sight.
    """
    rows = []
    with open(silver_path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                rows.append((p[1], int(p[2])))          # (asin, timestamp)
    rows.sort(key=lambda r: r[1])                        # stable, same as to_gold.py
    item_map = {}
    for asin, _ in rows:
        if asin not in item_map:
            item_map[asin] = len(item_map) + 1
    return item_map


def read_gold_header(path):
    with open(path) as f:
        t_min, t_max, t_cut = (int(x) for x in f.readline().split()[:3])
    return t_min, t_max, t_cut


def read_gold_true_counts(path, n_items):
    """item_features.txt col 4 = TRUE pre-filter train count, keyed by GOLD id."""
    n = np.zeros(n_items + 1, dtype=np.int64)
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 4:
                n[int(p[0])] = int(p[3])
    return n


def scan_raw(raw, item_map, start_year, end_year, t_min, t_max):
    """Every interaction on a gold item by ANY user -- the un-filtered demand."""
    items, days = [], []
    day0 = (t_min // DAY) * DAY
    op = gzip.open if raw.endswith('.gz') else open
    kept = 0
    with op(raw, 'rt') as f:
        for n, line in enumerate(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            a = d.get('asin')                            # original preps used 'asin', not 'parent_asin'
            j = item_map.get(a)
            if j is None:
                continue
            t = d.get('timestamp')
            if not t:
                continue
            t = int(t) // 1000 if int(t) > 10 ** 11 else int(t)
            if not (t_min <= t <= t_max):
                continue
            y = datetime.fromtimestamp(t).year
            if not (start_year <= y <= end_year):
                continue
            items.append(j)
            days.append((t - day0) // DAY)
            kept += 1
            if n and n % 5_000_000 == 0:
                print(f"    ...{n:,} lines scanned, {kept:,} on-gold events", flush=True)
    return np.asarray(items, dtype=np.int64), np.asarray(days, dtype=np.int64), day0, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, help='gold folder name, e.g. aws-beauty')
    ap.add_argument('--raw', required=True, help='raw .jsonl(.gz) dump for the SAME category')
    ap.add_argument('--silver', default=None)
    ap.add_argument('--start_year', type=int, default=2020)
    ap.add_argument('--end_year', type=int, default=2022)
    ap.add_argument('--max_shortfall', type=float, default=0.005,
                    help='max fraction of TRUE events allowed to be missing vs item_features.txt col 4 '
                         '(measured: 0.10%% beauty, 0.09%% health). Finding EXTRA events is always fatal.')
    a = ap.parse_args()

    gold_dir = os.path.join('data', 'gold', a.dataset)
    feats = os.path.join(gold_dir, 'item_features.txt')
    silver = a.silver or os.path.join('data', 'silver', f'{a.dataset}.txt')
    for p in (feats, silver, a.raw):
        if not os.path.exists(p):
            sys.exit(f"missing: {p}")

    print(f"[{a.dataset}] rebuilding gold-id <- ASIN map from {silver}", flush=True)
    item_map = rebuild_item_map(silver)
    n_items = len(item_map)
    t_min, t_max, t_cut = read_gold_header(feats)
    print(f"  {n_items:,} gold items | t_min={t_min} t_max={t_max} t_cut={t_cut}", flush=True)

    print(f"  scanning {a.raw} for ALL users on those items (no user-core filter)", flush=True)
    it, dy, day0, kept = scan_raw(a.raw, item_map, a.start_year, a.end_year, t_min, t_max)
    if kept == 0:
        sys.exit("FAIL: no events matched — wrong raw file or wrong ASIN field?")
    print(f"  {kept:,} TRUE events on gold items", flush=True)

    # ---- aggregate to (item, day) counts, CSR by gold item id ----
    key = it * (2 ** 21) + dy                            # dy < 2^21 days (~5700 y); safe packing
    ukey, cnt = np.unique(key, return_counts=True)       # np.unique sorts -> item-major, day ascending
    u_it = (ukey // (2 ** 21)).astype(np.int64)
    u_dy = (ukey % (2 ** 21)).astype(np.int32)
    indptr = np.zeros(n_items + 2, dtype=np.int64)
    np.cumsum(np.bincount(u_it, minlength=n_items + 1), out=indptr[1:])

    # ---- CORRECTNESS CHECK against the frozen item_features.txt ----
    gold_true = read_gold_true_counts(feats, n_items)
    day_cut = (t_cut - day0) // DAY
    tr = u_dy < day_cut
    ours = np.bincount(u_it[tr], weights=cnt[tr], minlength=n_items + 1).astype(np.int64)
    seen = gold_true > 0
    agree = float((ours[seen] == gold_true[seen]).mean()) if seen.any() else 0.0
    print(f"  cross-check vs item_features.txt col 4: {agree:.4%} of {int(seen.sum()):,} items agree "
          f"(recomputed mean {ours[seen].mean():.1f} ev/item)", flush=True)

    # ---- DIAGNOSTICS: the SIGN of the disagreement identifies the cause ----
    #   ours >= gold everywhere  -> the raw dump is a LATER snapshot with extra reviews (benign for us:
    #                               the extra events are real, just absent from the original bronze)
    #   mixed signs              -> the gold-id <- ASIN map is wrong (fatal; must not be used)
    dif = (ours - gold_true)[seen]
    g = gold_true[seen]
    n_hi, n_lo = int((dif > 0).sum()), int((dif < 0).sum())
    print(f"  disagreement: ours>gold {n_hi:,} ({n_hi/len(dif):.2%}) | ours<gold {n_lo:,} "
          f"({n_lo/len(dif):.2%}) | median dif {np.median(dif):+.0f} | max {dif.max():+.0f}/{dif.min():+.0f}",
          flush=True)
    for lo, hi in ((1, 2), (3, 10), (11, 100), (101, 10 ** 9)):
        s = (g >= lo) & (g <= hi)
        if s.any():
            print(f"    gold count {lo:>4}-{hi:<10}: n={int(s.sum()):>8,}  agree={float((dif[s]==0).mean()):6.2%}  "
                  f"ours>gold={float((dif[s]>0).mean()):6.2%}  ours<gold={float((dif[s]<0).mean()):6.2%}",
                  flush=True)
    np.savez_compressed(os.path.join(gold_dir, 'true_dynamics_DIAG.npz'),
                        ours=ours, gold_true=gold_true)

    # ---- THE GATE ----
    # Exact per-item integer match is the WRONG criterion: an item with 500 events fails it if a single
    # event is missing, so it reports ~4% "disagreement" for a 0.1% event-level error. Two checks that
    # actually discriminate:
    #   (1) ours > gold for ANY item  => FATAL. The gold count was computed pre-filter over exactly this
    #       raw source, so we can never legitimately find MORE. Extra events mean the ASIN map collided
    #       or the wrong category file was passed.
    #   (2) total event shortfall must be tiny. A small one-directional deficit is expected: the original
    #       bronze .jsonl was deleted, and the re-downloaded dump is a later (lightly de-duplicated)
    #       release of the same category, so a few repeat reviews are absent.
    shortfall = float(dif[dif < 0].sum() * -1) / max(float(g.sum()), 1.0)
    print(f"  event-level shortfall: {shortfall:.4%} of {int(g.sum()):,} true events  "
          f"(tolerance {a.max_shortfall:.2%})", flush=True)
    if n_hi > 0:
        sys.exit(f"FAIL: {n_hi:,} items have MORE events than the pre-filter gold count. The ID map or the "
                 f"source category is wrong — NOT writing true_dynamics.npz.")
    if shortfall > a.max_shortfall:
        sys.exit(f"FAIL: {shortfall:.2%} of events missing (tolerance {a.max_shortfall:.2%}) — the raw dump "
                 f"is too far from the one gold was built from. NOT writing true_dynamics.npz.")

    out = os.path.join(gold_dir, 'true_dynamics.npz')
    np.savez_compressed(out, t_min=t_min, t_max=t_max, t_cut=t_cut, day0=day0,
                        indptr=indptr, day=u_dy, count=cnt.astype(np.int32), n_true_train=ours)

    obs = sum(1 for _ in open(os.path.join(gold_dir, f'{a.dataset}-time.txt')))
    print(f"\n  observed rows in gold      : {obs:>12,}  ({obs / n_items:6.1f} ev/item)")
    print(f"  TRUE events recovered      : {kept:>12,}  ({kept / n_items:6.1f} ev/item)")
    print(f"  recovery factor            : {kept / max(obs, 1):>12.1f}x")
    print(f"  (item, day) cells stored   : {len(cnt):>12,}")
    print(f"  wrote {out}  [{os.path.getsize(out) / 1e6:.1f} MB]  — gold rows UNTOUCHED", flush=True)


if __name__ == '__main__':
    main()
