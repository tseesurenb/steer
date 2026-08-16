"""Re-prepare Amazon-2023 categories at SEVERAL user-core levels — the k-core ablation (claim C13).

WHY (STEER_V2_FINDINGS C13 / H4): our beauty/health gold was built with user-core-20, which removed ~92% of
every item's events (beauty: 763,955 items @ TRUE 41.2 ev/item -> 182,572 @ observed 3.4). Our headline
negative ("candidate-side temporal fails in sparse e-commerce") may therefore be an artifact of OUR OWN
preprocessing rather than a property of e-commerce. This script rebuilds the SAME categories at
user_core in {0, 5, 10, 20} so we can measure the candidate-side gain as a function of preprocessing severity.

Follows the project's preprocessing principles EXACTLY (data/preprocessing.md):
  1. time filter (optional)                       - normal observation-window selection
  2. sort by timestamp, train cutoff = t_min + 0.90*(t_max - t_min)
  3. compute item dynamics from the TRAIN portion BEFORE any user filtering   <-- CRUCIAL
  4. apply the user-core filter (does NOT recompute item stats)
  5. write gold: `UserID ItemID Timestamp CumulativeCount Age` + item_features.txt

Note: Amazon-2023 timestamps are in MILLISECONDS; we convert to seconds to match the existing gold format.

Usage:
  python data/prep/reprep_amazon2023.py --infile data/bronze/aws-health-2023/Health_and_Personal_Care.jsonl.gz \
      --name health2023 --cores 0 5 10 20 --start_year 2020 --end_year 2022
"""
import os, sys, json, gzip, argparse
from collections import defaultdict
from datetime import datetime

TRAIN_RATIO = 0.90


def load(infile, start_year, end_year):
    """Read (user, item, ts_seconds); keep rows inside the year window."""
    rows = []
    op = gzip.open if infile.endswith('.gz') else open
    with op(infile, 'rt') as f:
        for n, line in enumerate(f):
            try:
                d = json.loads(line)
            except Exception:
                continue
            u = d.get('user_id'); i = d.get('parent_asin') or d.get('asin'); t = d.get('timestamp')
            if not u or not i or not t:
                continue
            t = int(t) // 1000 if int(t) > 10**11 else int(t)      # ms -> s
            if start_year:
                y = datetime.fromtimestamp(t).year
                if not (start_year <= y <= end_year):
                    continue
            rows.append((u, i, t))
            if n and n % 2_000_000 == 0:
                print(f"    ...read {n:,} lines, kept {len(rows):,}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--infile', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--cores', type=int, nargs='+', default=[0, 5, 10, 20])
    ap.add_argument('--start_year', type=int, default=2020); ap.add_argument('--end_year', type=int, default=2022)
    ap.add_argument('--outroot', default='data/gold')
    ap.add_argument('--causal_filter', action='store_true',
                    help='count ONLY train-period interactions when applying the user-core filter '
                         '(removes selection leakage; the original pipeline counted all data)')
    a = ap.parse_args()

    print(f"[{a.name}] reading {a.infile} ({a.start_year}-{a.end_year})", flush=True)
    rows = load(a.infile, a.start_year, a.end_year)
    rows.sort(key=lambda r: r[2])
    if not rows:
        print("  no rows after year filter — aborting"); return
    t_min, t_max = rows[0][2], rows[-1][2]
    t_cut = t_min + int((t_max - t_min) * TRAIN_RATIO)
    print(f"  {len(rows):,} interactions | {len(set(r[0] for r in rows)):,} users | "
          f"{len(set(r[1] for r in rows)):,} items | span {(t_max-t_min)/86400:.0f}d | cutoff@90%", flush=True)

    # ---- STEP 3 (CRUCIAL): item dynamics from the TRAIN portion, BEFORE any user filtering ----
    first_ts, last_ts, cum = {}, {}, defaultdict(int)
    running = defaultdict(int); percum = []
    for u, i, t in rows:
        if t < t_cut:
            if i not in first_ts: first_ts[i] = t
            last_ts[i] = t
            running[i] += 1
        percum.append(running[i])            # TRUE cumulative count at this interaction (0 if unseen in train)
    for i, c in running.items(): cum[i] = c
    print(f"  TRUE item dynamics computed on {sum(1 for r in rows if r[2] < t_cut):,} train interactions "
          f"over {len(first_ts):,} items (mean {sum(cum.values())/max(len(cum),1):.1f} ev/item)", flush=True)

    # ⚠️ CAUSALITY OF THE USER FILTER
    # The original pipeline counted interactions over ALL data (train+val+test), so whether a user was
    # kept depended on activity AFTER the training cutoff. Measured selection leakage: 24.7% of Beauty
    # users and 25.8% of Health users were retained BECAUSE of val/test-period activity. That biases the
    # evaluation toward users who happened to stay active -- i.e. the easiest users.
    # --causal_filter counts ONLY train-period interactions (t < t_cut), which is the correct behaviour.
    ucount = defaultdict(int)
    for u, _, t in rows:
        if (not a.causal_filter) or t < t_cut:
            ucount[u] += 1

    for K in a.cores:
        keep_u = {u for u, c in ucount.items() if c >= K} if K > 0 else set(ucount)
        sub = [(u, i, t, pc) for (u, i, t), pc in zip(rows, percum) if u in keep_u]
        if not sub:
            print(f"  core-{K}: empty, skipped"); continue
        uid, iid = {}, {}
        for u, i, _, _ in sub:
            if u not in uid: uid[u] = len(uid) + 1
            if i not in iid: iid[i] = len(iid) + 1
        name = f"{a.name}_core{K}" + ("_causal" if a.causal_filter else "_leaky")
        d = os.path.join(a.outroot, name); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{name}-time.txt"), 'w') as f:
            for u, i, t, pc in sub:
                age = (t - first_ts[i]) if i in first_ts and first_ts[i] <= t else 0
                f.write(f"{uid[u]} {iid[i]} {t} {pc} {age}\n")
        with open(os.path.join(d, 'item_features.txt'), 'w') as f:
            f.write(f"{t_min} {t_max} {t_cut}\n")
            for i, ni in iid.items():
                f.write(f"{ni} {first_ts.get(i, 0)} {last_ts.get(i, 0)} {cum.get(i, 0)}\n")
        obs = len(sub) / len(iid)
        true_mean = sum(cum.get(i, 0) for i in iid) / len(iid)
        print(f"  core-{K:<3}{'[causal]' if a.causal_filter else '[leaky] '}: {len(uid):>7,} users  {len(iid):>7,} items  {len(sub):>9,} events  "
              f"-> observed {obs:5.1f} ev/item | TRUE {true_mean:6.1f} | ratio {obs/max(true_mean,1e-9):.2f}  -> {d}",
              flush=True)


if __name__ == '__main__':
    main()
