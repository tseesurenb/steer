#!/usr/bin/env python3
"""
Bronze -> Silver for the Steam review dump (Kang & McAuley, the dataset the original SASRec used).

Input:  bronze/steam/steam_reviews.json.gz
Output: silver/steam.txt, silver/steam_item_features.txt

WHY THIS DATASET
Our four corpora split into two regimes with nothing between them: 30Music at 207 events/item and the
Amazon catalogues at ~3. Every claim that depends on density therefore rests on a single dense dataset.
Steam is a second dense one, from a different domain, and it is what the original SASRec paper used --
so it is hard to object to in a SASRec-family comparison.

TWO THINGS THAT DIFFER FROM THE OTHER CORPORA, BOTH WORTH STATING IN THE PAPER
  * The dump is PYTHON-REPR, not JSON (u'key': u'value'), so json.loads fails on every line;
    ast.literal_eval is required.
  * Timestamps are DAY granularity ('2017-12-17'). Interactions within a day are tied, so the
    chronological split cannot order them. We break ties by file order, which is the order the crawl
    produced -- stable and reproducible, but not a true within-day ordering.
  * Steam USERNAMES CONTAIN SPACES ("Chaos Syren"), which silently corrupts a space-separated silver
    file: the downstream parser reads the second word of a username as the item id. Users are therefore
    mapped to integer ids here rather than written verbatim.

Output format matches every other silver file:
    steam.txt                 UserID ItemID Timestamp CumulativeCount
    steam_item_features.txt   line 1: T_min T_max T_cutoff
                              line 2+: ItemID FirstTimestamp LastTimestamp NumInteractions

Item dynamics are computed from the TRAIN window and BEFORE the user-core filter, so that an item's
history is not thinned by removing light users (the k-core artefact) -- same convention as
to_silver_aws_beauty.py.

Usage:
    python data/prep/to_silver_steam.py --user_core 20
"""
import argparse
import ast
import gzip
import os
import time
from collections import defaultdict

TRAIN_RATIO = 0.90


def save_item_features(features, t_min, t_max, t_cutoff, path):
    with open(path, 'w') as f:
        f.write(f"{t_min} {t_max} {t_cutoff}\n")
        for item_id in sorted(features):
            a, b, c = features[item_id]
            f.write(f"{item_id} {a} {b} {c}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--user_core', type=int, default=20)
    ap.add_argument('--bronze', default=os.path.join('bronze', 'steam', 'steam_reviews.json.gz'))
    a = ap.parse_args()

    silver_dir = 'silver'
    os.makedirs(silver_dir, exist_ok=True)
    out_path = os.path.join(silver_dir, 'steam.txt')
    feat_path = os.path.join(silver_dir, 'steam_item_features.txt')

    if not os.path.exists(a.bronze):
        raise FileNotFoundError(a.bronze)

    print(f"Config: {a.user_core}-core user filter, {TRAIN_RATIO:.0%} train")
    print(f"Reading {a.bronze}")

    # ---- Pass 1: parse (python-repr, gzipped) ----
    data, bad, n = [], 0, 0
    with gzip.open(a.bronze, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            n += 1
            try:
                d = ast.literal_eval(line)
            except Exception:
                bad += 1
                continue
            u, i, ds = d.get('username'), d.get('product_id'), d.get('date')
            if not (u and i and ds):
                continue
            try:
                ts = int(time.mktime(time.strptime(ds, '%Y-%m-%d')))
            except Exception:
                continue
            data.append((u, str(i).replace(' ', '_'), ts))
            if n % 2_000_000 == 0:
                print(f"  {n//1_000_000}M lines, {len(data):,} kept")
    print(f"  parsed {len(data):,} interactions ({bad:,} unparseable lines)")
    if not data:
        raise SystemExit("nothing parsed -- is the download complete?")

    # ---- Pass 2: chronological order ----
    # stable sort: within-day ties keep file order (see docstring)
    data.sort(key=lambda r: r[2])

    # ---- Pass 2b: DEDUPLICATE, keeping each (user, item)'s EARLIEST interaction ----
    # Same rule and same ORDER as to_silver_30m.py: repeats are dropped BEFORE the train cutoff and
    # BEFORE item dynamics are computed, so an item's demand counts distinct adopters rather than repeat
    # events. Steam needs it as much as 30Music did -- 12.9%% of rows repeat a (user, item) pair and
    # 9.2%% repeat the same (user, item, day), which under day-granular timestamps is a dump artifact
    # rather than real repeat consumption.
    #
    # ONE DELIBERATE DIFFERENCE FROM 30M: 30m dedups in FILE order and sorts afterwards, which is only
    # equivalent to "earliest" because its input file is already chronological. Steam's dump is in CRAWL
    # order, so deduping before sorting would keep whichever row the crawler happened to emit first and
    # could discard the genuinely earlier interaction -- silently corrupting first-seen times in a
    # dataset whose whole purpose here is temporal. Sorting first makes "first" mean earliest in time,
    # which is what 30m's rule means on its own data.
    #
    # Order also matters against the dynamics: deduping AFTER computing them would leave the two corpora
    # on different conventions and inflate Steam's item counts by ~13%% relative to 30Music.
    seen_pairs = set()
    deduped, repeats = [], 0
    for u, i, ts in data:
        key = (u, i)
        if key in seen_pairs:
            repeats += 1
            continue
        seen_pairs.add(key)
        deduped.append((u, i, ts))
    print(f"  dedup: removed {repeats:,} repeats ({repeats / len(data):.1%}), "
          f"kept {len(deduped):,} first interactions")
    data = deduped
    all_ts = [t for _, _, t in data]
    t_min, t_max = min(all_ts), max(all_ts)
    t_cut = t_min + int((t_max - t_min) * TRAIN_RATIO)
    n_train = sum(1 for _, _, t in data if t < t_cut)
    print(f"  span {t_min}..{t_max}  cutoff {t_cut}  train {n_train:,} ({n_train/len(data):.1%})")

    # ---- Pass 3: item dynamics from TRAIN only, BEFORE the user filter ----
    cum, first, last = defaultdict(int), {}, {}
    rows = []
    for u, i, t in data:
        if t < t_cut:
            first.setdefault(i, t)
            last[i] = t
            cum[i] += 1
        rows.append((u, i, t, cum[i]))
    feats = {i: (first[i], last[i], cum[i]) for i in first}
    print(f"  items seen in train: {len(feats):,}")
    save_item_features(feats, t_min, t_max, t_cut, feat_path)

    # ---- Pass 4: user-core filter ----
    uc = defaultdict(int)
    for r in rows:
        uc[r[0]] += 1
    keep = {u for u, c in uc.items() if c >= a.user_core}
    rows = [r for r in rows if r[0] in keep]
    print(f"  after >={a.user_core}/user: users={len(keep):,}  interactions={len(rows):,}  "
          f"items={len({r[1] for r in rows}):,}")

    # usernames contain spaces -> map to integer ids so the columns stay parseable
    uid = {}
    with open(out_path, 'w') as f:
        for u, i, t, c in rows:
            n_u = uid.setdefault(u, len(uid) + 1)
            f.write(f"{n_u} {i} {t} {c}\n")
    print(f"  mapped {len(uid):,} usernames to integer ids (they contain spaces)")
    print(f"  wrote {out_path}")


if __name__ == '__main__':
    main()
