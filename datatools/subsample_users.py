"""Shrink a gold dataset by keeping a random subset of USERS -- without touching item dynamics.

WHY
Steam at full size (39,795 users / 1.80M interactions) costs ~40 min per seed, which makes an
equal-budget HP search plus 10-seed finals for our arms and eight baselines roughly 20 GPU-hours for one
table row. Keeping 20%% of users brings that to ~4h while leaving Steam in the middle of the density
range it was added to fill: 31 events/item, against 3.2 for the Amazon corpora and 207 for 30Music.

THE RULE THIS SCRIPT EXISTS TO RESPECT
Gold columns 4 and 5 (CumulativeCount, Age) and silver's item_features.txt hold the TRUE item dynamics,
measured on the FULL corpus before any user filtering. They must never be recomputed from a filtered
file: doing that on beauty/health discards 80-85%% of an item's real demand, because the interactions
that produced the demand belong to users the filter removed. An item's popularity is a property of the
item, not of whichever users we happened to keep.

So this script does exactly one thing: it DROPS ROWS whose user is not sampled, and copies every
surviving row through BYTE-FOR-BYTE. It never parses, recomputes, or rewrites columns 4-5, and it copies
item_features.txt unchanged. After writing, it re-reads both files and asserts that every surviving row
is identical to its source row -- so a future edit that starts "improving" the counts fails loudly.

Item IDs are NOT remapped. Items left with no interactions simply stop appearing, which keeps the ID
space aligned with item_features.txt; this matches how beauty/health already behave (they carry large
catalogues with many items unseen in training, and the pipeline drops cold items from val/test).

Usage:
    python data/prep/subsample_users.py --src steam --dst steam20 --frac 0.20 --seed 0
"""
import argparse
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='source gold dataset name, e.g. steam')
    ap.add_argument('--dst', required=True, help='destination gold dataset name, e.g. steam20')
    ap.add_argument('--frac', type=float, required=True, help='fraction of users to KEEP')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gold_dir', default=os.path.join('data', 'gold'))
    a = ap.parse_args()

    src_dir = os.path.join(a.gold_dir, a.src)
    dst_dir = os.path.join(a.gold_dir, a.dst)
    src_gold = os.path.join(src_dir, f'{a.src}-time.txt')
    dst_gold = os.path.join(dst_dir, f'{a.dst}-time.txt')
    src_feat = os.path.join(src_dir, 'item_features.txt')
    dst_feat = os.path.join(dst_dir, 'item_features.txt')

    if not os.path.exists(src_gold):
        raise SystemExit(f'missing {src_gold}')
    os.makedirs(dst_dir, exist_ok=True)

    # ---- pass 1: which users exist (order-stable, so the sample is reproducible) ----
    users = []
    seen = set()
    with open(src_gold) as f:
        for line in f:
            u = line.split(' ', 1)[0]
            if u not in seen:
                seen.add(u)
                users.append(u)
    print(f'  source users: {len(users):,}')

    import random
    rng = random.Random(a.seed)
    keep = set(rng.sample(users, int(len(users) * a.frac)))
    print(f'  keeping {len(keep):,} users ({a.frac:.0%}, seed={a.seed})')

    # ---- pass 2: copy surviving lines VERBATIM. No parsing of columns 4-5. ----
    n_in = n_out = 0
    items_out = set()
    with open(src_gold) as fin, open(dst_gold, 'w') as fout:
        for line in fin:
            n_in += 1
            if line.split(' ', 1)[0] in keep:
                fout.write(line)                      # byte-for-byte, dynamics untouched
                n_out += 1
                items_out.add(line.split(' ')[1])
    print(f'  rows {n_in:,} -> {n_out:,} ({n_out/n_in:.1%});  items still present: {len(items_out):,}')

    # ---- item features: copied, never recomputed ----
    shutil.copyfile(src_feat, dst_feat)
    print(f'  item_features.txt copied unchanged ({os.path.getsize(dst_feat):,} bytes)')

    # ---- verification: surviving rows must be IDENTICAL to their source rows ----
    # Compared IN ORDER, not by a (user, item, timestamp) key. The first version of this check used such
    # a key and reported 26,090 "altered" rows on Steam -- which was the check being wrong, not the data:
    # Steam's timestamps are day-granular and the corpus contains 165,352 rows whose (user, item, day)
    # triple is not unique, so a dict keyed that way silently keeps one row per key and every other
    # duplicate compares unequal. Order-based comparison has no such ambiguity, because this script only
    # ever filters lines and never reorders them.
    bad = 0
    with open(src_gold) as fsrc, open(dst_gold) as fdst:
        dst_iter = iter(fdst)
        for line in fsrc:
            if line.split(' ', 1)[0] not in keep:
                continue
            if next(dst_iter, None) != line:
                bad += 1
        if next(dst_iter, None) is not None:
            raise SystemExit('VERIFICATION FAILED: destination has extra rows beyond the source')
    if bad:
        raise SystemExit(f'VERIFICATION FAILED: {bad:,} rows differ from source -- dynamics were altered')
    same_feat = (open(src_feat, 'rb').read() == open(dst_feat, 'rb').read())
    print(f'  VERIFIED: all {n_out:,} rows byte-identical to source; '
          f'item_features identical={same_feat}')
    if not same_feat:
        raise SystemExit('VERIFICATION FAILED: item_features.txt differs from source')
    print(f'  wrote {dst_gold}')


if __name__ == '__main__':
    main()
