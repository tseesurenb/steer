# FuXi-Linear — related work, NOT a headline baseline

Upstream: https://github.com/USTC-StarTeam/fuxi-linear

**Why not a baseline:** it targets very long sequences (thousands of tokens) and *efficiency* (linear
attention, 10–21× speedups). Our sequences are maxlen 10–200 and our claim is accuracy. A comparison would
be uninformative in both directions.

**Why it still matters:** its *Temporal Retention Channel* pre-empts STEER v1's routing argument — it also
computes temporal attention independently to "prevent crosstalk between temporal and semantic signals".
Must be cited and positioned against in Related Work.

**For an optional run:** use 30m (our longest sequences, maxlen 200) and report it as an
efficiency-regime comparison, not an accuracy claim.
