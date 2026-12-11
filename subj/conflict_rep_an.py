# conflict_rep_an.py [folder]: the conflict-data table (../REPLICATION_conflict.md) from per-token validation losses.
# Default folder: tokloss (my saved runs). After conflict_rep.sh: python3 conflict_rep_an.py rep/tokloss
# Per seed: the three arms on the same 1,024 validation windows (128 per subject, 256 targets each). Gaps are paired per window,
# +/- s.e. over windows; + = walls + shared expert better. "new" = targets not yet seen in the window, "repeated" = already seen.
# Across seeds: mean, s.d., t on (seeds - 1) degrees of freedom, two-sided p, 95% interval.
import os, sys, numpy as np
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else "tokloss"
SUBJ = "math physics biology chemistry cs law history cooking".split()
ARMS = (("plain", "fx32l2_flat_c3796_s{}"), ("shared", "fx32l2sh_flat_c3796_s{}"), ("walls", "fx32l2sh_groups_c3796_s{}"),
        ("top2", "fx33l2k2_flat_c3796_s{}"))  # top2: 33 experts, top-2 routing, no shared expert (TOPK=2); optional
RIVALS = (("plain", "walls + shared expert vs plain per-token MoE"), ("shared", "walls + shared expert vs per-token MoE + shared expert"),
          ("top2", "walls + shared expert vs top-2 per-token MoE, 33 experts"))

def seen_mask(x):  # [N, T] True where the target already appeared earlier in its window
    m = np.zeros((x.shape[0], x.shape[1] - 1), bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(x.shape[1] - 1): m[i, t] = x[i, t + 1] in s; s.add(x[i, t + 1])
    return m

def part(d, m):  # mean and s.e. over windows of the per-window mean gap on the masked targets
    w = np.array([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()]); return w.mean(), w.std(ddof=1) / np.sqrt(len(w))

rows = {k: [] for k, _ in RIVALS}; bysubj = {k: [] for k, _ in RIVALS}; SEEN = None
for s in range(10):
    f = {k: os.path.join(D, n.format(s) + ".npz") for k, n in ARMS}
    if not all(os.path.exists(f[k]) for k in ("plain", "shared", "walls")): continue
    z = {k: np.load(p) for k, p in f.items() if os.path.exists(p)}; x = z["plain"]["x"]; subj = z["plain"]["subj"][:, 0].astype(int)
    assert all(np.array_equal(x, z[k]["x"]) for k in z), "arms were scored on different windows"
    if SEEN is None or SEEN.shape != (x.shape[0], x.shape[1] - 1): SEEN = seen_mask(x)
    L = {k: z[k]["loss"].astype(float) for k in z}
    print(f"seed {s}: {x.shape[0]} windows x {x.shape[1] - 1} targets | loss: plain {L['plain'].mean():.4f}, "
          f"per-token + shared {L['shared'].mean():.4f}, walls + shared {L['walls'].mean():.4f}"
          + (f", top-2 {L['top2'].mean():.4f}" if "top2" in L else ""))
    for k, name in RIVALS:
        if k not in L: continue
        d = L[k] - L["walls"]; (a, ae), (n, ne), (r, re_) = part(d, np.ones_like(SEEN)), part(d, ~SEEN), part(d, SEEN)
        g = np.array([d[subj == j].mean() for j in range(len(SUBJ))]); won = int((g > 0).sum())
        print(f"  {name:54} {a:+.4f} ± {ae:.4f} ({won}/{len(SUBJ)} subjects) | new {n:+.4f} ± {ne:.4f} | repeated {r:+.4f} ± {re_:.4f}")
        rows[k].append((a, n, r, won)); bysubj[k].append(g)
print()
for k, name in RIVALS:
    v = np.array(rows[k]); n = len(v)
    if n == 0: continue
    m = v[:, 0].mean(); line = f"{n} seeds, {name}: mean {m:+.4f} | new {v[:, 1].mean():+.4f} | repeated {v[:, 2].mean():+.4f} | subjects won {int(v[:, 3].sum())}/{n * len(SUBJ)}"
    if n > 1:
        sd = v[:, 0].std(ddof=1); se = sd / np.sqrt(n); t = m / se; h = stats.t.ppf(0.975, n - 1) * se
        line += f"\n    seed s.d. {sd:.4f}, t = {t:.2f} on {n - 1} df, p = {2 * stats.t.sf(abs(t), n - 1):.3f}, 95% interval {m - h:+.4f} to {m + h:+.4f}"
    print(line)
    print("    by subject (mean over seeds): " + ", ".join(f"{a} {b:+.3f}" for a, b in zip(SUBJ, np.mean(bysubj[k], 0))))
