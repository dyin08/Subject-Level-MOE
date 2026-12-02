# gcount_q.sh analysis: flat against all-private subject groups at maximum conflict, by experts per subject (4 or 11) and model size.
# Paired per window over 1,024 validation windows, +/- s.e. Old cells for reference: tiny 88 (CEILT_*, loss_nat only, 3 seeds) and
# full-width 2-layer 32 (FX32L2_*).
import json, re, numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
def res(tag):
    try: return json.loads(re.search(r"^RESULT \S+ (\{.*\})", open(f"runs/{tag}.log").read(), re.M).group(1))
    except Exception: return None
print("loss_nat (flat, groups, groups better by):")
for name, f, g in (("tiny, 88 experts (11/subj), seed 0", "CEILT_flat", "CEILT_grp"),
                   ("tiny, 32 experts (4/subj), seed 0 [new]", "CEILT32_flat_s0", "CEILT32_grp_s0"),
                   ("full 2L, 32 experts (4/subj), seed 0", "FX32L2_flat_c3796_s0", "FX32L2_groups_c3796_s0"),
                   ("full 2L, 88 experts (11/subj), seed 0 [new]", "FX88L2_flat_c3796_s0", "FX88L2_groups_c3796_s0"),
                   ("full 2L, 88 experts (11/subj), seed 1 [new]", "FX88L2_flat_c3796_s1", "FX88L2_groups_c3796_s1")):
    a, b = res(f), res(g)
    if a and b: print(f"  {name:44} {a['loss_nat']:.4f}  {b['loss_nat']:.4f}  {a['loss_nat'] - b['loss_nat']:+.4f}   L1 NMI {a['L1_nmi']} / {b['L1_nmi']}")
    else: print(f"  {name:44} not run")
print()
for name, ff, gf in (("tiny, 32 experts", "ceilt32_flat_s0", "ceilt32_grp_s0"),
                     ("full 2L, 32 experts", "fx32l2_flat_c3796_s0", "fx32l2_groups_c3796_s0"),
                     ("full 2L, 88 experts, seed 0", "fx88l2_flat_c3796_s0", "fx88l2_groups_c3796_s0"),
                     ("full 2L, 88 experts, seed 1", "fx88l2_flat_c3796_s1", "fx88l2_groups_c3796_s1")):
    try: f, g = np.load(f"tokloss/{ff}.npz"), np.load(f"tokloss/{gf}.npz")
    except FileNotFoundError: print(name, "missing"); continue
    assert np.array_equal(f["x"], g["x"])
    subj = f["subj"][:, 0].astype(int); lf, lg = f["loss"].astype(np.float64), g["loss"].astype(np.float64)
    tgt = f["x"][:, 1:]; assert tgt.shape == lf.shape; conf = tgt >= 300  # loss[:, t] is for target x[:, t + 1]
    d = lf.mean(1) - lg.mean(1); w = sum(lf[subj == k].mean() > lg[subj == k].mean() for k in range(8))
    print(f"{name}: groups better than flat by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects "
          f"(flat {lf.mean():.4f}, groups {lg.mean():.4f})")
    print(f"  conflicted targets ({conf.mean():.0%}): {lf[conf].mean() - lg[conf].mean():+.4f} | other targets: {lf[~conf].mean() - lg[~conf].mean():+.4f}")
    print("  by subject: " + " ".join(f"{S[k][:4]} {lf[subj == k].mean() - lg[subj == k].mean():+.3f}" for k in range(8)))
