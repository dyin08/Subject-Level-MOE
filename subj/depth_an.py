# bdepth_q.sh (2): depth at full width. Flat 32-expert MoE against all-private subject groups (4 per subject), CONFLICT=3796, seed 0,
# with 2 layers (new) and 4 layers (grpmax_an.py) for reference. Paired per window over 1,024 validation windows, +/- s.e.
import json, re, numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
for tag in ("FX32L2_flat_c3796_s0", "FX32L2_groups_c3796_s0", "FX32_flat_c3796_s0", "FX32_groups_c3796_s0"):
    try:
        r = json.loads(re.search(r"^RESULT \S+ (\{.*\})", open(f"runs/{tag}.log").read(), re.M).group(1))
        print(f"{tag:24} loss {r['loss_nat']:.4f}  L1 NMI {r['L1_nmi']}  removal specificity {r['removal_specificity']}  swap {r['swap_other_minus_own']}")
    except Exception: print(tag, "no result")
print()
for name, pre in (("2 layers", "tokloss/fx32l2_"), ("4 layers", "tokloss/fx32_")):
    try: f, g = np.load(f"{pre}flat_c3796_s0.npz"), np.load(f"{pre}groups_c3796_s0.npz")
    except FileNotFoundError: print(name, "missing"); continue
    assert np.array_equal(f["x"], g["x"])
    subj = f["subj"][:, 0].astype(int); lf, lg = f["loss"].astype(np.float64), g["loss"].astype(np.float64)
    tgt = f["x"][:, 1:]; assert tgt.shape == lf.shape; conf = tgt >= 300  # loss[:, t] is for target x[:, t + 1]
    d = lf.mean(1) - lg.mean(1); w = sum(lf[subj == k].mean() > lg[subj == k].mean() for k in range(8))
    print(f"{name}: groups better than flat by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects "
          f"(flat {lf.mean():.4f}, groups {lg.mean():.4f})")
    print(f"  conflicted targets ({conf.mean():.0%}): {lf[conf].mean() - lg[conf].mean():+.4f} | other targets: {lf[~conf].mean() - lg[~conf].mean():+.4f}")
    print("  by subject: " + " ".join(f"{S[k][:4]} {lf[subj == k].mean() - lg[subj == k].mean():+.3f}" for k in range(8)))
