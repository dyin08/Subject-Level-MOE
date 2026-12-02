# grpmax_q.sh analysis: all-private subject groups (4 per subject) against the flat 32-expert MoE and the mixed walls (16 shared + 2
# private per subject), full size, CONFLICT=3796, seed 0, label fed to all. Paired per window over 1,024 validation windows, +/- s.e.
import json, re, sys, numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
PRE = sys.argv[1] if len(sys.argv) > 1 else "tokloss/fx32_"
for tag in ("FX32_flat_c3796_s0", "FX32_mixed_c3796_s0", "FX32_groups_c3796_s0"):
    try:
        r = json.loads(re.search(r"^RESULT \S+ (\{.*\})", open(f"runs/{tag}.log").read(), re.M).group(1))
        print(f"{tag:22} loss {r['loss_nat']:.4f}  L1 NMI {r['L1_nmi']}  removal specificity {r['removal_specificity']}  swap {r['swap_other_minus_own']}")
    except Exception: print(tag, "no result")
print()
L = {k: np.load(f"{PRE}{k}_c3796_s0.npz") for k in ("flat", "mixed", "groups")}
x = L["flat"]["x"]; assert all(np.array_equal(x, v["x"]) for v in L.values())
subj = L["flat"]["subj"][:, 0].astype(int); tgt = x[:, 1:]; conf = (tgt >= 300)  # loss[:, t] is for target x[:, t + 1]
for a, b in (("flat", "groups"), ("mixed", "groups"), ("flat", "mixed")):
    la, lb = L[a]["loss"].astype(np.float64), L[b]["loss"].astype(np.float64); assert la.shape == tgt.shape
    d = la.mean(1) - lb.mean(1); w = sum(la[subj == k].mean() > lb[subj == k].mean() for k in range(8))
    print(f"{b} better than {a} by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects "
          f"({a} {la.mean():.4f}, {b} {lb.mean():.4f})")
    print(f"  conflicted targets ({conf.mean():.0%}): {la[conf].mean() - lb[conf].mean():+.4f} | other targets: {la[~conf].mean() - lb[~conf].mean():+.4f}")
    print("  by subject: " + " ".join(f"{S[k][:4]} {la[subj == k].mean() - lb[subj == k].mean():+.3f}" for k in range(8)))
