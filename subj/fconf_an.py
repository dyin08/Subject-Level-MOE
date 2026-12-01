# fconf_q.sh analysis: full-size flat 32-expert MoE against mixed (16 shared + 2 private per subject), label fed to both.
# Per pair: overall gap with standard error over windows, subjects won, and loss on conflicted targets (ids shuffled per
# subject) against all other targets. Seed 0 at CONFLICT=2000 (no checkpoint) is printed from its log for reference.
import json, re, sys, numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
PRE = sys.argv[1] if len(sys.argv) > 1 else "tokloss/fx32_"
def res(tag):
    try: return json.loads(re.search(r"^RESULT \S+ (\{.*\})", open(f"runs/{tag}.log").read(), re.M).group(1))
    except Exception: return None
for tag in ("FX32_flat", "FX32_mixed", "FX32_flat_c2000_s1", "FX32_mixed_c2000_s1", "FX32_flat_c3796_s0", "FX32_mixed_c3796_s0"):
    r = res(tag)
    if r: print(f"{tag:22} loss {r['loss_nat']:.4f}  L1 NMI {r['L1_nmi']}  removal specificity {r['removal_specificity']}  swap {r['swap_other_minus_own']}")
print()
for t, n in (("c2000_s1", 2000), ("c3796_s0", 3796)):
    try: f, m = np.load(f"{PRE}flat_{t}.npz"), np.load(f"{PRE}mixed_{t}.npz")
    except FileNotFoundError: print(t, "missing"); continue
    assert np.array_equal(f["x"], m["x"])
    subj = f["subj"][:, 0].astype(int); lf, lm = f["loss"].astype(np.float64), m["loss"].astype(np.float64)
    tgt = f["x"][:, 1:]; assert tgt.shape == lf.shape  # x holds T + 1 tokens; loss[:, t] is for target x[:, t + 1]
    conf = (tgt >= 300) & (tgt < 300 + n); cf, cm = lf, lm
    d = lf.mean(1) - lm.mean(1); w = sum(lf[subj == k].mean() > lm[subj == k].mean() for k in range(8))
    print(f"CONFLICT {n}, {t}: flat {lf.mean():.4f}, mixed {lm.mean():.4f}; mixed better by {d.mean():+.4f} +/- "
          f"{d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects")
    print(f"  conflicted targets ({conf.mean():.0%} of tokens): flat {cf[conf].mean():.4f}, mixed {cm[conf].mean():.4f}, gap {cf[conf].mean() - cm[conf].mean():+.4f}"
          f" | other targets: flat {cf[~conf].mean():.4f}, mixed {cm[~conf].mean():.4f}, gap {cf[~conf].mean() - cm[~conf].mean():+.4f}")
    print("  flat minus mixed by subject: " + " ".join(f"{S[k][:4]} {lf[subj == k].mean() - lm[subj == k].mean():+.3f}" for k in range(8)))
