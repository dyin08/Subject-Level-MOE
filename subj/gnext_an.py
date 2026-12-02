# gnext_q.sh analysis: flat against all-private subject groups at maximum conflict (CONFLICT=3796), full width, paired per window over
# 1,024 validation windows, +/- s.e. The new pair (branch A or B) with the earlier full-width pairs for reference.
import json, re, numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
print(open("runs/gnext_branch.log").read())
for name, tag, k in (("2L, 32 experts (4/subj), 9,000 steps", "FX32L2", "fx32l2"), ("4L, 32 experts (4/subj), 9,000 steps", "FX32", "fx32"),
                     ("2L, 88 experts (11/subj), 9,000 steps", "FX88L2", "fx88l2"),
                     ("4L, 88 experts (11/subj), 9,000 steps [A]", "FX88", "fx88"),
                     ("2L, 32 experts (4/subj), 27,000 steps [B]", "FX32L2x3", "fx32l2x3")):
    for s in (0, 1):
        try: f, g = np.load(f"tokloss/{k}_flat_c3796_s{s}.npz"), np.load(f"tokloss/{k}_groups_c3796_s{s}.npz")
        except FileNotFoundError: continue
        assert np.array_equal(f["x"], g["x"])
        subj = f["subj"][:, 0].astype(int); lf, lg = f["loss"].astype(np.float64), g["loss"].astype(np.float64)
        conf = f["x"][:, 1:] >= 300  # loss[:, t] is for target x[:, t + 1]
        d = lf.mean(1) - lg.mean(1); w = sum(lf[subj == j].mean() > lg[subj == j].mean() for j in range(8))
        print(f"{name}, seed {s}: groups better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f} on {w}/8 subjects "
              f"(flat {lf.mean():.4f}, groups {lg.mean():.4f}); conflicted {lf[conf].mean() - lg[conf].mean():+.4f}, other {lf[~conf].mean() - lg[~conf].mean():+.4f}")
        for t in (f"{tag}_flat_c3796_s{s}", f"{tag}_groups_c3796_s{s}"):
            try:
                r = json.loads(re.search(r"^RESULT \S+ (\{.*\})", open(f"runs/{t}.log").read(), re.M).group(1))
                print(f"    {t:26} loss_nat {r['loss_nat']}  L1 NMI {r['L1_nmi']}  removal specificity {r['removal_specificity']}  swap {r['swap_other_minus_own']}")
            except Exception: pass
