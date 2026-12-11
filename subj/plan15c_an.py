# plan 15c (plan.md, registered 12-11 11:02): domain vocabulary at equal disk. MoE-8 copies against MoE 88, existing scores.
# A target is subject-specific for subject k if it is at least twice as frequent in k's training text as in the pool of the 8 subjects
# (add-one counts), shared if between half and twice, rare in k if under half. Gap = MoE 88 loss - copy loss (+ = copies better),
# averaged per subject, then over subjects; +/- s.e. over windows of the per-window mean gap on that set.
import numpy as np
def ratio(dd, S):
    c = np.stack([np.bincount(np.load(f"{dd}/{s}_train.npy"), minlength=4096).astype(float) for s in S]) + 1
    p = c / c.sum(1, keepdims=True); return p / p.mean(0)[None]
def run(name, dd, S, copies, moe88):
    R = ratio(dd, S); z = lambda n: np.load(f"tokloss/{n}.npz")
    g = z(moe88); y = g["x"][:, 1:]; sub = g["subj"][:, 0].astype(int); G = g["loss"].astype(float)
    E = np.full_like(G, np.nan)
    for k in range(8):
        e = z(copies.format(k=k)); assert np.array_equal(e["x"], g["x"]); E[sub == k] = e["loss"].astype(float)[sub == k]
    D = G - E; r = R[sub[:, None], y]
    sets = {"specific (x2 or more)": r >= 2, "shared": (r >= 0.5) & (r < 2), "rare in subject (under x0.5)": r < 0.5}
    print(f"{name}: all targets {np.mean([D[sub == k].mean() for k in range(8)]):+.4f}")
    for lab, m in sets.items():
        per = [D[sub == k][m[sub == k]].mean() for k in range(8)]
        w = np.array([D[i][m[i]].mean() for i in range(len(D)) if m[i].any()])
        print(f"  {lab:28s} share of targets {m.mean():5.1%} | gap {np.mean(per):+.4f} ± {w.std(ddof=1) / np.sqrt(len(w)):.4f} | subjects won {sum(v > 0 for v in per)}/8"
              f" | by subject " + " ".join(f"{v:+.3f}" for v in per))
SE = "math,physics,biology,chemistry,cs,law,history,cooking".split(","); WK = "en,fr,es,de,it,pt,nl,sv".split(",")
run("Stack Exchange seed 0", "data", SE, "lib_cap_m8sub{k}_1e-3", "lib_cap_m88gen_1e-3")
run("Stack Exchange seed 1", "data", SE, "lib_cap_m8sub{k}_s1", "lib_cap_m88gen_s1")
run("Wikipedia seed 0", "data_wiki", WK, "p9w_sub{k}", "p13w_m88gen_s0")
run("Wikipedia seed 1", "data_wiki", WK, "p12w_sub{k}", "p13w_m88gen_s1")
