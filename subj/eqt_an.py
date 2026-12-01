# Equal training time: MoE-8 subject experts given the 88-expert MoE's training time (eqt_q.sh) against that MoE (same storage, 18M).
import numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
base = np.load("tokloss/lib_tiny_d384_30k.npz"); subj = base["subj"][:, 0].astype(int)
def gen(n):
    z = np.load(f"tokloss/lib_{n}.npz"); assert np.array_equal(z["x"], base["x"]); return z["loss"].astype(np.float64).mean(1)
def experts(p, suf=""):
    e = np.zeros(len(subj))
    for k in range(8): e[subj == k] = gen(f"{p}{k}{suf}")[subj == k]
    return e
print(open("runs/eqt_budget.log").read())
A = {"MoE 88, 90,000 steps": gen("cap_m88gen_1e-3"), "MoE 8, 90,000 steps": gen("cap_m8gen_1e-3"),
     "MoE-8 subject experts, 7,500 steps each (equal steps)": experts("cap_m8sub", "_1e-3")}
A["MoE-8 subject experts, equal training time"] = experts("eqt_m8sub")
for k, v in A.items(): print(f"{k:56} {v.mean():.4f}   " + " ".join(f"{S[g][:4]} {v[subj == g].mean():.3f}" for g in range(8)))
for a, b in (("MoE-8 subject experts, equal training time", "MoE 88, 90,000 steps"),
             ("MoE-8 subject experts, equal training time", "MoE-8 subject experts, 7,500 steps each (equal steps)")):
    d = A[b] - A[a]; w = sum(A[b][subj == k].mean() > A[a][subj == k].mean() for k in range(8))
    print(f"{a} vs {b}: first better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects")
