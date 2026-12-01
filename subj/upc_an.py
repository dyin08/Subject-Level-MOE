# Phase 23 upcycling rival: the 30,000-step dense general model turned into a per-token MoE 8 (its feed-forward layer copied into all
# 8 experts, fresh router) and trained +60,000 mixed steps, against the subject experts built from the same model. Same 1,024 windows.
import numpy as np, os
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
base = np.load("tokloss/lib_tiny_d384_30k.npz"); subj = base["subj"][:, 0].astype(int)
def gen(n):
    z = np.load(f"tokloss/lib_{n}.npz"); assert np.array_equal(z["x"], base["x"]); return z["loss"].astype(np.float64).mean(1)
def experts(p):
    e = np.zeros(len(subj))
    for k in range(8):
        z = np.load(f"tokloss/lib_{p}{k}_1e-3.npz"); assert np.array_equal(z["x"], base["x"]); e[subj == k] = z["loss"].astype(np.float64).mean(1)[subj == k]
    return e
A = {"dense 384, generalist": gen("cap_gen_1e-3"), "dense 384, 8 subject experts": experts("cap_sub"),
     "MoE 8 from scratch, generalist": min((gen("cap_m8gen_1e-3"), gen("cap_m8gen_3e-4")), key=np.mean),
     "MoE 8, 8 subject experts": experts("cap_m8sub"), "MoE 88, generalist": gen("cap_m88gen_1e-3")}
for lr in ("1e-3", "3e-4"):
    if os.path.exists(f"tokloss/lib_upc_m8gen_{lr}.npz"): A[f"MoE 8 upcycled, lr {lr}"] = gen(f"upc_m8gen_{lr}")
up = [k for k in A if "upcycled" in k]; best = min(up, key=lambda k: A[k].mean()); A["MoE 8 upcycled (best lr)"] = A[best]
T = {"dense": "6.6 / 2.0", "MoE 8": "9.6 / 5.4", "MoE 88": "31 / 30"}
for k, v in A.items():
    print(f"{k:34} {v.mean():.4f}   CPU x1 / GPU x16 us/token {T['MoE 88' if 'MoE 88' in k else 'MoE 8' if 'MoE 8' in k else 'dense']}   "
          + " ".join(f"{S[g][:4]} {v[subj == g].mean():.3f}" for g in range(8)))
for a, b in (("dense 384, 8 subject experts", "MoE 8 upcycled (best lr)"), ("MoE 8, 8 subject experts", "MoE 8 upcycled (best lr)"),
             ("MoE 8 upcycled (best lr)", "dense 384, generalist"), ("MoE 8 upcycled (best lr)", "MoE 8 from scratch, generalist")):
    d = A[b] - A[a]; w = sum(A[b][subj == k].mean() > A[a][subj == k].mean() for k in range(8))
    print(f"{a} vs {b}: first better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects")
