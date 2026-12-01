# Phase 23 rival check: subject experts versus per-token MoE given the same extra training, same 1,024 validation windows.
import numpy as np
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
     "MoE 8, generalist lr 1e-3": gen("cap_m8gen_1e-3"), "MoE 8, generalist lr 3e-4": gen("cap_m8gen_3e-4"),
     "MoE 88, generalist lr 1e-3": gen("cap_m88gen_1e-3"), "MoE 8, 8 subject experts": experts("cap_m8sub")}
T = {"dense": "6.6 / 4.3 / 12 / 2.0", "MoE 8": "9.6 / 4.9 / 56 / 5.4", "MoE 88": "31 / 8.5 / 62 / 30"}
for k, v in A.items(): print(f"{k:32} {v.mean():.4f}   time {T['MoE 88' if 'MoE 88' in k else 'MoE 8' if 'MoE 8' in k else 'dense']} (CPU x1 / x16, GPU x1 / x16, us/token)")
m8 = min(("MoE 8, generalist lr 1e-3", "MoE 8, generalist lr 3e-4"), key=lambda k: A[k].mean())
for a, b in (("dense 384, 8 subject experts", m8), ("dense 384, 8 subject experts", "MoE 88, generalist lr 1e-3"),
             ("MoE 8, 8 subject experts", m8), ("MoE 8, 8 subject experts", "MoE 88, generalist lr 1e-3")):
    d = A[b] - A[a]; w = sum(A[b][subj == k].mean() > A[a][subj == k].mean() for k in range(8))
    print(f"{a} vs {b}: first better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {w} of 8 subjects")
