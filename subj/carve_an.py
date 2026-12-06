# plan5 analysis: carved-and-retrained MoE 88 against the MoE-8 subject experts at equal resident memory and equal total steps.
# Same 1,024 validation windows, told the subject; paired per window, +/- s.e.; + = first better.
import os, numpy as np
base = np.load("tokloss/lib_tiny_d384_30k.npz"); subj = base["subj"][:, 0].astype(int)
def load(n):
    z = np.load(f"tokloss/{n}.npz"); assert np.array_equal(z["x"], base["x"]); return z["loss"].astype(np.float64).mean(1)
def experts(p):
    e = np.full(len(subj), np.nan)
    for k in range(8):
        if os.path.exists(f"tokloss/lib_{p}{k}_1e-3.npz"): e[subj == k] = load(f"lib_{p}{k}_1e-3")[subj == k]
    return e
A = {"carved MoE 88 (30k) + 7,500 own-subject steps": experts("carve_sub"),
     "MoE-8 subject experts (MoE 8 30k + 7,500)": experts("cap_m8sub"),
     "MoE 88 generalist (90k)": load("lib_cap_m88gen_1e-3"),
     "MoE 8 generalist (90k)": load("lib_cap_m8gen_1e-3")}
if os.path.exists("tokloss/carve30k_k8_noft.npz"): A["carved MoE 88 (30k), no retraining"] = load("carve30k_k8_noft")
print("Equal resident memory (8 experts per layer) and equal total steps (90,000), tiny model, real Stack Exchange text")
print("prediction (12-05): carved + retrained 3.44 (3.40-3.48), within 0.03 of the MoE-8 subject experts (3.423);")
print("falsifier for the memory claim: carved beats the MoE-8 subject experts by more than 0.03\n")
for k, v in A.items(): print(f"  {k:50} {np.nanmean(v):.4f}  ({(~np.isnan(v)).sum()} windows)")
c = A["carved MoE 88 (30k) + 7,500 own-subject steps"]; ok = ~np.isnan(c)
print()
for k in list(A)[1:4]:
    d = A[k][ok] - c[ok]; won = sum(d[subj[ok] == s].mean() > 0 for s in np.unique(subj[ok]))
    print(f"  carved vs {k:44} carved better by {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} on {won} of {len(np.unique(subj[ok]))} subjects")
if os.path.exists("tokloss/capchk_m8sub0.npz"):
    m = subj == 0; a, b = load("capchk_m8sub0")[m], A["MoE-8 subject experts (MoE 8 30k + 7,500)"][m]
    print(f"\n  code-drift check, subject 0: retrained today {a.mean():.4f} against CAP_m8sub0 {b.mean():.4f} (difference {a.mean() - b.mean():+.4f}; check: within 0.01)")
