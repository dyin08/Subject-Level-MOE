# plan6 analysis: the main real-text claims on seed 0 (existing files) and seed 1 (plan6_q.sh). Same 1,024 windows, told the subject;
# paired per window within a seed, +/- s.e.; + = subject experts better.
import os, numpy as np
base = np.load("tokloss/lib_tiny_d384_30k.npz"); subj = base["subj"][:, 0].astype(int)
def load(n):
    if not os.path.exists(f"tokloss/{n}.npz"): return None
    z = np.load(f"tokloss/{n}.npz"); assert np.array_equal(z["x"], base["x"]); return z["loss"].astype(np.float64).mean(1)
def experts(fmt):
    e = np.full(len(subj), np.nan)
    for k in range(8):
        v = load(fmt.format(k=k))
        if v is not None: e[subj == k] = v[subj == k]
    return None if np.isnan(e).all() else e
SEEDS = {0: dict(sub=experts("lib_cap_m8sub{k}_1e-3"), m88=load("lib_cap_m88gen_1e-3"), m8=load("lib_cap_m8gen_1e-3"), carve=experts("lib_carve_sub{k}_1e-3")),
         1: dict(sub=experts("lib_cap_m8sub{k}_s1"), m88=load("lib_cap_m88gen_s1"), m8=load("lib_cap_m8gen_s1"), carve=experts("lib_carve_sub{k}_s1"))}
ROWS = [("m88", "(a) subject experts vs MoE 88 generalist (equal storage, steps)", "within +/- 0.03, bet -0.01"),
        ("carve", "(b) subject experts vs MoE 88 carved + retrained (equal memory)", "+0.01 to +0.05"),
        ("m8", "(c) subject experts vs MoE 8 generalist (equal inference cost)", "+0.10 to +0.17")]
print("Tiny model, real Stack Exchange text, 90,000 total steps per arm\n")
for s, A in SEEDS.items():
    print(f"seed {s}: " + " | ".join(f"{k} {np.nanmean(v):.4f}" if v is not None else f"{k} not run" for k, v in A.items()))
print()
res = {k: [] for k, _, _ in ROWS}
for k, name, pred in ROWS:
    print(f"{name}   [prediction for seed 1: {pred}]")
    for s, A in SEEDS.items():
        if A["sub"] is None or A[k] is None: print(f"  seed {s}: not run"); continue
        ok = ~np.isnan(A["sub"]); d = A[k][ok] - A["sub"][ok]; n = len(np.unique(subj[ok]))
        won = sum(d[subj[ok] == q].mean() > 0 for q in np.unique(subj[ok])); res[k].append(d.mean())
        print(f"  seed {s}: {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} on {won} of {n} subjects")
    if len(res[k]) > 1: print(f"  mean over {len(res[k])} seeds: {np.mean(res[k]):+.4f}")
    print()
