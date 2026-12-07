# plan7 analysis: MoE-88 subject experts against the MoE 88 generalist (equal steps, arithmetic per token, resident memory), seeds 0 and 1.
# Same 1,024 windows, told the subject, paired per window within a seed; + = subject experts better. New / repeated targets as in plan4_an.py.
import os, numpy as np
def seen_mask(x):  # target already appeared earlier in the window (copied from plan4_an.py, which runs its analysis on import)
    m = np.zeros((x.shape[0], x.shape[1] - 1), bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(x.shape[1] - 1): m[i, t] = x[i, t + 1] in s; s.add(x[i, t + 1])
    return m
base = np.load("tokloss/lib_tiny_d384_30k.npz"); x = base["x"]; subj = base["subj"][:, 0].astype(int); SEEN = seen_mask(x)
def load(n):
    if not os.path.exists(f"tokloss/{n}.npz"): return None
    z = np.load(f"tokloss/{n}.npz"); assert np.array_equal(z["x"], x); return z["loss"].astype(np.float64)
def experts(fmt):
    parts = [load(fmt.format(k=k)) for k in range(8)]
    if any(p is None for p in parts): return None
    e = np.empty_like(parts[0])
    for k in range(8): e[subj == k] = parts[k][subj == k]
    return e
SEEDS = {0: dict(m88sub=experts("lib_cap_m88sub{k}_1e-3"), m88=load("lib_cap_m88gen_1e-3"), m8sub=experts("lib_cap_m8sub{k}_1e-3")),
         1: dict(m88sub=experts("lib_cap_m88sub{k}_s1"), m88=load("lib_cap_m88gen_s1"), m8sub=experts("lib_cap_m8sub{k}_s1"))}
def pair(a, b):  # b - a per window, + = a better
    d = b - a; w = lambda m: np.array([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()])
    al, nw, rp = w(np.ones_like(SEEN)), w(~SEEN), w(SEEN)
    won = sum(al[subj == q].mean() > 0 for q in range(8))
    return al.mean(), al.std(ddof=1) / np.sqrt(len(al)), won, nw.mean(), rp.mean()
print("Tiny model, real Stack Exchange text, 90,000 total steps per arm\n")
for s, A in SEEDS.items():
    print(f"seed {s}: " + " | ".join(f"{k} {v.mean():.4f}" if v is not None else f"{k} not run" for k, v in A.items()))
res = []
for key, name, pred in [("m88", "MoE-88 subject experts vs MoE 88 generalist", "+0.03 to +0.12, bet +0.07, >= 6/8 each seed"),
                        ("m8sub", "MoE-88 subject experts vs MoE-8 subject experts (8x resident memory)", "no prediction")]:
    print(f"\n{name}   [prediction: {pred}]")
    for s, A in SEEDS.items():
        if A["m88sub"] is None or A[key] is None: print(f"  seed {s}: not run"); continue
        a, e, won, n, r = pair(A["m88sub"], A[key])
        if key == "m88": res.append(a)
        print(f"  seed {s}: all {a:+.4f} ± {e:.4f} ({won}/8) | new {n:+.4f} | repeated {r:+.4f}")
if len(res) > 1: print(f"\nmean over {len(res)} seeds (subject experts vs MoE 88 generalist): {np.mean(res):+.4f}; falsifier: below +0.02")
