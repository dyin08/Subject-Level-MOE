# Subject experts versus the same general model given the same extra training, on identical validation windows (128 per subject).
# For each learning rate: generalist file lib_cap_gen_<lr>.npz against the 8 experts lib_cap_sub<g>_<lr>.npz, each expert scored on
# its own subject's windows only. Paired per window; reports each arm at each rate and the best-against-best comparison.
import numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(","); LRS = ("3e-4", "1e-3")
base = np.load("tokloss/lib_tiny_d384_30k.npz"); subj = base["subj"][:, 0].astype(int); b = base["loss"].astype(np.float64).mean(1)
G, E = {}, {}
for lr in LRS:
    g = np.load(f"tokloss/lib_cap_gen_{lr}.npz"); assert np.array_equal(g["x"], base["x"]); G[lr] = g["loss"].astype(np.float64).mean(1)
    e = np.zeros(len(subj))
    for k in range(8):
        z = np.load(f"tokloss/lib_cap_sub{k}_{lr}.npz"); assert np.array_equal(z["x"], base["x"]); e[subj == k] = z["loss"].astype(np.float64).mean(1)[subj == k]
    E[lr] = e
print(f"start (30,000-step general model): {b.mean():.4f}")
for lr in LRS: print(f"lr {lr}: generalist +60,000 mixed steps {G[lr].mean():.4f} | 8 subject experts x 7,500 own steps {E[lr].mean():.4f}")
gl = min(LRS, key=lambda v: G[v].mean()); el = min(LRS, key=lambda v: E[v].mean()); d = G[gl] - E[el]
wins = sum(G[gl][subj == k].mean() > E[el][subj == k].mean() for k in range(8))
print(f"best against best (generalist lr {gl}, experts lr {el}): experts better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f} (s.e. over {len(d)} windows), on {wins} of 8 subjects")
print("by subject (generalist, experts):", {S[k]: (round(G[gl][subj == k].mean(), 3), round(E[el][subj == k].mean(), 3)) for k in range(8)})
print(f"for scale: the same comparison at short training (10,000-step model + 3,000 steps) gave 0.05-0.06")
