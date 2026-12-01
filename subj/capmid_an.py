# Mid-size version of the Phase 23 test: generalist versus subject experts (full copy, feed-forward only, word table only), same
# 1,024 validation windows, each expert on its own subject; then the wrong-pick cost and two label-free choice rules.
import numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
def load(n): z = np.load(f"tokloss/lib_{n}.npz"); return z["loss"].astype(np.float64), z["subj"][:, 0].astype(int), z["x"]
G = {lr: load(f"capmid_gen_{lr}") for lr in ("3e-4", "1e-3")}; _, subj, x = G["1e-3"]; N, T = G["1e-3"][0].shape; ar = np.arange(N)
def experts(p):
    L = []
    for k in range(8):
        l, _, xx = load(f"{p}{k}_1e-3"); assert np.array_equal(xx, x); L.append(l)
    return np.stack(L)
EX = {"full copy": experts("capmid_sub"), "feed-forward only": experts("capmid_ffn"), "word table only": experts("capmid_emb")}
for lr in G: print(f"generalist, lr {lr}: {G[lr][0].mean():.4f}")
gl = min(G, key=lambda v: G[v][0].mean()); g = G[gl][0]; d0 = (g.mean(1))
lab = np.load("tokloss/evallab_unigram_T192.npy")
for k, E in EX.items():
    own = E[subj, ar]; d = g.mean(1) - own.mean(1); w = sum(g[subj == s].mean() > own[subj == s].mean() for s in range(8))
    wrong = np.mean([E[s][subj != s].mean() for s in range(8)]) - g.mean()
    c = g.copy(); pick = lab[:, 64]; c[:, 64:] = E[pick, ar][:, 64:]
    b = g.copy(); best = E[:, :, :32].sum(2).argmin(0); b[:, 32:] = E[best, ar][:, 32:]
    print(f"{k:18} told the subject {own.mean():.4f}: better than the generalist (lr {gl}) by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(N):.4f} on {w}/8 subjects"
          f" | wrong expert costs {wrong:+.3f} | not told: classifier at 64 {c.mean():.4f}, best of 8 on first 32 {b.mean():.4f}")
print("tiny-size result for comparison: full copy better by 0.209 (told the subject)")
