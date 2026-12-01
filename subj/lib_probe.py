# No-training probe: does a per-subject lookup "library" add information to an already-trained model?
# Library = exact-match table over a subject's training text: for the longest previous-n-token context (n up to 8) that occurs there,
# the observed distribution of what came next. Prediction = (1 - w) * model + w * library, w chosen per (match length, how often seen)
# on half of the validation windows and applied to the other half (both directions, averaged).
#   own   : the document's own subject shelf (1/8 of the text)      all : every shelf      wrong : one other subject's shelf
# Needs tokloss/lib_*.npz made with: subj_moe.py --load <ckpt> --tokloss_out tokloss/lib_<name>.npz --eval_seqs 128
import numpy as np, time
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
P = np.uint64(1000003); B12 = np.uint64(12); NS = (1, 2, 3, 4, 6, 8)
MODELS = ["tiny_d384", "tiny_m88", "full_m8"]
from libhash import table, look, key2
Z = {m: np.load(f"tokloss/lib_{m}.npz") for m in MODELS}
X = {m: Z[m]["x"].astype(np.uint64) for m in MODELS}
CT = {m: np.zeros((len(NS), 8) + Z[m]["loss"].shape, np.uint32) for m in MODELS}; CP = {m: np.zeros_like(CT[m]) for m in MODELS}
TR = [np.load(f"data/{s}_train.npy") for s in S]; t0 = time.time()
for ni, n in enumerate(NS):
    for r in range(8):
        up, cnt, uc, tot = table(TR[r], n)
        for m in MODELS:
            h, nxt = key2(X[m], n)
            CT[m][ni, r][:, n - 1:] = look(uc, tot, h.ravel()).reshape(h.shape)
            CP[m][ni, r][:, n - 1:] = look(up, cnt, ((h << B12) | nxt).ravel()).reshape(h.shape)
        del up, cnt, uc, tot
print(f"tables done in {time.time() - t0:.0f}s", flush=True)
GRID = np.arange(0, 0.96, 0.05)
def mix(loss, tot, pair):  # tot, pair: [len(NS), N, T]
    N = loss.shape[0]; bucket = np.full(loss.shape, -1); pml = np.zeros(loss.shape); ln = np.zeros(loss.shape, int)
    for ni in range(len(NS) - 1, -1, -1):
        new = (tot[ni] > 0) & (bucket < 0)
        cb = np.where(tot[ni] == 1, 0, np.where(tot[ni] < 5, 1, 2))
        bucket[new] = (ni * 3 + cb)[new]; pml[new] = (pair[ni][new] / np.maximum(tot[ni][new], 1)); ln[new] = NS[ni]
    pm = np.exp(-loss); fold = (np.arange(N) % 2)[:, None] * np.ones_like(loss, int)
    out = loss.copy(); used = np.zeros(loss.shape, bool)
    for b in range(len(NS) * 3):
        for f in (0, 1):
            tune = (bucket == b) & (fold != f); app = (bucket == b) & (fold == f)
            if tune.sum() < 50 or app.sum() == 0: continue
            sc = [(-np.log((1 - w) * pm[tune] + w * pml[tune] + 1e-30)).mean() for w in GRID]; w = GRID[int(np.argmin(sc))]
            out[app] = -np.log((1 - w) * pm[app] + w * pml[app] + 1e-30); used[app] = w > 0
    return out, used, ln
for m in MODELS:
    loss = Z[m]["loss"].astype(np.float64); rows = Z[m]["subj"][:, 0].astype(int); idx = np.arange(len(rows))
    libs = {"own": (CT[m][:, rows, idx], CP[m][:, rows, idx]), "wrong": (CT[m][:, (rows + 1) % 8, idx], CP[m][:, (rows + 1) % 8, idx]),
            "all": (CT[m].sum(1), CP[m].sum(1))}
    print(f"{m}: model alone {loss.mean():.4f}")
    for name, (tot, pair) in libs.items():
        out, used, ln = mix(loss, tot, pair); g = loss - out
        by = "  ".join(f"n={n}: {g[ln == n].sum() / g.size:+.4f} ({(ln == n).mean():.0%} of tokens)" for n in NS)
        print(f"   + {name:5} shelf: {out.mean():.4f}  gain {g.mean():+.4f}  consulted on {used.mean():.0%} of tokens | gain by longest match  {by}")
    if m == MODELS[0]:
        out, used, ln = mix(loss, *libs["own"]); g = loss - out
        print("   own-shelf gain by subject:", {S[s]: round(float(g[rows == s].mean()), 3) for s in range(8)})
