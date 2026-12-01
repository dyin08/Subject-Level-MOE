# Follow-up to lib_probe.py (same exact-match library, no training):
#  (1) gain against library size: build each subject's shelf from the first 1/8, 1/4, 1/2 or all of its training text;
#  (2) how big the shelf is, and what is lost if contexts seen only once are dropped.
import numpy as np, time
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
P = np.uint64(1000003); B12 = np.uint64(12); NS = (1, 2, 3, 4, 6, 8); MODELS = ["tiny_d384", "tiny_m88", "full_m8"]
from libhash import table, look, key2
Z = {m: np.load(f"tokloss/lib_{m}.npz") for m in MODELS}; X = {m: Z[m]["x"].astype(np.uint64) for m in MODELS}
ROWS = {m: Z[m]["subj"][:, 0].astype(int) for m in MODELS}
TR = [np.load(f"data/{s}_train.npy") for s in S]
GRID = np.arange(0, 0.96, 0.05)
def mix(loss, tot, pair, min_count=1):
    tot = np.where(tot >= min_count, tot, 0); pair = np.where(tot > 0, pair, 0)
    N = loss.shape[0]; bucket = np.full(loss.shape, -1); pml = np.zeros(loss.shape)
    for ni in range(len(NS) - 1, -1, -1):
        new = (tot[ni] > 0) & (bucket < 0); cb = np.where(tot[ni] == 1, 0, np.where(tot[ni] < 5, 1, 2))
        bucket[new] = (ni * 3 + cb)[new]; pml[new] = pair[ni][new] / np.maximum(tot[ni][new], 1)
    pm = np.exp(-loss); fold = (np.arange(N) % 2)[:, None] * np.ones_like(loss, int); out = loss.copy()
    for b in range(len(NS) * 3):
        for f in (0, 1):
            tune = (bucket == b) & (fold != f); app = (bucket == b) & (fold == f)
            if tune.sum() < 50 or app.sum() == 0: continue
            sc = [(-np.log((1 - w) * pm[tune] + w * pml[tune] + 1e-30)).mean() for w in GRID]; w = GRID[int(np.argmin(sc))]
            out[app] = -np.log((1 - w) * pm[app] + w * pml[app] + 1e-30)
    return out
def own_counts(frac, sizes=None):  # counts from each row's own subject shelf only
    CT = {m: np.zeros((len(NS),) + Z[m]["loss"].shape, np.uint32) for m in MODELS}; CP = {m: np.zeros_like(CT[m]) for m in MODELS}
    for ni, n in enumerate(NS):
        for r in range(8):
            up, cnt, uc, tot = table(TR[r][:int(len(TR[r]) * frac)], n)
            if sizes is not None: sizes[ni] += np.array([len(up), len(uc), int((tot > 1).sum()), int(np.isin(up >> B12, uc[tot > 1]).sum()) if n >= 6 else 0]) / 8
            for m in MODELS:
                h, nxt = key2(X[m][ROWS[m] == r], n)
                CT[m][ni][ROWS[m] == r, n - 1:] = look(uc, tot, h.ravel()).reshape(h.shape)
                CP[m][ni][ROWS[m] == r, n - 1:] = look(up, cnt, ((h << B12) | nxt).ravel()).reshape(h.shape)
    return CT, CP
t0 = time.time(); res = {}
for frac in (0.125, 0.25, 0.5, 1.0):
    sizes = np.zeros((len(NS), 4)) if frac == 1.0 else None
    CT, CP = own_counts(frac, sizes)
    for m in MODELS:
        loss = Z[m]["loss"].astype(np.float64); res[(m, frac)] = loss.mean() - mix(loss, CT[m], CP[m]).mean()
        if frac == 1.0: res[(m, "min2")] = loss.mean() - mix(loss, CT[m], CP[m], min_count=2).mean()
    print(f"frac {frac} done {time.time() - t0:.0f}s", flush=True)
print("gain from own shelf, by share of the subject's training text used to build it (about 1.3M, 2.7M, 5.4M, 10.8M tokens):")
for m in MODELS: print(f"  {m:10}", "  ".join(f"{f}: {res[(m, f)]:+.4f}" for f in (0.125, 0.25, 0.5, 1.0)), f" | full shelf without once-seen contexts: {res[(m, 'min2')]:+.4f}")
print("shelf size per subject (millions of entries): n, (context,next) pairs, contexts, contexts seen 2+ times")
for ni, n in enumerate(NS): print(f"  n={n}: pairs {sizes[ni, 0] / 1e6:.1f}  contexts {sizes[ni, 1] / 1e6:.1f}  contexts seen 2+ {sizes[ni, 2] / 1e6:.2f}")
print(f"  all pairs {sizes[:, 0].sum() / 1e6:.1f}M entries = about {sizes[:, 0].sum() * 12 / 1e6:.0f} MB per subject at 12 bytes each")
