# Equal-memory version of the subject claim (no training): one subject's whole shelf versus a mixed shelf of the same size
# (the first eighth of every subject's training text, pooled). Also the size of a shelf after dropping once-seen contexts.
import numpy as np
from libhash import table, look, key2, B12
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
import sys
import os
NS = tuple(int(v) for v in os.environ.get("LIBNS", "1,2,3,4,6,8").split(",")); MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["tiny_d384", "tiny_m88", "full_m8"]; GRID = np.arange(0, 0.96, 0.05)
Z = {m: np.load(f"tokloss/lib_{m}.npz") for m in MODELS}; ROWS = {m: Z[m]["subj"][:, 0].astype(int) for m in MODELS}
TR = [np.load(f"data/{s}_train.npy") for s in S]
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
def counts(streams, own):  # own: each row looks only in its subject's stream; else every row looks in every stream (summed)
    CT = {m: np.zeros((len(NS),) + Z[m]["loss"].shape, np.uint32) for m in MODELS}; CP = {m: np.zeros_like(CT[m]) for m in MODELS}
    kept = np.zeros(2)
    for ni, n in enumerate(NS):
        for r in range(8):
            up, cnt, uc, tot = table(streams[r], n)
            if own: kept += [len(up), int(np.isin(up >> B12, uc[tot > 1]).sum())]
            for m in MODELS:
                sel = ROWS[m] == r if own else slice(None)
                h, nxt = key2(Z[m]["x"][sel], n)
                CT[m][ni][sel, n - 1:] += look(uc, tot, h.ravel()).reshape(h.shape)
                CP[m][ni][sel, n - 1:] += look(up, cnt, ((h << B12) | nxt).ravel()).reshape(h.shape)
    return CT, CP, kept / 8
own = counts(TR, True); mixed = counts([t[:len(t) // 8] for t in TR], False)
print(f"one subject shelf: {own[2][0] / 1e6:.1f}M entries; after dropping contexts seen once: {own[2][1] / 1e6:.1f}M entries (about {own[2][1] * 12 / 1e6:.0f} MB at 12 bytes)")
for m in MODELS:
    loss = Z[m]["loss"].astype(np.float64); a = loss.mean()
    go = a - mix(loss, own[0][m], own[1][m]).mean(); gm = a - mix(loss, mixed[0][m], mixed[1][m]).mean(); gp = a - mix(loss, own[0][m], own[1][m], 2).mean()
    print(f"{m:10} alone {a:.4f} | own subject shelf {go:+.4f} | mixed shelf of the same size {gm:+.4f} | subject advantage at equal size {go - gm:+.4f} | own shelf, pruned {gp:+.4f}")
