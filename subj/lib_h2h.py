# Head-to-head on existing checkpoints, same validation windows, no training:
#   small model + pruned own-subject shelf (match lengths 2, 4, 8)   versus   a larger MoE alone.
# Reports the paired difference per window with its standard error.
import numpy as np, os
from libhash import table, look, key2, B12
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
NS = tuple(int(v) for v in os.environ.get("LIBNS", "2,4,8").split(",")); GRID = np.arange(0, 0.96, 0.05)
PAIRS = [("tiny_d384", "tiny_m88"), ("tiny_d384", "tiny_m512"), ("tiny_d384_s1", "tiny_m88_s1"), ("mid_d384", "mid_m88"), ("mid_m8", "mid_m88"),
         ("mid_m8_s1", "mid_m88_s1"), ("full_d2048", "full_m64"), ("full_m8", "full_m64")]
MB = {"tiny_d384": 3.6, "tiny_d384_s1": 3.6, "tiny_m64": 53, "tiny_m88": 72, "tiny_m88_s1": 72, "tiny_m512": 406, "mid_d384": 7.1, "mid_m8": 19.5, "mid_m8_s1": 19.5,
      "mid_m88": 161, "mid_m88_s1": 161, "full_d2048": 25.8, "full_m8": 42.5, "full_m8_s1": 42.5, "full_m64": 278}
if os.environ.get("LIBMODELS"):  # LIBMODELS="name:MB,..."  LIBPAIRS="small>large,..."
    MB = {v.split(":")[0]: float(v.split(":")[1]) for v in os.environ["LIBMODELS"].split(",")}
    PAIRS = [tuple(v.split(">")) for v in os.environ.get("LIBPAIRS", "").split(",") if v]
BASES = list(MB); Z = {m: np.load(f"tokloss/lib_{m}.npz") for m in BASES}
TR = [np.load(f"data/{s}_train.npy") for s in S]
CT = {m: np.zeros((len(NS),) + Z[m]["loss"].shape, np.uint32) for m in BASES}; CP = {m: np.zeros_like(CT[m]) for m in BASES}; ent = 0
for ni, n in enumerate(NS):
    for r in range(8):
        up, cnt, uc, tot = table(TR[r], n); keep = tot >= 2; ent += int(np.isin(up >> B12, uc[keep]).sum()) / 8
        tot = np.where(keep, tot, 0)                                   # pruned shelf: contexts seen once are not stored
        for m in BASES:
            sel = Z[m]["subj"][:, 0].astype(int) == r; h, nxt = key2(Z[m]["x"][sel], n)
            t = look(uc, tot, h.ravel()).reshape(h.shape); CT[m][ni][sel, n - 1:] = t
            CP[m][ni][sel, n - 1:] = np.where(t > 0, look(up, cnt, ((h << B12) | nxt).ravel()).reshape(h.shape), 0)
def mix(loss, tot, pair):
    N = loss.shape[0]; bucket = np.full(loss.shape, -1); pml = np.zeros(loss.shape)
    for ni in range(len(NS) - 1, -1, -1):
        new = (tot[ni] > 0) & (bucket < 0); cb = np.where(tot[ni] < 5, 1, 2)
        bucket[new] = (ni * 3 + cb)[new]; pml[new] = pair[ni][new] / np.maximum(tot[ni][new], 1)
    pm = np.exp(-loss); fold = (np.arange(N) % 2)[:, None] * np.ones_like(loss, int); out = loss.copy()
    for b in range(len(NS) * 3):
        for f in (0, 1):
            tune = (bucket == b) & (fold != f); app = (bucket == b) & (fold == f)
            if tune.sum() < 50 or app.sum() == 0: continue
            sc = [(-np.log((1 - w) * pm[tune] + w * pml[tune] + 1e-30)).mean() for w in GRID]; w = GRID[int(np.argmin(sc))]
            out[app] = -np.log((1 - w) * pm[app] + w * pml[app] + 1e-30)
    return out
shelf_mb = ent * 12 / 1e6; OUT = {m: mix(Z[m]["loss"].astype(np.float64), CT[m], CP[m]) for m in BASES}
print(f"pruned shelf, match lengths {NS}: {ent / 1e6:.1f}M entries per subject = about {shelf_mb:.0f} MB")
print("gain from the pruned own-subject shelf, per model:")
for m in BASES:
    l = Z[m]["loss"].astype(np.float64); d = (l - OUT[m]).mean(1)
    print(f"  {m:14} alone {l.mean():.4f}  with shelf {OUT[m].mean():.4f}  gain {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}")
for a, b in PAIRS:
    assert np.array_equal(Z[a]["x"], Z[b]["x"]), "different validation windows"
    la, lb = OUT[a], Z[b]["loss"].astype(np.float64); d = (lb - la).mean(1); subj = Z[a]["subj"][:, 0].astype(int)
    wins = sum((lb[subj == s].mean() > la[subj == s].mean()) for s in range(8))
    print(f"{a} + shelf: {la.mean():.4f} ({MB[a] + shelf_mb:.0f} MB in use)  vs  {b} alone: {lb.mean():.4f} ({MB[b]:.0f} MB) | shelf side better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f} (s.e. over {len(d)} windows), on {wins} of 8 subjects")
for a, b in [tuple(v.split(">")) for v in os.environ.get("LIBBOTH", "").split(",") if v]:  # LIBBOTH="a>b": both sides use the shelf
    assert np.array_equal(Z[a]["x"], Z[b]["x"]), "different validation windows"
    d = (OUT[b] - OUT[a]).mean(1); subj = Z[a]["subj"][:, 0].astype(int); wins = sum((OUT[b][subj == s].mean() > OUT[a][subj == s].mean()) for s in range(8))
    print(f"both with shelf | {a}: {OUT[a].mean():.4f} (alone {Z[a]['loss'].mean():.4f})  vs  {b}: {OUT[b].mean():.4f} (alone {Z[b]['loss'].mean():.4f}) | first better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f}, on {wins} of 8 subjects")
