# Time the shelf lookup itself (CPU, numpy, one thread): for a batch of 16 x 128 tokens, find the longest previous-n-token context
# on a pruned subject shelf and the range of its continuations. Binary search over sorted keys; a hash table would be faster.
import numpy as np, time, statistics
from libhash import table, key2, B12
NS = (1, 2, 3, 4, 6, 8); M12 = np.uint64(4095)
tr = np.load("data/math_train.npy"); va = np.load("data/math_val.npy").astype(np.uint64)
shelf = {}; ent = 0
for n in NS:
    up, cnt, uc, tot = table(tr, n); keep = tot >= 2; uc2 = uc[keep]; pk = np.isin(up >> B12, uc2)
    shelf[n] = (uc2, tot[keep], up[pk], cnt[pk]); ent += int(pk.sum())
print(f"pruned math shelf: {ent / 1e6:.1f}M (context,next) entries, {sum(len(v[0]) for v in shelf.values()) / 1e6:.1f}M contexts")
def lookup(x, levels=NS):
    B, T1 = x.shape; done = np.zeros((B, T1 - 1), bool); lo = np.zeros((B, T1 - 1), np.int64); hi = np.zeros_like(lo); nm = np.zeros((B, T1 - 1), np.int8)
    for n in reversed(levels):
        uc, tot, up, cnt = shelf[n]; k, _ = key2(x, n)
        todo = ~done[:, n - 1:]; q = k[todo]                      # only positions with no longer match yet
        pos = np.searchsorted(uc, q); pos[pos == len(uc)] = 0; f = uc[pos] == q
        qa = q[f] << B12; l = np.searchsorted(up, qa); h = np.searchsorted(up, qa | M12, side="right")
        idx = np.flatnonzero(todo.ravel())[f]
        v = lo[:, n - 1:].reshape(-1); v2 = hi[:, n - 1:].reshape(-1)     # copies for non-contiguous views are avoided below
        r, c = np.divmod(idx, T1 - n); lo[r, c + n - 1] = l; hi[r, c + n - 1] = h; nm[r, c + n - 1] = n; done[r, c + n - 1] = True
    return nm, lo, hi
rng = np.random.default_rng(0); ts = []; conts = []; match = []
for it in range(30):
    st = rng.integers(0, len(va) - 129, 16); x = np.stack([va[s:s + 129] for s in st])
    t = time.perf_counter(); nm, lo, hi = lookup(x); ts.append(time.perf_counter() - t)
    conts.append((hi - lo)[nm > 0].mean()); match.append(np.bincount(nm.ravel(), minlength=9) / nm.size)
us = statistics.median(ts[5:]) / (16 * 128) * 1e6
print(f"lookup, all six lengths with early exit: {us:.2f} microseconds per token (median of 25 batches)")
print("share of tokens by longest match", {n: round(float(np.mean([m[n] for m in match])), 3) for n in (0,) + NS}, "| continuations per matched context, mean", round(float(np.mean(conts)), 1))
for lv in ((2, 4, 8), (4, 8), (8,)):
    ts = []
    for it in range(20):
        st = rng.integers(0, len(va) - 129, 16); x = np.stack([va[s:s + 129] for s in st]); t = time.perf_counter(); lookup(x, lv); ts.append(time.perf_counter() - t)
    print(f"   lengths {lv}: {statistics.median(ts[5:]) / (16 * 128) * 1e6:.2f} microseconds per token")
