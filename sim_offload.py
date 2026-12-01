"""Expert-offload simulation: each layer keeps K of E experts resident (LRU); a miss = load one expert.
Uses real token-routing traces (per sequence, both layers) vs chunk-C traces. Reports misses per token."""
import numpy as np, collections
E = 8
tr = np.load("traces/token_seg128.npz")
rng = np.random.default_rng(0)
def misses(seq, K):
    c = collections.OrderedDict(); m = 0
    for e in seq:
        e = int(e)
        if e in c: c.move_to_end(e)
        else:
            m += 1; c[e] = 1
            if len(c) > K: c.popitem(last=False)
    return m
seqs = {"token": [s for L in ("L0", "L1") for s in tr[L][:256]]}
T = seqs["token"][0].size
for C in (4, 16, 64):
    seqs[f"chunk-{C}"] = [np.repeat(rng.integers(E, size=T // C + 1), C)[:T] for _ in range(512)]
print(f"{'K resident':>10s} " + " ".join(f"{k:>9s}" for k in seqs))
for K in (1, 2, 4, 6):
    print(f"{K:>10d} " + " ".join(f"{np.mean([misses(s, K) / T for s in v]):9.3f}" for v in seqs.values()))
