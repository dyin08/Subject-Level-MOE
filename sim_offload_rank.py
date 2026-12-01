"""Offload sim for shared base + per-expert delta, by delta size. LRU, real per-token trace.
Budget = GPU memory per layer in full-expert units. Shared base (1 unit) pinned; deltas fill the rest.
Reports: loads per token per layer (full-expert units) and bytes touched per token (compute cost)."""
import numpy as np, collections
tr = np.load("traces/token_seg128.npz")["L1"]
seqs = [s.astype(int) for s in tr[:300]]
def loads(size, slots):
    tot = 0
    for s in seqs:
        c = collections.OrderedDict(); m = 0
        for e in s:
            if e in c: c.move_to_end(e)
            else:
                m += 1
                if slots:
                    c[e] = 1
                    if len(c) > slots: c.popitem(last=False)
        tot += m / len(s)
    return tot / len(seqs) * size
print(f"{'variant':22s} {'delta size':>10s} {'work/token':>10s}  loads at GPU budget 1.5 / 2 / 3 full experts")
for name, frac in [("per-token MoE", None), ("delta r4", 3/32*1), ("delta r8", 0.1875), ("delta r16", 0.375), ("delta r32", 0.75)]:
    row = []
    for B in (1.5, 2, 3):
        if frac is None: row.append(loads(1.0, int(B)))
        else: row.append(loads(frac, int((B - 1) / frac + 1e-9)))
    work = 1.0 if frac is None else 1 + frac
    print(f"{name:22s} {('-' if frac is None else f'{frac:.0%}'):>10s} {work:>9.2f}x  " + "  ".join(f"{v:.3f}" for v in row))
