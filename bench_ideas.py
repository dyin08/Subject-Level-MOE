"""Speed of the three 'make switching cheap' ideas, batch-1 decode, CPU, one thread.

Per layer, per token:
  token        : 1 full expert, real per-token routing trace (baseline)
  chunk16      : 1 full expert fixed per chunk of 16
  setk-K       : chunk of 16 picks an allowed set of K experts; each token picks uniformly within it
  lowrank-R    : shared base W (always the same) + per-expert rank-R delta, real per-token trace
  hot-F        : only the hottest fraction F of each expert's hidden units is ever used (stored contiguously),
                 real per-token trace
Also: offload simulation (LRU, GPU budget of K full experts per layer) -> bytes loaded per token per layer,
in full-expert units. Shared base for lowrank is pinned and counts against the budget.
"""
import argparse, time, json, collections, numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument("--configs", nargs="+", default=["2:4", "4:1", "4:4", "8:1", "8:4"])  # full_expert_mb:layers
p.add_argument("--tokens", type=int, default=512)
p.add_argument("--reps", type=int, default=7)
p.add_argument("--out", default="bench_ideas.jsonl")
a = p.parse_args()
torch.set_num_threads(1)
E = 8
rng = np.random.default_rng(0)
real = np.load("traces/token_seg128.npz")["L1"].reshape(-1).astype(int)
mv, gelu = torch.mv, torch.nn.functional.gelu


def tok(n, shift): return np.roll(real, shift)[:n]
def chunk(n, C=16): return np.repeat(rng.integers(E, size=n // C + 1), C)[:n]
def setk(n, K, C=16):
    sets = [rng.choice(E, K, replace=False) for _ in range(n // C + 1)]
    return np.array([sets[i // C][rng.integers(K)] for i in range(n)])


SCHEMES = ["token", "chunk16", "setk-2", "setk-4", "lowrank-h/16", "lowrank-h/4", "hot-0.5", "hot-0.25"]


def trace(name, n, shift):
    if name == "chunk16": return chunk(n)
    if name.startswith("setk"): return setk(n, int(name.split("-")[1]))
    return tok(n, shift)


def bench(full_mb, L):
    h = int(np.sqrt(full_mb * 2**20 / 4 / 2 / 0.5)); d = h // 2
    R = lambda *s: torch.randn(*s) / s[-1] ** .5
    full = [[(R(h, d), R(d, h)) for _ in range(E)] for _ in range(L)]
    low = {}
    for nm, r in (("lowrank-h/16", h // 16), ("lowrank-h/4", h // 4)):
        low[nm] = [(R(h, d), R(d, h), [(R(r, d), R(h, r), R(r, h), R(d, r)) for _ in range(E)]) for _ in range(L)]
    hot = {f"hot-{f}": [[(R(int(h * f), d), R(d, int(h * f))) for _ in range(E)] for _ in range(L)] for f in (0.5, 0.25)}
    trs = {k: [list(map(int, trace(k, a.tokens, 37 * l))) for l in range(L)] for k in SCHEMES}
    x0 = torch.randn(d)
    times = {k: [] for k in SCHEMES}
    for rep in range(a.reps):
        for k in rng.permutation(SCHEMES):
            ids = trs[k]; x = x0.clone(); t0 = time.perf_counter()
            with torch.no_grad():
                for i in range(a.tokens):
                    for l in range(L):
                        e = ids[l][i]
                        if k.startswith("lowrank"):
                            W1, W2, deltas = low[k][l]; A1, B1, A2, B2 = deltas[e]
                            z = gelu(mv(W1, x) + mv(B1, mv(A1, x)))
                            y = mv(W2, z) + mv(B2, mv(A2, z))
                        else:
                            W1, W2 = (hot[k] if k.startswith("hot") else full)[l][e]
                            y = mv(W2, gelu(mv(W1, x)))
                        x = (x + y) * 0.5
            times[k].append((time.perf_counter() - t0) / a.tokens / L * 1e6)
    us = {k: float(np.median(v)) for k, v in times.items()}
    return dict(full_expert_mb=full_mb, layers=L, d=d, h=h,
                us=dict((k, round(v, 1)) for k, v in us.items()),
                speedup=dict((k, round(us["token"] / v, 2)) for k, v in us.items()))


def offload(K_budget, n=128, seqs=200):
    """bytes loaded per token per layer (full-expert units), LRU over objects sized as below."""
    h = 1024; d = 512; full = 2 * d * h
    out = {}
    for k in SCHEMES:
        if k.startswith("lowrank"):
            r = h // 16 if k.endswith("16") else h // 4
            size, pinned = r * (d + h) * 2 / full, 1.0
        elif k.startswith("hot"):
            size, pinned = float(k.split("-")[1]), 0.0
        else:
            size, pinned = 1.0, 0.0
        slots = max(0, int((K_budget - pinned) / size + 1e-9))
        tot = 0.0
        for j in range(seqs):
            c = collections.OrderedDict(); m = 0
            for e in trace(k, n, 128 * j):
                e = int(e)
                if e in c: c.move_to_end(e)
                else:
                    m += 1
                    if slots:
                        c[e] = 1
                        if len(c) > slots: c.popitem(last=False)
            tot += m * size / n
        out[k] = round(tot / seqs, 3)
    return out


if __name__ == "__main__":
    for cfg in a.configs:
        mb, L = cfg.split(":")
        r = bench(float(mb), int(L))
        print(json.dumps(r), flush=True)
        open(a.out, "a").write(json.dumps(r) + "\n")
    for K in (1, 2, 3):
        o = offload(K)
        print(json.dumps({"offload_budget_full_experts": K, "loads_per_token_layer": o}), flush=True)
        open(a.out, "a").write(json.dumps({"offload_budget_full_experts": K, "loads": o}) + "\n")
