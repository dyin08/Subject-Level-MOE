"""Batch-1 decode timing for hybrid2 vs its baselines, same active compute per token.

Schemes (per layer, per token):
  token     : 1 full-size expert, per-token choice (real trace)
  chunk-C   : 1 full-size expert, one choice per chunk of C
  token2    : 2 half-size experts, both chosen per token (real trace + shifted real trace, distinct)
  hybrid2-C : 2 half-size experts: one fixed for the chunk, one per token (real trace, distinct from chunk's)
Half-size experts have half the hidden width, so token2/hybrid2 move the same bytes per token as token/chunk.
Also prints an offload simulation: full-expert-equivalent bytes loaded per token per layer, LRU with
a GPU budget equal to K full experts (= 2K half experts).
"""
import argparse, time, json, collections, numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument("--configs", nargs="+", default=["2:4", "4:1", "4:4", "8:1", "8:4"])  # full_expert_mb:layers
p.add_argument("--experts", type=int, default=8)
p.add_argument("--tokens", type=int, default=512)
p.add_argument("--reps", type=int, default=5)
p.add_argument("--out", default="bench_hybrid.jsonl")
a = p.parse_args()
torch.set_num_threads(1)
E = a.experts
rng = np.random.default_rng(0)
real = np.load("traces/token_seg128.npz")["L1"].reshape(-1)


def tok(n, shift):
    return np.roll(real, shift)[:n].astype(int)


def chunk(C, n):
    return np.repeat(rng.integers(E, size=n // C + 1), C)[:n]


def distinct(base, other):
    o = other.copy(); same = o == base
    o[same] = (o[same] + 1 + rng.integers(E - 1, size=same.sum())) % E
    return o


def schemes(n, shift):
    s = {"token": [tok(n, shift)], "token2": None}
    t1 = tok(n, shift); s["token2"] = [t1, distinct(t1, tok(n, shift + 1001))]
    for C in (4, 16):
        s[f"chunk-{C}"] = [chunk(C, n)]
        c = chunk(C, n); s[f"hybrid2-{C}"] = [c, distinct(c, tok(n, shift))]
    return s


HALF = {"token": False, "chunk-4": False, "chunk-16": False}


def bench(full_mb, L):
    h = int(np.sqrt(full_mb * 2**20 / 4 / 2 / 0.5)); d = h // 2
    mk = lambda hh: ([[torch.randn(hh, d) / d**.5 for _ in range(E)] for _ in range(L)],
                     [[torch.randn(d, hh) / hh**.5 for _ in range(E)] for _ in range(L)])
    full, half = mk(h), mk(h // 2)
    trs = [schemes(a.tokens, 37 * l) for l in range(L)]
    names = list(trs[0])
    times = {k: [] for k in names}
    x0 = torch.randn(d)
    for rep in range(a.reps):
        for k in rng.permutation(names):
            W1, W2 = half if k not in HALF else full
            ids = [[list(map(int, t)) for t in trs[l][k]] for l in range(L)]
            x = x0.clone(); t0 = time.perf_counter()
            with torch.no_grad():
                for i in range(a.tokens):
                    for l in range(L):
                        for path in ids[l]:
                            e = path[i]
                            x = x + torch.mv(W2[l][e], torch.nn.functional.gelu(torch.mv(W1[l][e], x)))
                        x = x * 0.5
            times[k].append((time.perf_counter() - t0) / a.tokens / L * 1e6)
    us = {k: float(np.median(v)) for k, v in times.items()}
    return {"full_expert_mb": round(2 * d * h * 4 / 2**20, 2), "layers": L,
            "us_per_layer_token": {k: round(v, 1) for k, v in us.items()},
            "speedup_vs_token": {k: round(us["token"] / v, 2) for k, v in us.items()}}


def lru_loads(paths, K_full, half):
    # GPU budget K_full full experts; half-size experts get 2x slots. Returns full-expert-equivalents/token.
    slots = 2 * K_full if half else K_full
    c = collections.OrderedDict(); m = 0
    for step in zip(*paths):
        for e in step:
            if e in c: c.move_to_end(e)
            else:
                m += 1; c[e] = 1
                if len(c) > slots: c.popitem(last=False)
    return m * (0.5 if half else 1.0) / len(paths[0])


if __name__ == "__main__":
    for cfg in a.configs:
        mb, L = cfg.split(":")
        r = bench(float(mb), int(L))
        print(json.dumps(r), flush=True)
        open(a.out, "a").write(json.dumps(r) + "\n")
    print("\nOFFLOAD: full-expert-equivalent loads per token per layer (LRU, budget K full experts of 8)")
    names = list(schemes(128, 0))
    print(f"{'K':>3s} " + " ".join(f"{k:>10s}" for k in names))
    for K in (1, 2, 4):
        vals = []
        for k in names:
            vals.append(np.mean([lru_loads(schemes(128, 128 * j)[k], K, k not in HALF) for j in range(200)]))
        print(f"{K:>3d} " + " ".join(f"{v:10.3f}" for v in vals))
