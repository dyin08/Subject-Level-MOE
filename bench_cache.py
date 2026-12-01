"""Batch-1 decode timing of MoE expert FFNs on CPU: does chunk routing keep the expert in cache?

For each token we run every layer's chosen expert (y = W2 gelu(W1 x)), layer after layer, like real decode.
Expert ids come from routing traces:
  token     : real trace from a trained token-routed model (switches ~83% of tokens)
  chunk-C   : one random expert per chunk of C tokens (switches <= 1/C)
  same      : always expert 0 (lower bound: everything that can be cached is)
Each layer has its own E experts, so between two uses of a layer's expert the other layers' experts pass through cache.
"""
import argparse, time, json, numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument("--expert_mb", type=float, nargs="+", default=[0.5, 2, 4, 8, 16])
p.add_argument("--layers", type=int, nargs="+", default=[1, 4])
p.add_argument("--experts", type=int, default=8)
p.add_argument("--threads", type=int, default=1)
p.add_argument("--tokens", type=int, default=512)
p.add_argument("--reps", type=int, default=5)
p.add_argument("--trace", default="traces/token_seg128.npz")
p.add_argument("--out", default="bench_cache.jsonl")
a = p.parse_args()
torch.set_num_threads(a.threads)
rng = np.random.default_rng(0)

tr = np.load(a.trace)["L1"]  # [N,T] real token-routing ids
token_trace = tr.reshape(-1)[: a.tokens * 4]


def chunk_trace(C, n):
    return np.repeat(rng.integers(a.experts, size=n // C + 1), C)[:n]


def make_traces(L):
    t = {"token": [np.roll(token_trace, 37 * l)[: a.tokens] for l in range(L)]}
    for C in (4, 16, 64):
        t[f"chunk-{C}"] = [chunk_trace(C, a.tokens) for _ in range(L)]
    t["same"] = [np.zeros(a.tokens, int) for _ in range(L)]
    return t


for mb in a.expert_mb:
    # expert = W1 [h,d] + W2 [d,h] fp32 ; d = h/2 shape like a typical FFN
    h = int(np.sqrt(mb * 2**20 / 4 / 2 / 0.5)); d = h // 2
    real_mb = 2 * d * h * 4 / 2**20
    for L in a.layers:
        W1 = [[torch.randn(h, d) / d**.5 for _ in range(a.experts)] for _ in range(L)]
        W2 = [[torch.randn(d, h) / h**.5 for _ in range(a.experts)] for _ in range(L)]
        traces = make_traces(L)
        x0 = torch.randn(d)
        times = {k: [] for k in traces}
        for rep in range(a.reps):
            for k in rng.permutation(list(traces)):  # interleave to reduce drift
                ids = [list(map(int, t)) for t in traces[k]]
                x = x0.clone()
                t0 = time.perf_counter()
                with torch.no_grad():
                    for i in range(a.tokens):
                        for l in range(L):
                            e = ids[l][i]
                            x = x + torch.mv(W2[l][e], torch.nn.functional.gelu(torch.mv(W1[l][e], x)))
                            x = x * 0.5
                times[k].append((time.perf_counter() - t0) / a.tokens / L * 1e6)
        sw = {k: float(np.mean([(np.diff(t) != 0).mean() for t in traces[k]])) for k in traces}
        row = dict(expert_mb=round(real_mb, 2), layers=L, experts=a.experts, threads=a.threads,
                   working_set_mb=round(real_mb * a.experts * L, 1),
                   us_per_expert_call={k: round(float(np.median(v)), 1) for k, v in times.items()},
                   switch_rate={k: round(v, 3) for k, v in sw.items()})
        base = row["us_per_expert_call"]["token"]
        row["speedup_vs_token"] = {k: round(base / v, 2) for k, v in row["us_per_expert_call"].items()}
        print(json.dumps(row), flush=True)
        open(a.out, "a").write(json.dumps(row) + "\n")
