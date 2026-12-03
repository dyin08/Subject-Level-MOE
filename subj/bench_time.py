# Inference time per token for the three families, random weights (time does not depend on trained values).
# dense hid H | per-token top-1 MoE with E experts (best of two implementations) | subject model = dense hid 384 picked once per document.
import torch, torch.nn as nn, torch.nn.functional as F, time, sys, json, statistics, math
import os
d, L, heads, T, V, HID = int(os.environ.get("BD", 128)), int(os.environ.get("BL", 2)), 4, int(os.environ.get("BT", 128)), 4096, int(os.environ.get("BH", 384))
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
class Dense(nn.Module):
    def __init__(s, hid): super().__init__(); s.a = nn.Linear(d, hid); s.b = nn.Linear(hid, d)
    def forward(s, h): return s.b(F.gelu(s.a(h)))
class MoE(nn.Module):
    def __init__(s, E, mode):
        super().__init__(); s.E, s.mode = E, mode
        s.r = nn.Linear(d, E); s.w1 = nn.Parameter(torch.randn(E, d, HID) * .02); s.w2 = nn.Parameter(torch.randn(E, HID, d) * .02)
    def forward(s, h):
        sh = h.shape; x = h.reshape(-1, d); e = s.r(x).argmax(-1)
        if s.mode == "gather": return torch.bmm(F.gelu(torch.bmm(x[:, None], s.w1[e])), s.w2[e]).reshape(sh)
        if s.mode in ("capacity", "padded"):  # sort tokens by expert, one batched matmul over all experts
            N = x.shape[0]; order = torch.argsort(e); ids = e[order]
            counts = torch.zeros(s.E, dtype=torch.long, device=x.device).scatter_add_(0, e, torch.ones_like(e))  # no host sync
            rank = torch.arange(N, device=x.device) - (torch.cumsum(counts, 0) - counts)[ids]
            # capacity: fixed slots per expert (1.25x the mean), overflow dropped, no host sync at all (standard top-1 MoE serving);
            # padded: every expert padded to the busiest one, as in subj_moe.py training (one host sync per layer)
            C = math.ceil(1.25 * N / s.E) if s.mode == "capacity" else int(counts.max())
            rc = rank.clamp(max=C)
            buf = x.new_zeros(s.E, C + 1, d).index_put((ids, rc), x[order])
            ob = torch.bmm(F.gelu(torch.bmm(buf, s.w1)), s.w2)[ids, rc] * (rank < C).unsqueeze(1)
            return torch.empty_like(x).index_put((order,), ob).reshape(sh)
        out = torch.empty_like(x)
        for j in e.unique().tolist():
            m = (e == j).nonzero()[:, 0]; out[m] = F.gelu(x[m] @ s.w1[j]) @ s.w2[j]
        return out.reshape(sh)
class Block(nn.Module):
    def __init__(s, ff): super().__init__(); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.q = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.ff = ff
    def forward(s, h):
        B, T_, _ = h.shape; q, k, v = s.q(s.n1(h)).view(B, T_, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
        h = h + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T_, d))
        return h + s.ff(s.n2(h))
class LM(nn.Module):
    def __init__(s, mk): super().__init__(); s.emb = nn.Embedding(V, d); s.pos = nn.Embedding(T, d); s.bl = nn.ModuleList(Block(mk()) for _ in range(L)); s.n = nn.LayerNorm(d)
    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.bl: h = b(h)
        return s.n(h) @ s.emb.weight.T
def bench(mk, B):
    m = LM(mk).to(dev).eval(); x = torch.randint(V, (B, T), device=dev); ts = []
    with torch.no_grad():
        for i in range(25):
            t = time.perf_counter(); y = m(x); y.sum().item(); ts.append(time.perf_counter() - t)
    return statistics.median(ts[5:]) / (B * T) * 1e6   # microseconds per token
arms = [(f"dense {HID*k}", lambda k=k: Dense(HID*k)) for k in (1, 2, 4, 8)]
for E in [int(v) for v in os.environ.get("BE", "8,88").split(",")]:   # BE: expert counts (11 = one subject's walled group served alone)
    for mode in os.environ.get("BMODES", "dispatch,gather").split(","): arms.append((f"MoE {E} {mode}", lambda E=E, mode=mode: MoE(E, mode)))
for B in [int(b) for b in os.environ.get("BB", "1,16").split(",")]:   # BB=1,16,64,256: batch sizes (default as before)
    for name, mk in arms:
        if "gather" in name and B * T > 2048: continue   # gather copies two weight matrices per token: several GB at batch 64+
        us = bench(mk, B); print(json.dumps({"dev": str(dev), "batch": B, "arm": name, "us_per_token": round(us, 2)}), flush=True)
