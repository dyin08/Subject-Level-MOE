"""Toy experiments: token-level vs chunk-level routing in a Mixture-of-Experts LM.

Synthetic data: each sequence is a concatenation of segments; each segment is generated
by one of D "domains" (a distinct sparse bigram Markov chain over a shared vocab).
At every position the domain switches with prob 1/seg_len, so seg_len controls how
"chunky" the latent structure is.

Routers (all causal, top-1, Switch-style gate scaling + load-balance loss):
  dense       : plain FFN with the same active params as one expert
  token       : per-token routing
  chunk_first : fixed chunks of size C; every token in chunk k uses the expert chosen from
                the hidden state of the chunk's FIRST token (causal)
  chunk_lag   : chunk k routed by the mean hidden state of chunk k-1 (chunk 0 -> first token)
  chunk_leak  : chunk routed by the mean of the whole chunk (NON-causal: leaks future; reference only)
"""
import argparse, json, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--router", default="token")
p.add_argument("--chunk", type=int, default=16)
p.add_argument("--seg_len", type=float, default=32)
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--experts", type=int, default=8)
p.add_argument("--domains", type=int, default=8)
p.add_argument("--vocab", type=int, default=64)
p.add_argument("--T", type=int, default=256)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--d", type=int, default=128)
p.add_argument("--hid", type=int, default=256)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--aux", type=float, default=0.01)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--out", default="results.jsonl")
p.add_argument("--dump", default="")
p.add_argument("--setk", type=int, default=2)      # allowed-set size for router=setk
p.add_argument("--rank", type=int, default=8)      # per-expert delta rank for router=lowrank
p.add_argument("--hot_eval", action="store_true")
p.add_argument("--convert_eval", action="store_true")  # post-hoc: rewrite trained experts as mean + rank-r SVD delta  # eval keeping only the hottest hidden units per expert
args = p.parse_args()

import os; dev = os.environ.get("DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(args.seed)

# ---------------- data ----------------
drng = np.random.default_rng(1234)  # domains fixed across runs
TRANS = drng.dirichlet(np.full(args.vocab, 0.1), size=(args.domains, args.vocab))  # [D,V,V]
CUM = TRANS.cumsum(-1)
COND_ENT = -(TRANS * np.log(TRANS + 1e-12)).sum(-1)  # [D,V] entropy of next tok given domain, prev


def sample(n, rng):
    T = args.T + 1
    x = np.zeros((n, T), np.int64); dom = np.zeros((n, T), np.int64)
    dom[:, 0] = rng.integers(args.domains, size=n); x[:, 0] = rng.integers(args.vocab, size=n)
    for t in range(1, T):
        sw = rng.random(n) < 1.0 / args.seg_len
        dom[:, t] = np.where(sw, rng.integers(args.domains, size=n), dom[:, t - 1])
        c = CUM[dom[:, t], x[:, t - 1]]
        x[:, t] = np.minimum((c < rng.random((n, 1))).sum(-1), args.vocab - 1)
    return x, dom


# ---------------- model ----------------
class MoE(nn.Module):
    def __init__(s):
        super().__init__()
        E, d, h = args.experts, args.d, args.hid
        if args.router in ("token2", "hybrid2"):
            h = h // 2  # two active half-width experts = same active compute as one full expert
        if args.router == "lowrank":
            # expert e = shared base + rank-r delta (base reusable across all tokens; deltas are small)
            r = args.rank
            s.w1s = nn.Parameter(torch.randn(d, h) / math.sqrt(d))
            s.w2s = nn.Parameter(torch.randn(h, d) / math.sqrt(h))
            s.a1 = nn.Parameter(torch.randn(E, d, r) / math.sqrt(d)); s.b1 = nn.Parameter(torch.randn(E, r, h) / math.sqrt(r) * 0.5)
            s.a2 = nn.Parameter(torch.randn(E, h, r) / math.sqrt(h)); s.b2 = nn.Parameter(torch.randn(E, r, d) / math.sqrt(r) * 0.5)
        else:
            s.w1 = nn.Parameter(torch.randn(E, d, h) / math.sqrt(d))
            s.w2 = nn.Parameter(torch.randn(E, h, d) / math.sqrt(h))
        s.router = nn.Linear(d, E, bias=False)
        if args.router in ("hybrid_add", "hybrid2", "setk"):
            s.router_c = nn.Linear(d, E, bias=False)
        s.hot = None     # None | ("static", mask[E,h]) | ("oracle", frac)
        s.calib = None   # tensor [E,h] accumulating importance when not None

    def hidden(s, h):
        if args.router == "lowrank":
            base = (h @ s.w1s)[:, :, None]
            return F.gelu(base + torch.einsum("btd,edr,erh->bteh", h, s.a1, s.b1))
        return F.gelu(torch.einsum("btd,edh->bteh", h, s.w1))

    def out(s, a):
        if args.router == "lowrank":
            return a @ s.w2s + torch.einsum("bteh,ehr,erd->bted", a, s.a2, s.b2)
        return torch.einsum("bteh,ehd->bted", a, s.w2)

    def w2_norm(s):  # [E,h] norm of each hidden unit's output row
        if args.router == "lowrank":
            return (s.w2s[None] + torch.einsum("ehr,erd->ehd", s.a2, s.b2)).norm(dim=-1)
        return s.w2.norm(dim=-1)

    def route_inputs(s, h, r=None):
        B, T, d = h.shape; C = args.chunk; r = r or args.router
        if r == "token":
            return h
        nc = T // C
        hc = h.view(B, nc, C, d)
        if r == "chunk_first":
            rep = hc[:, :, 0]
        elif r == "chunk_leak":
            rep = hc.mean(2)
        elif r == "chunk_lag":
            m = hc.mean(2)
            rep = torch.cat([hc[:, :1, 0], m[:, :-1]], 1)
        else:
            raise ValueError(r)
        return rep.unsqueeze(2).expand(B, nc, C, d).reshape(B, T, d)

    @staticmethod
    def aux_loss(idx, probs):
        onehot = F.one_hot(idx, args.experts).float()
        return args.experts * (onehot.mean((0, 1)) * probs.mean((0, 1))).sum()

    def forward(s, h):
        r = args.router
        # dense compute of all experts (toy scale), then select
        a = s.hidden(h)
        cache = {}
        def pick(idx):
            if "Y" not in cache:
                cache["Y"] = s.out(a)
            return cache["Y"].gather(2, idx[..., None, None].expand(*idx.shape, 1, h.shape[-1])).squeeze(2)

        if r == "hybrid_add":
            # chunk-level prior + token-level logits, single top-1 choice
            logits = s.router(h) + s.router_c(s.route_inputs(h, "chunk_first"))
        elif r == "setk":
            # chunk picks an allowed set of k experts (from its first token); each token picks 1 within it
            lc = s.router_c(s.route_inputs(h, "chunk_first"))
            allowed = torch.zeros_like(lc, dtype=torch.bool).scatter(-1, lc.topk(args.setk, -1).indices, True)
            full = s.router(h) + lc
            probs = full.masked_fill(~allowed, float("-inf")).softmax(-1)
            idx = probs.argmax(-1)
            gate = probs.gather(-1, idx[..., None])
            return pick(idx) * gate, s.aux_loss(idx, full.softmax(-1)), idx
        elif r in ("token2", "hybrid2"):
            pt = s.router(h).softmax(-1)
            if r == "token2":
                g, i = pt.topk(2, -1)
                y = pick(i[..., 0]) * g[..., :1] + pick(i[..., 1]) * g[..., 1:]
                return y, s.aux_loss(i[..., 0], pt), i[..., 0]
            # one expert chosen per chunk, one chosen per token (distinct from the chunk's)
            pc = s.router_c(s.route_inputs(h, "chunk_first")).softmax(-1)
            ic = pc.argmax(-1)
            pt_m = pt.masked_fill(F.one_hot(ic, args.experts).bool(), 0)
            it = pt_m.argmax(-1)
            y = pick(ic) * pc.gather(-1, ic[..., None]) + pick(it) * pt.gather(-1, it[..., None])
            return y, s.aux_loss(ic, pc) + s.aux_loss(it, pt), ic
        elif r == "lowrank":
            logits = s.router(h)
        else:
            logits = s.router(s.route_inputs(h))  # constant within chunk for chunk routers
        probs = logits.softmax(-1)
        idx = probs.argmax(-1)
        gate = probs.gather(-1, idx[..., None])
        if s.calib is not None or s.hot is not None:
            imp = a.abs() * s.w2_norm()[None, None]  # [B,T,E,h] contribution size of each unit
            if s.calib is not None:
                sel = F.one_hot(idx, args.experts).float()
                s.calib += torch.einsum("bte,bteh->eh", sel, imp)
            if s.hot is not None:
                kind, v = s.hot
                if kind == "static":
                    a = a * v[None, None]
                else:  # oracle: per token keep its own top-frac units (upper bound for a predictor)
                    k = max(1, int(v * a.shape[-1]))
                    thr = imp.topk(k, -1).values[..., -1:]
                    a = a * (imp >= thr)
                cache.clear()
        return pick(idx) * gate, s.aux_loss(idx, probs), idx


class FFN(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(args.d, args.hid), nn.GELU(), nn.Linear(args.hid, args.d))

    def forward(s, h):
        return s.net(h), h.new_zeros(()), None


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(args.d), nn.LayerNorm(args.d)
        s.attn = nn.MultiheadAttention(args.d, 4, batch_first=True)
        s.ff = FFN() if args.router == "dense" else MoE()

    def forward(s, h, mask):
        x = s.ln1(h)
        h = h + s.attn(x, x, x, attn_mask=mask, need_weights=False)[0]
        y, aux, idx = s.ff(s.ln2(h))
        return h + y, aux, idx


class LM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(args.vocab, args.d); s.pos = nn.Embedding(args.T, args.d)
        s.blocks = nn.ModuleList(Block() for _ in range(args.layers))
        s.lnf = nn.LayerNorm(args.d); s.head = nn.Linear(args.d, args.vocab)

    def forward(s, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = s.emb(x) + s.pos(torch.arange(T, device=x.device))
        auxes, idxs = [], []
        for b in s.blocks:
            h, a, i = b(h, mask); auxes.append(a); idxs.append(i)
        return s.head(s.lnf(h)), sum(auxes), idxs


model = LM().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
rng = np.random.default_rng(args.seed)
t0 = time.time()
for step in range(args.steps):
    xb, _ = sample(args.bs, rng)
    xb = torch.from_numpy(xb).to(dev)
    logits, aux, _ = model(xb[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, args.vocab), xb[:, 1:].reshape(-1))
    opt.zero_grad(); (loss + args.aux * aux).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()

# ---------------- eval ----------------
model.eval()
vx, vdom = sample(1024, np.random.default_rng(999))
losses, idx_all = [], [[] for _ in range(args.layers)]
with torch.no_grad():
    for i in range(0, 1024, 128):
        xb = torch.from_numpy(vx[i:i + 128]).to(dev)
        lg, _, idxs = model(xb[:, :-1])
        losses.append(F.cross_entropy(lg.transpose(1, 2), xb[:, 1:], reduction="none").cpu().numpy())
        for l, ix in enumerate(idxs):
            if ix is not None: idx_all[l].append(ix.cpu().numpy())
L = np.concatenate(losses)                 # [N,T] loss predicting x[t+1]
tgt_dom = vdom[:, 1:]                      # domain generating the target
# Bayes-ish floor: entropy given the true domain (ignores uncertainty about switches)
floor = COND_ENT[tgt_dom, vx[:, :-1]].mean()
# tokens since last domain switch (for target position)
since = np.zeros_like(tgt_dom)
for t in range(1, tgt_dom.shape[1]):
    since[:, t] = np.where(tgt_dom[:, t] == tgt_dom[:, t - 1], since[:, t - 1] + 1, 0)
since[:, 0] = 99
res = dict(vars(args)); res.update(
    val_loss=float(L.mean()), floor=float(floor),
    loss_near_switch=float(L[since < 4].mean()), loss_far=float(L[since >= 16].mean()),
    secs=time.time() - t0)


def nmi(a, b):
    a, b = a.ravel(), b.ravel()
    j = np.histogram2d(a, b, bins=(a.max() + 1, b.max() + 1))[0] / a.size
    pa, pb = j.sum(1), j.sum(0)
    nz = j > 0
    mi = (j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(); hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / max(1e-9, math.sqrt(ha * hb)))


for l in range(args.layers):
    if idx_all[l]:
        ix = np.concatenate(idx_all[l])
        # expert at position t processes input token t; compare with domain of x[t] and of target
        res[f"nmi_dom_L{l}"] = nmi(ix, vdom[:, :-1])
        u = np.bincount(ix.ravel(), minlength=args.experts) / ix.size
        res[f"switch_rate_L{l}"] = float((ix[:, 1:] != ix[:, :-1]).mean())
        res[f"util_ent_L{l}"] = float(-(u[u > 0] * np.log(u[u > 0])).sum() / math.log(args.experts))

if args.hot_eval and args.router in ("token", "lowrank"):
    moes = [b.ff for b in model.blocks]
    with torch.no_grad():
        for m in moes: m.calib = torch.zeros(args.experts, m.w2_norm().shape[-1], device=dev)
        cx, _ = sample(256, np.random.default_rng(4321))
        for i in range(0, 256, 64): model(torch.from_numpy(cx[i:i + 64, :-1]).to(dev))
        ranks = [m.calib.clone() for m in moes]
        for m in moes: m.calib = None

        def eval_loss():
            out = []
            for i in range(0, 1024, 128):
                xb = torch.from_numpy(vx[i:i + 128]).to(dev)
                lg, _, _ = model(xb[:, :-1])
                out.append(F.cross_entropy(lg.transpose(1, 2), xb[:, 1:]).item())
            return float(np.mean(out))
        for frac in (0.5, 0.25, 0.125):
            for m, rk in zip(moes, ranks):
                k = max(1, int(frac * rk.shape[-1]))
                m.hot = ("static", (rk >= rk.topk(k, -1).values[:, -1:]).float())
            res[f"hot_static_{frac}"] = eval_loss()
            for m in moes: m.hot = ("oracle", frac)
            res[f"hot_oracle_{frac}"] = eval_loss()
        for m in moes: m.hot = None
    print("hot:", {k: round(v, 4) for k, v in res.items() if k.startswith("hot_")})

if args.convert_eval and args.router == "token":
    moes = [b.ff for b in model.blocks]
    orig = [(m.w1.data.clone(), m.w2.data.clone()) for m in moes]

    def lowrank_fit(W, r):  # W [E,a,b] -> mean + rank-r delta per expert
        base = W.mean(0, keepdim=True); D = (W - base).cpu()
        if r == 0: return base.expand_as(W).clone()
        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        return base + ((U[..., :r] * S[:, None, :r]) @ Vh[:, :r]).to(W.device)

    def eval_loss2():
        out = []
        with torch.no_grad():
            for i in range(0, 1024, 128):
                xb = torch.from_numpy(vx[i:i + 128]).to(dev)
                lg, _, _ = model(xb[:, :-1])
                out.append(F.cross_entropy(lg.transpose(1, 2), xb[:, 1:]).item())
        return float(np.mean(out))
    for r in (0, 4, 8, 16, 32):
        for m, (w1, w2) in zip(moes, orig):
            m.w1.data = lowrank_fit(w1, r); m.w2.data = lowrank_fit(w2, r)
        res[f"convert_r{r}"] = eval_loss2()
    for m, (w1, w2) in zip(moes, orig):
        m.w1.data = w1; m.w2.data = w2
    print("convert:", {k: round(v, 4) for k, v in res.items() if k.startswith("convert_r")})
if args.dump:
    np.savez(args.dump, **{f"L{l}": np.concatenate(v) for l, v in enumerate(idx_all) if v}, dom=vdom)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                  if k in ("router", "chunk", "seg_len", "seed", "val_loss", "floor", "loss_near_switch",
                           "loss_far", "nmi_dom_L0", "nmi_dom_L1", "util_ent_L1", "switch_rate_L0", "switch_rate_L1", "secs")}))
with open(args.out, "a") as f:
    f.write(json.dumps(res) + "\n")
