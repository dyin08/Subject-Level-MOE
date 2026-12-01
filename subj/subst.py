"""Substitution-defined experts (idea 2) in a synthetic world.

World:  u = A(a,b) = (a*b + 3) mod N        ("mechanics": a fact table)
        v = B(c,d) = (c*c + 2*d) mod N      ("probability": another fact table)
        y = (u + v) mod N                   (glue)
Each example comes in one of 4 conditions: nothing supplied | u supplied | v supplied | both supplied
(a,b,c,d are always present; a supplied value replaces the MISSING token in its slot). An irrelevant
"topic word" slot is filled at random (decoy).

Model: backbone = sum of slot embeddings + linear readout (cannot compute A, B or the glue: no nonlinearity).
K experts (MLPs) applied over R=2 residual rounds; a router reads the initial state and picks a SUBSET of
experts (all 2^K subsets enumerated exactly). Loss = sum_S pi(S) [CE_S + lam |S|] (router) and expert training
weighted by pi mixed with a little uniform exploration.

Modes:
  sub    : all 4 conditions, compute penalty lam                     (the proposal)
  nopen  : all 4 conditions, lam = 0                                  (no pressure to drop experts)
  nosub  : only "nothing supplied", penalty lam                       (no substitution signal)
  oracle : fixed subsets by design: none->{0,1,2} u->{1,2} v->{0,2} both->{2}   (roles assigned by hand)

Measures (held-out examples):
  accuracy per condition with the router's chosen subset; subset chosen / experts used per condition
  ownership: after removing expert X (others on, condition none), how well u and v can still be decoded
             (ridge probe, refit) from the hidden state  -> which expert holds A's / B's knowledge
  rescue:    accuracy with all-but-X under: nothing / u / v supplied -> is X's contribution replaced by its result
"""
import argparse, itertools, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="sub")
p.add_argument("--lam", type=float, default=0.02)
p.add_argument("--N", type=int, default=31)
p.add_argument("--K", type=int, default=4)
p.add_argument("--d", type=int, default=96)
p.add_argument("--hid", type=int, default=64)
p.add_argument("--steps", type=int, default=8000)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--explore", type=float, default=0.2)
p.add_argument("--cost_warm", type=float, default=0.0)  # no compute cost for this fraction of training, then ramp over 20%
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="runs/subst.jsonl")
p.add_argument("--tag", default="")
a = p.parse_args()
torch.manual_seed(a.seed); torch.set_num_threads(int(os.environ.get("THREADS", "4")))
N, K, MISS = a.N, a.K, a.N
SUBSETS = torch.tensor(list(itertools.product([0, 1], repeat=K)), dtype=torch.float)  # [2^K, K]
SIZE = SUBSETS.sum(1)
ORACLE = {0: (0, 1, 2), 1: (1, 2), 2: (0, 2), 3: (2,)}  # condition -> experts
ORACLE_IDX = {c: int(np.flatnonzero((SUBSETS.numpy() == np.isin(np.arange(K), s)).all(1))[0]) for c, s in ORACLE.items()}


def sample(n, rng, cond=None):
    x = rng.integers(0, N, (n, 4))
    u = (x[:, 0] * x[:, 1] + 3) % N; v = (x[:, 2] ** 2 + 2 * x[:, 3]) % N; y = (u + v) % N
    if cond is None: cond = rng.integers(0, 4, n) if a.mode != "nosub" else np.zeros(n, int)
    cond = np.broadcast_to(cond, (n,)).copy()
    us = np.where((cond == 1) | (cond == 3), u, MISS); vs = np.where((cond == 2) | (cond == 3), v, MISS)
    topic = rng.integers(0, 8, n)
    slots = np.stack([x[:, 0], x[:, 1], x[:, 2], x[:, 3], us, vs, topic], 1)
    t = lambda z: torch.from_numpy(np.asarray(z)).long()
    return t(slots), t(y), t(cond), t(u), t(v)


class Expert(nn.Module):
    def __init__(s):
        super().__init__(); s.ln = nn.LayerNorm(a.d); s.f = nn.Sequential(nn.Linear(a.d, a.hid), nn.GELU(), nn.Linear(a.hid, a.d))
    def forward(s, h): return s.f(s.ln(h))


class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.ModuleList(nn.Embedding(N + 1, a.d) for _ in range(7))
        s.experts = nn.ModuleList(Expert() for _ in range(K))
        s.router = nn.Linear(a.d, len(SUBSETS))
        s.lnf, s.out = nn.LayerNorm(a.d), nn.Linear(a.d, N)

    def h0(s, slots): return sum(e(slots[:, i]) for i, e in enumerate(s.emb))

    def run(s, slots, masks, keep_hidden=False):
        """masks [M, K] -> logits [M, B, N] (and round-1/2 hidden states)"""
        h = s.h0(slots)[None].expand(len(masks), -1, -1); hs = []
        for r in range(2):
            o = torch.stack([e(h) for e in s.experts], -1)          # [M, B, d, K]
            h = h + (o * masks[:, None, None, :]).sum(-1); hs.append(h)
        lg = s.out(s.lnf(h))
        return (lg, hs) if keep_hidden else lg


model = Model()
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
rng = np.random.default_rng(a.seed); lam = 0.0 if a.mode == "nopen" else a.lam
t0 = time.time()
for step in range(a.steps):
    slots, y, cond, _, _ = sample(a.bs, rng)
    lg = model.run(slots, SUBSETS)                                   # [2^K, B, N]
    ce = F.cross_entropy(lg.permute(1, 2, 0), y[:, None].expand(-1, len(SUBSETS)), reduction="none")  # [B, 2^K]
    if a.mode == "oracle":
        idx = torch.tensor([ORACLE_IDX[int(c)] for c in cond])
        loss = ce.gather(1, idx[:, None]).mean()
    else:
        pi = model.router(model.h0(slots)).softmax(-1)               # [B, 2^K]
        eps = a.explore * max(0.0, 1 - step / (0.6 * a.steps))
        w = ((1 - eps) * pi + eps / len(SUBSETS)).detach()
        lam_t = lam * min(1.0, max(0.0, (step / a.steps - a.cost_warm) / 0.2)) if a.cost_warm > 0 else lam
        loss = (w * ce).sum(1).mean() + (pi * (ce.detach() + lam_t * SIZE)).sum(1).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % 1000 == 0 or step == a.steps - 1:
        print("step", step, "loss", round(loss.item(), 4), "t", round(time.time() - t0, 1), flush=True)

# ---------------- evaluation ----------------
model.eval(); erng = np.random.default_rng(12345); res = dict(vars(a)); CN = ["none", "u", "v", "both"]
ALL = torch.ones(1, K)
with torch.no_grad():
    res["by_condition"] = {}
    for c in range(4):
        slots, y, cond, u, v = sample(4000, erng, c)
        if a.mode == "oracle": ch = torch.full((len(y),), ORACLE_IDX[c])
        else: ch = model.router(model.h0(slots)).argmax(-1)
        lg = model.run(slots, SUBSETS)                                # [2^K, B, N]
        pred = lg.argmax(-1).gather(0, ch[None])[0]
        cnt = np.bincount(ch.numpy(), minlength=len(SUBSETS))
        top = [("".join(str(int(z)) for z in SUBSETS[i].tolist()), round(cnt[i] / cnt.sum(), 3)) for i in np.argsort(-cnt)[:3] if cnt[i]]
        res["by_condition"][CN[c]] = dict(acc=round(float((pred == y).float().mean()), 4),
                                          acc_all_experts=round(float((lg[-1].argmax(-1) == y).float().mean()), 4),
                                          experts_used=round(float(SIZE[ch].mean()), 3), top_subsets=top)
    # ownership: decode u, v from hidden state (condition none) with all experts vs all-but-X, ridge probe refit
    slots, y, cond, u, v = sample(6000, erng, 0)
    masks = torch.cat([ALL, 1 - torch.eye(K)])                       # all, then all-but-X
    lg, hs = model.run(slots, masks, keep_hidden=True)

    def decode(H, target):
        tr, te = slice(0, 4000), slice(4000, None)
        X = torch.cat([H, torch.ones(len(H), 1)], 1); Y = F.one_hot(target, N).float()
        W = torch.linalg.solve(X[tr].T @ X[tr] + 1.0 * torch.eye(X.shape[1]), X[tr].T @ Y[tr])
        return float(((X[te] @ W).argmax(1) == target[te]).float().mean())
    own = {}
    for m in range(len(masks)):
        nm = "all" if m == 0 else f"minus_e{m - 1}"
        own[nm] = {k: round(max(decode(h[m], t) for h in hs), 3) for k, t in (("u", u), ("v", v))}
        own[nm]["acc"] = round(float((lg[m].argmax(-1) == y).float().mean()), 3)
    res["ownership"] = own
    # rescue: all-but-X under nothing / u / v supplied
    resc = {}
    for X in range(K):
        mk = (1 - torch.eye(K))[X:X + 1]
        resc[f"minus_e{X}"] = {CN[c]: round(float((model.run(sample(3000, np.random.default_rng(7), c)[0], mk)[0].argmax(-1)
                                                   == sample(3000, np.random.default_rng(7), c)[1]).float().mean()), 3) for c in (0, 1, 2)}
    res["rescue"] = resc
res["train_secs"] = round(time.time() - t0, 1)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "a") as f: f.write(json.dumps(res) + "\n")
print("RESULT", a.tag, json.dumps({c: (v["acc"], v["experts_used"], v["top_subsets"][0][0]) for c, v in res["by_condition"].items()}))
print("OWN", json.dumps(own)); print("RESCUE", json.dumps(resc))
