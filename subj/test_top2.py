# Unit test of subj_moe.py's MoE layer: top-2 and top-1 outputs against a hand computation, gradients, balance counts.
import ast, math, os, sys, types, torch, torch.nn as nn, torch.nn.functional as F
src = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "subj_moe.py")).read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "MoE")
args = types.SimpleNamespace(experts=33, d=16, hid=32, delta_rank=0, route="token", edl=0.0, aux=0.01, nudge=0.0, chunk=64)
ns = dict(torch=torch, nn=nn, F=F, math=math, os=os, args=args, FIXED=("label", "doc", "cluster", "randchunk", "randseq"), NCL=8)
exec(compile(ast.Module([cls], []), "MoE", "exec"), ns)
MoE = ns["MoE"]
def manual(m, h, k):
    p = m.router(h).softmax(-1); v, i = p.topk(k, -1)
    if k == 2: v = v / v.sum(-1, keepdim=True)
    out = torch.zeros_like(h)
    for b in range(h.shape[0]):
        for t in range(h.shape[1]):
            for j in range(k):
                e = i[b, t, j]; out[b, t] += v[b, t, j] * (F.gelu(h[b, t] @ m.w1[e]) @ m.w2[e])
    return out
torch.manual_seed(0); ok = True
for unpad, bucket in (("0", "0"), ("3", "0"), ("3", "1")):
    os.environ["UNPAD"], os.environ["BUCKET"] = unpad, bucket
    for k in (1, 2):
        if k == 2: os.environ["TOPK"] = "2"
        else: os.environ.pop("TOPK", None)
        torch.manual_seed(1); m = MoE(); h = torch.randn(3, 7, 16, requires_grad=True); lab = torch.zeros(3, 7, dtype=torch.long)
        out, aux, idx = m(h, lab); ref = manual(m, h, k)
        err = (out - ref).abs().max().item()
        (out.pow(2).sum() + aux).backward()
        p = m.router(h).softmax(-1); top = p.topk(k, -1).indices.reshape(-1, k)
        used = set(top.flatten().tolist()); second = set(top[:, -1].tolist()) if k == 2 else set()
        g1 = m.w1.grad.abs().sum((1, 2))
        miss = [e for e in used if g1[e] == 0]; unused_grad = [e for e in range(33) if e not in used and g1[e] != 0]
        rg = m.router.weight.grad.abs().sum().item()
        print(f"UNPAD={unpad} BUCKET={bucket} top-{k}: max |out - hand| {err:.2e} | experts used {len(used)}, used with zero grad {miss}, unused with grad {unused_grad} | router grad {rg:.3f} | aux {aux.item():.4f}")
        ok &= err < 1e-5 and not miss and not unused_grad and rg > 0
# balance term: with top-2, counts average both choices, so they sum to 1
os.environ["TOPK"], os.environ["BUCKET"] = "2", "0"; torch.manual_seed(2); m = MoE(); h = torch.randn(4, 50, 16)
p = m.router(h).softmax(-1); i2 = p.topk(2, -1).indices
f = (F.one_hot(i2[..., 0], 33).float() + F.one_hot(i2[..., 1], 33).float()).mean((0, 1)) / 2
_, aux, _ = m(h, None); want = 33 * (f * p.mean((0, 1))).sum()
print(f"balance: counts sum {f.sum().item():.4f}, aux {aux.item():.5f} vs hand {want.item():.5f}")
ok &= abs(aux.item() - want.item()) < 1e-5
print("ALL PASS" if ok else "FAIL")
