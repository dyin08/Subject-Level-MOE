# Per-document validation loss for plan 19 models: 150 SEL documents per arXiv subject (Zach's SEL set, draft split), paired across models.
#   --drop c   GCSR: delete module c (its routing mass and its share of the centering removed).
#   --ban d:k  TOKEN-4: delete the k experts per layer that subject d's training text uses most (their weights set to zero).
import argparse, types, numpy as np, torch, torch.nn.functional as F
from zach_common import L, FGLConfig, FGLModel
from zach_add import patch_new
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--drop", type=int); ap.add_argument("--ban"); ap.add_argument("--per", type=int, default=150); a = ap.parse_args()
dev = torch.device("mps"); ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
mc = FGLConfig.from_dict(ck["mc"]); model = FGLModel(mc, 0).to(dev); model.load_state_dict(ck["model"]); model.eval()
if ck["args"].get("add") in ("new", "replay"): patch_new(model)
if a.drop is not None:
    def sw_drop(self, aa, c=a.drop):
        keep = torch.ones(self.K, device=aa.device); keep[c] = 0; pi = self.pi * keep; pi = pi / pi.sum()
        ak = aa[:, :self.K] * keep; m = ak.sum(-1, keepdim=True)
        return ak - m * pi.view(1, -1), m
    for rb in model.res: rb.spec_weights = types.MethodType(sw_drop, rb)
ev = L.EvalSet("SEL"); sp = ev.split; dom_all = sp.audit_domains()
docs = []
for d in range(5):
    ds = [int(x) for x in ev.docs if dom_all[x] == d]; ds.sort(key=lambda x: L.u_hash("p19", sp.papers[x])); docs += ds[:a.per]
docs = np.array(docs)
if a.ban:
    d_, k_ = map(int, a.ban.split(":")); tr = L.DSplit("main"); td = np.where(tr.audit_domains() == d_)[0][:64]
    cnt = torch.zeros(mc.n_layer - 1, mc.n_experts, device=dev)
    with torch.no_grad():
        for i in range(0, len(td), 4):
            bt = L.to_torch(L.make_batch([[int(x)] for x in td[i:i + 4]], tr, None), dev); inp = {k: bt[k] for k in ("input_ids", "doc_ids", "positions")}
            rec = [r for r in model(inp, {"collect": True})["records"] if "topi" in r]
            for li, r in enumerate(rec): cnt[li] += torch.bincount(r["topi"][bt["doc_ids"] >= 0].reshape(-1), minlength=mc.n_experts).float()
        for li, blk in enumerate(model.blocks[1:]):
            for e in cnt[li].argsort(descending=True)[:k_].tolist(): blk.ffn.experts.w2.data[e] = 0
rows = L.pack_rows(sp.lengths, docs.tolist()); S = np.zeros(len(sp.lengths)); N = np.zeros(len(sp.lengths))
with torch.no_grad():
    for i in range(0, len(rows), 4):
        b = L.make_batch(rows[i:i + 4], sp, None); bt = L.to_torch(b, dev); inp = {k: bt[k] for k in ("input_ids", "doc_ids", "positions")}
        h = model(inp)["hidden"].reshape(-1, mc.d_model); y = bt["targets"].reshape(-1)
        ce = torch.cat([F.cross_entropy(F.linear(h[j:j + 1024], model.tok_emb.weight), y[j:j + 1024], ignore_index=-100, reduction="none") for j in range(0, y.numel(), 1024)]).cpu().numpy()
        g = b["gdoc"].reshape(-1); v = b["targets"].reshape(-1) >= 0
        np.add.at(S, g[v], ce[v]); np.add.at(N, g[v], 1)
dd = dom_all[docs]; np.savez(a.out, docs=docs, dom=dd, loss=S[docs], n=N[docs])
print(a.out, " ".join(f"{n_}:{S[docs][dd == d].sum() / N[docs][dd == d].sum():.4f}" for d, n_ in enumerate(["cs", "math", "physics", "q-bio", "stat"])), flush=True)
