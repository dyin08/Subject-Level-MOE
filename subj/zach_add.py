# Adding arXiv q-bio to a small GCSR-SEM-K10 or TOKEN-4 base (plan 19). Builds the grown model and the list of frozen slices.
#   new      GCSR: a 5th module (22 rank units) outside the centering, plus its router row (starts at zero). Trains those only; KL to the new cluster.
#   edit:c   GCSR: retrains module c's units only; routing frozen.
#   replay   GCSR: the 5-module model, every weight trains, half q-bio.
#   newexp   TOKEN-4: 4 new experts (32 -> 36) and their router rows (start at zero). Trains those only.
#   tokreplay TOKEN-4: the 36-expert model, every weight trains, half q-bio.
import types, math, numpy as np, torch
from zach_common import L, FGLConfig, FGLModel

def spec_weights_out(self, a):  # the last module stays outside the centering: old modules keep their own Delta_c
    K = self.K; m_old = a[:, :K - 1].sum(-1, keepdim=True)
    w = torch.cat([a[:, :K - 1] - m_old * self.pi[:K - 1].view(1, -1), a[:, K - 1:K]], 1)
    return w, a[:, :K].sum(-1, keepdim=True)

def patch_new(model):
    for rb in model.res: rb.spec_weights = types.MethodType(spec_weights_out, rb)

def grown(ck, dev, add):
    mc = dict(ck["mc"]); sd = ck["model"]
    if add in ("new", "replay"):
        mc["n_spec"] = 5; mc["pi"] = list(mc["pi"]) + [0.0]
    if add in ("newexp", "tokreplay"):
        mc["n_experts"] = 36
    cfg = FGLConfig.from_dict(mc); model = FGLModel(cfg, 1000).to(dev); cur = model.state_dict(); new = {}
    for k, v in sd.items():
        v = v.to(dev); c = cur[k]
        if v.shape == c.shape: new[k] = v; continue
        t = c.clone()
        if k.endswith(".down"): t[:, :v.shape[1]] = v                       # new rank units: fresh draw (init_std), appended last
        elif k.endswith(".up"): t[:v.shape[0]] = v; t[v.shape[0]:] = 0     # their output rows start at zero
        elif k.endswith(".router.weight") and k.startswith("res."):       # K specialists then null: new row before null, zero
            t.zero_(); t[:v.shape[0] - 1] = v[:-1]; t[-1] = v[-1]
        elif k.endswith(".pi"): t.zero_(); t[:v.shape[0]] = v
        elif k.endswith("experts.w1") or k.endswith("experts.w2"): t[:v.shape[0]] = v
        elif k.endswith("ffn.router.weight"): t.zero_(); t[:v.shape[0]] = v
        else: raise KeyError(k)
        new[k] = t
    model.load_state_dict(new)
    if add in ("new", "replay"): patch_new(model)
    return model, cfg

def build_added(init, add, q4, dev):
    ck = torch.load(init, map_location="cpu", weights_only=False)
    model, cfg = grown(ck, dev, add if not add.startswith("edit") else "edit")
    nd = q4.shape[0]; qtab = None
    if add in ("new", "replay"):
        qtab = np.zeros((nd, 5), dtype=np.float32); qtab[:, :4] = q4
        dom = L.DSplit("main").audit_domains(); qtab[dom == 3] = 0; qtab[dom == 3, 4] = 1
    if add in ("replay", "tokreplay"): return model, cfg, qtab, None
    for p in model.parameters(): p.requires_grad = False
    mask = []
    def only(p, idx, dim):  # train only the given index along dim; everything else is restored after each step
        p.requires_grad = True; fz = torch.ones_like(p, dtype=torch.bool)
        if dim == 0: fz[idx] = False
        else: fz[:, idx] = False
        mask.append((p, fz, p.data[fz].clone()))
    if add == "new" or add.startswith("edit"):
        c = 4 if add == "new" else int(add.split(":")[1]); rg, rs = cfg.r_g, cfg.r_s
        cols = list(range(rg + c * rs, rg + (c + 1) * rs))
        for rb in model.res:
            only(rb.down, cols, 1); only(rb.up, cols, 0)
            if add == "new": only(rb.router.weight, [4], 0)
    if add == "newexp":
        for blk in model.blocks[1:]:
            only(blk.ffn.experts.w1, list(range(32, 36)), 0); only(blk.ffn.experts.w2, list(range(32, 36)), 0); only(blk.ffn.router.weight, list(range(32, 36)), 0)
    return model, cfg, qtab, mask
