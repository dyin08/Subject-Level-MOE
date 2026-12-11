# Zach's GCSR-SEM-K10 recipe (bundle code: model, data, semantic q, WSD LR, prior and KL losses, unchanged), retrained small on the Mac.
# Differences, all for time: 4 layers, width 256 (dense 1024, shared 512; experts, ranks 28/22 and losses as in his config), 16 rows of
# 1,024 tokens per step, a few million tokens, prior hold/end at the same fractions of training as his (98 and 293 of 3,871 steps).
# arXiv q-bio (domain 3) is held out of training so it can be added later; its semantic cluster (0, 55% of q-bio's mass) is dropped and
# q is renormalised over the other 4 clusters (K = 4).
# base:  --arm gcsr | token, trains from scratch.   add: --init <base ckpt> --add new|edit:c|newexp|replay|tokreplay, trains on q-bio.
import argparse, json, math, time, sys
import numpy as np, torch, torch.nn.functional as F
from zach_common import R, L, FGLConfig, FGLModel
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="gcsr"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tokens", type=float, default=6e6)
ap.add_argument("--rows", type=int, default=16); ap.add_argument("--micro", type=int, default=4); ap.add_argument("--save", required=True)
ap.add_argument("--init"); ap.add_argument("--add"); ap.add_argument("--lr", type=float); ap.add_argument("--log_every", type=int, default=20)
a = ap.parse_args()
HOLD, DROP_CL = 3, 0
dev = torch.device("mps"); torch.manual_seed(a.seed)
zc = json.loads((R / "configs/fstr-gcsr-large-v1/C1/C1_GCSR-SEM-K10_s0.json").read_text()); t = dict(zc["train"])
if a.lr: t["lr"], t["min_lr"] = a.lr, a.lr / 10
SMALL = dict(n_layer=4, d_model=256, n_head=4, dense_ffn=1024, shared_ffn=512, base_shared_ffn=512)
split = L.DSplit("main"); dom = split.audit_domains()
q5 = L.load_q("SEM"); keep_cl = [c for c in range(5) if c != DROP_CL]
q4 = q5[:, keep_cl]; q4 = q4 / q4.sum(1, keepdims=True)
pi5 = np.array(L.load_pi()); pi4 = (pi5[keep_cl] / pi5[keep_cl].sum()).tolist()

def plan(docs, budget, seed, newp=None, new_docs=None):
    steps, tot, e = [], 0, 0
    while tot < budget:
        rng = np.random.default_rng([seed, 7, e])
        if newp is None: order = rng.permutation(docs)
        else:  # replay: interleave new-subject and old documents at share newp of documents
            n_new = int(len(docs) * newp / (1 - newp)); order = rng.permutation(np.concatenate([docs, rng.choice(new_docs, n_new)]))
        rows = L.pack_rows(split.lengths, order.tolist())
        for s in range(0, len(rows) - a.rows + 1, a.rows):
            if tot >= budget: break
            rr = rows[s:s + a.rows]; steps.append(rr); tot += int(sum(split.lengths[d] - 1 for r in rr for d in r))
        e += 1
    return steps

old_docs = np.where(dom != HOLD)[0]; new_docs = np.where(dom == HOLD)[0]
if a.init is None:  # base model
    mc = FGLConfig.from_dict({**zc["model"], **SMALL, "arm_kind": a.arm, "n_spec": 4, "pi": pi4} if a.arm == "gcsr" else {**zc["model"], **SMALL, "arm_kind": "token", "r_s": 0, "r_g": 0})
    model = FGLModel(mc, a.seed).to(dev); steps = plan(old_docs, a.tokens, a.seed); qtab = q4 if a.arm == "gcsr" else None
    train_mask = None
else:
    from zach_add import build_added
    model, mc, qtab, train_mask = build_added(a.init, a.add, q4, dev)
    if a.add in ("replay", "tokreplay"): steps = plan(old_docs, a.tokens, a.seed + 100, newp=0.5, new_docs=new_docs)
    else: steps = plan(new_docs, a.tokens, a.seed + 100)
if qtab is not None: L.K = qtab.shape[1]  # make_batch sizes q by this module constant
n = len(steps); prior = {"beta0": 1.0, "hold_steps": round(n * 98 / 3871), "end_steps": max(round(n * 293 / 3871), round(n * 98 / 3871) + 1)} if (a.init is None and mc.has_res) else None
kl_on = mc.has_res and (a.init is None or a.add in ("new", "replay"))
params = [p for p in model.parameters() if p.requires_grad]
dec = [p for p in params if p.dim() >= 2]; nod = [p for p in params if p.dim() < 2]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": t["weight_decay"]}, {"params": nod, "weight_decay": 0.0}], lr=t["lr"], betas=tuple(t["betas"]), eps=1e-8)
print(f"{a.save}: {n} steps, {a.rows} rows/step, prior {prior}, kl {kl_on}, trainable {sum(p.numel() for p in params)}, params {model.param_counts()}", flush=True)
t0 = time.time(); model.train()
for step in range(n):
    lr = L.lr_at(step, n, t)
    for g in opt.param_groups: g["lr"] = lr
    beta = L.beta_at(0, prior, step) if prior else 0.0
    rows = steps[step]; nv = int(sum(split.lengths[d] - 1 for r in rows for d in r)); lm_tot = 0.0
    for m0 in range(0, len(rows), a.micro):
        bt = L.to_torch(L.make_batch(rows[m0:m0 + a.micro], split, qtab if (beta > 0 or kl_on) else None), dev)
        inp = {k: bt[k] for k in ("input_ids", "doc_ids", "positions")}
        if beta > 0: inp["qprior"], inp["beta"] = bt["qprior"], torch.tensor(beta, device=dev)
        elif kl_on: inp["qprior"] = bt["qprior"]
        out = model(inp, {"kl": kl_on}); h = out["hidden"].reshape(-1, mc.d_model); y = bt["targets"].reshape(-1)
        lm = sum(F.cross_entropy(F.linear(h[i:i + 1024], model.tok_emb.weight), y[i:i + 1024], ignore_index=-100, reduction="sum") for i in range(0, y.numel(), 1024))
        acc = math.ceil(len(rows) / a.micro)
        loss = lm / nv + (t["aux_coeff"] * out["aux"] + t["z_coeff"] * out["z"]) / acc
        if mc.has_res:
            loss = loss + (zc["alpha_res"] * out["aux_res"] + zc["lam_scale"] * out["scale"]) / acc
            if kl_on: loss = loss + zc["lam_sem"] * out["kl"] / acc
        loss.backward(); lm_tot += float(lm)
    torch.nn.utils.clip_grad_norm_(params, t["clip"])
    opt.step(); opt.zero_grad(set_to_none=True)
    if train_mask:  # frozen slices of partly trained tensors are put back after every step (AdamW decay included)
        with torch.no_grad():
            for p, fz, v in train_mask: p.data[fz] = v
    if step % a.log_every == 0 or step == n - 1:
        print(f"step {step} lm {lm_tot / nv:.4f} lr {lr:.2e} beta {beta:.2f} t {time.time() - t0:.0f} tok/s {sum(split.lengths[d] - 1 for s_ in steps[:step + 1] for r in s_ for d in r) / (time.time() - t0):.0f}", flush=True)
torch.save({"model": model.state_dict(), "mc": mc.to_dict(), "args": vars(a)}, a.save); print("saved", a.save, flush=True)
