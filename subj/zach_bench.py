# Speed and memory check of Zach's exact GCSR-SEM-K10 model (bundle code, unchanged) on the Mac GPU.
import sys, time, os
from pathlib import Path
from zach_common import R, L, FGLConfig, FGLModel
import json, torch, numpy as np
cfg = json.loads((R / "configs/fstr-gcsr-large-v1/C1/C1_GCSR-SEM-K10_s0.json").read_text())
mc = cfg["model"]; mc.update({k: int(v) for k, v in (a.split("=") for a in sys.argv[2:])})
mc = FGLConfig.from_dict(mc); dev = torch.device("mps")
model = FGLModel(mc, 0).to(dev); print("params", model.param_counts(), flush=True)
split = L.DSplit("main"); qtab = L.load_q("SEM")
steps, cum, _ = L.train_plan(0, 2_000_000, split)
rows = int(sys.argv[1]); opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
t0 = None
for it in range(6):
    rr = steps[it][:rows]; bt = L.to_torch(L.make_batch(rr, split, qtab), dev)
    inp = {k: bt[k] for k in ("input_ids", "doc_ids", "positions")}; inp["qprior"] = bt["qprior"]; inp["beta"] = torch.tensor(1.0, device=dev)
    out = model(inp, {"kl": True}); h = out["hidden"].reshape(-1, mc.d_model); y = bt["targets"].reshape(-1)
    nv = (y >= 0).sum(); lm = sum(torch.nn.functional.cross_entropy(torch.nn.functional.linear(h[i:i + 1024], model.tok_emb.weight), y[i:i + 1024], ignore_index=-100, reduction='sum') for i in range(0, y.numel(), 1024)); loss = lm / nv + 0.01 * out["aux"] + 0.0095 * out["kl"]
    loss.backward(); opt.step(); opt.zero_grad(); torch.mps.synchronize()
    if it == 1: t0 = time.time()
    print(it, float(loss), f"{torch.mps.driver_allocated_memory() / 2**30:.2f} GiB", flush=True)
dt = (time.time() - t0) / 4; ntok = rows * 1024
print(f"rows {rows}: {dt:.2f} s/micro-step, {ntok / dt:.0f} tok/s")
