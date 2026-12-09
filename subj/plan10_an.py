# plan10 analysis (plan.md stage 3): full width, MoE 8. Full copies and the plan-8 part against the generalist given the same extra
# steps (its better lr). Paired per window; + = subject-level arm better. Usage: python3 plan10_an.py <part>.
import sys, numpy as np
from pairlib import load, experts, pair, fmt
part = sys.argv[1] if len(sys.argv) > 1 else "trunk"
base = load("p10_base"); gens = {lr: v for lr in ("1e-3", "3e-4") if (v := load(f"p10_gen_{lr}")) is not None}
if not gens: print("not run"); raise SystemExit
lr = min(gens, key=lambda k: gens[k].mean()); G = gens[lr]
print(f"full width MoE 8: base (45,000 steps) {base.mean():.4f} | generalist +16,000: " + ", ".join(f"lr {k} {v.mean():.4f}" for k, v in gens.items()))
gain = {}
for p, pred in (("full", "+0.04 to +0.10; falsifier below +0.03"), (part, "same share of the full copies' gain as on the tiny model, within 15 points")):
    e, done = experts(f"p10_{p}" + "{k}")
    if e is None: print(f"  {p}: not run"); continue
    r = pair(e, G); gain[p] = r["all"]
    print(f"  {p:5} {np.nanmean(e):.4f} ({len(done)}/8) vs generalist: {fmt(r)}   [prediction: {pred}]")
if len(gain) == 2 and gain["full"] > 0: print(f"  share of the full copies' gain kept by {part}: {100 * gain[part] / gain['full']:.0f}%")
