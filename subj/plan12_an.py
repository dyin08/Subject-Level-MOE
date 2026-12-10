# plan12 analysis (plan.md, registered 12-10 02:15): plan 9 on seed 1. Claim A on Wikipedia in 8 languages: MoE-8 language copies against
# the MoE 8 generalist (equal steps, time per token and loaded weights; both told the language). Paired per window; + = copies better.
import numpy as np
from pairlib import load, experts, pair, fmt
gen = load("p12w_gen"); e, done = experts("p12w_sub{k}")
if gen is None or e is None: print("not run"); raise SystemExit
r1 = pair(e, gen); e0, _ = experts("p9w_sub{k}"); r0 = pair(e0, load("p9w_gen"))
print(f"seed 1: generalist {gen.mean():.4f} | language copies {np.nanmean(e):.4f} ({len(done)}/8)")
print(f"  seed 1 copies vs generalist: {fmt(r1)}   [prediction: +0.25 to +0.31, 8 of 8; falsifier below +0.10 or fewer than 7 of 8]")
print(f"  seed 0 copies vs generalist: {fmt(r0)}")
print(f"  2-seed mean {(r0['all'] + r1['all']) / 2:+.4f}")
