# plan11 analysis (plan.md stage 3, registered 12-09 18:20): plan 10 on seed 1. Full copies (2,000 own-subject steps from the seed-1
# 45,000-step base) against the seed-1 generalist +16,000 mixed steps at lr 3e-4. Paired per window; + = subject copies better.
import numpy as np
from pairlib import load, experts, pair, fmt
G1 = load("p11_gen_3e-4")
if G1 is None: print("not run"); raise SystemExit
e1, done = experts("p11_full{k}")
r1 = pair(e1, G1)
print(f"full width MoE 8, seed 1: generalist {G1.mean():.4f} | copies {np.nanmean(e1):.4f} ({len(done)}/8)")
print(f"  seed 1 vs generalist: {fmt(r1)}   [prediction: +0.05 to +0.09, >= 7/8; falsifier below +0.03 or fewer than 7/8]")
e0, _ = experts("p10_full{k}"); r0 = pair(e0, load("p10_gen_3e-4"))
print(f"  seed 0 vs generalist: {fmt(r0)}")
print(f"  2-seed mean {(r0['all'] + r1['all']) / 2:+.4f}")
