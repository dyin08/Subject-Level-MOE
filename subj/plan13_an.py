# plan13 analysis (plan.md, registered 12-10 06:52): equal disk on Wikipedia. The MoE-8 language copies (8 x 2.28M = 18.3M on disk) against
# MoE 88 (18.0M), both told the language, equal steps; and MoE 88 against the MoE 8 generalist. Paired per window; + = first named better.
import numpy as np
from pairlib import load, experts, pair, fmt
R = {}
for sd, p in ((0, "p9w"), (1, "p12w")):
    g88 = load(f"p13w_m88gen_s{sd}"); g8 = load(f"{p}_gen"); e, done = experts(p + "_sub{k}")
    if g88 is None: print(f"seed {sd}: not run"); continue
    print(f"seed {sd}: MoE 8 generalist {g8.mean():.4f} | MoE 88 {g88.mean():.4f} | language copies {np.nanmean(e):.4f}")
    print(f"  MoE 88 vs MoE 8 generalist: {fmt(pair(g88, g8))}   [prediction +0.18 to +0.27]")
    R[sd] = pair(e, g88); print(f"  copies vs MoE 88: {fmt(R[sd])}   [prediction +0.02 to +0.10; win needs +0.03 on 7 of 8, both seeds]")
    from pairlib import REF
    per = [(g88 - e)[REF["subj"] == k].mean() for k in range(8)]; L = "en fr es de it pt nl sv".split()
    print("  per language: " + ", ".join(f"{l} {v:+.3f}" for l, v in zip(L, per)) + f" | {sum(v >= 0.03 for v in per)} of 8 at +0.03 or more | without Swedish {np.mean(per[:7]):+.4f}")
if len(R) == 2: print(f"2-seed mean copies vs MoE 88 {(R[0]['all'] + R[1]['all']) / 2:+.4f}")
