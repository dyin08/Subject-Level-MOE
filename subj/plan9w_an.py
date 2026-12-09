# plan9 analysis, claim A on Wikipedia in 8 languages: MoE-8 language experts against the MoE 8 generalist (equal steps, time per
# token and loaded weights; both told the language). Paired per window; + = experts better.
import numpy as np
from pairlib import load, experts, pair, fmt
gen = load("p9w_gen"); e, done = experts("p9w_sub{k}")
if gen is None or e is None: print("not run"); raise SystemExit
print(f"generalist {gen.mean():.4f} | language experts {np.nanmean(e):.4f} ({len(done)}/8)")
print(f"experts vs generalist: {fmt(pair(e, gen))}   [prediction: +0.10 to +0.30, bet +0.20; falsifier below +0.08]")
