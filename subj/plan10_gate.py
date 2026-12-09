# plan.md stage 3: which part to make subject-level at full width = the part with the largest gain on MoE 8 in plan 8 (attention,
# word table, trunk or experts; the full copy runs anyway). Exit 1 while plan 8's MoE-8 parts are incomplete. Last line: "PART <name>".
import sys
from pairlib import load, experts, pair
gens = {lr: v for lr in ("1e-3", "3e-4") if (v := load(f"p8_m8_gen_{lr}")) is not None}
res = {}
for p in ("attn", "emb", "trunk", "ffn"):
    e, done = experts(f"p8_m8_{p}" + "{k}")
    if len(done) == 8 and len(gens) == 2: res[p] = pair(e, min(gens.values(), key=lambda v: v.mean()))["all"]
print({p: round(v, 4) for p, v in res.items()})
if len(res) < 4: sys.exit(1)
print("PART", max(res, key=res.get))
