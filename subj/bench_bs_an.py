# bdepth_q.sh (1): inference time per token by batch size, from runs/bench_bs_{mps,cpu}.jsonl. MoE = faster of its implementations.
import json
for dev in ("mps", "cpu"):
    try: rows = [json.loads(l) for l in open(f"runs/bench_bs_{dev}.jsonl") if l.strip()]
    except FileNotFoundError: print(dev, "missing"); continue
    us = {}
    for r in rows:
        k = (r["batch"], r["arm"].split(" (")[0] if r["arm"].startswith("dense") else " ".join(r["arm"].split()[:2]))
        us[k] = min(us.get(k, 1e18), r["us_per_token"])
    print(f"{'GPU' if dev == 'mps' else 'CPU'}: microseconds per token")
    print("  batch  dense 384   MoE 8   MoE 88   MoE 88 / MoE 8   MoE 8 / dense 384")
    for b in sorted({k[0] for k in us}):
        d, m8, m88 = us.get((b, "dense 384")), us.get((b, "MoE 8")), us.get((b, "MoE 88"))
        print(f"  {b:5d}  {d:9.2f}  {m8:6.2f}  {m88:7.2f}  {m88 / m8:15.2f}  {m8 / d:17.2f}")
