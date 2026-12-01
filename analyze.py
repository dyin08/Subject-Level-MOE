import json, collections, numpy as np
rows = [json.loads(l) for l in open("results.jsonl")]
g = collections.defaultdict(list)
for r in rows:
    name = r["router"] + ("" if r["router"] in ("dense", "token", "token2") else f"-C{r['chunk']}")
    g[(r["seg_len"], name)].append(r)
order = ["dense", "token", "chunk_first-C4", "chunk_first-C16", "chunk_first-C32", "chunk_lag-C16", "chunk_leak-C16", "hybrid_add-C4", "hybrid_add-C16", "token2", "hybrid2-C4", "hybrid2-C16"]
keys = ["val_loss", "loss_near_switch", "loss_far", "nmi_dom_L1", "util_ent_L1"]
for seg in sorted({k[0] for k in g}):
    fl = np.mean([r["floor"] for k, v in g.items() if k[0] == seg for r in v])
    print(f"\n=== seg_len={seg:g}  (domain-known floor {fl:.3f}) ===")
    print(f"{'router':18s} n  " + "  ".join(f"{k:>16s}" for k in keys))
    for name in order:
        v = g.get((seg, name))
        if not v: continue
        cells = []
        for k in keys:
            xs = [r.get(k, np.nan) for r in v]
            cells.append(f"{np.mean(xs):9.4f}±{np.std(xs):.4f}" if not np.isnan(xs[0]) else f"{'-':>16s}")
        print(f"{name:18s} {len(v)}  " + "  ".join(cells))
