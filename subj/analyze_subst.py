"""Summarise the substitution experiment (runs/subst.jsonl).

Per run:
  acc / experts used in each condition (none, u supplied, v supplied, both) with the router's chosen subset
  A-owner = expert whose removal most reduces how well u = A(a,b) can be decoded; locA = its share of all such
            damage (1 = A's knowledge lives in one expert); same for B / v.
  separate = A-owner and B-owner are different experts
  rescue_A = accuracy regained when u is supplied after removing the A-owner (should be large if that expert's
             contribution is exactly "computing u"); rescue_B likewise.
"""
import json, collections, numpy as np
rows = [json.loads(l) for l in open("runs/subst.jsonl")]
by = collections.defaultdict(list)
for r in rows: by[r["tag"].rsplit("_s", 1)[0]].append(r)
CN = ["none", "u", "v", "both"]


def owner(r, key):
    own = r["ownership"]; K = r["K"]
    drop = np.array([max(0.0, own["all"][key] - own[f"minus_e{x}"][key]) for x in range(K)])
    x = int(drop.argmax())
    return x, float(drop[x] / max(drop.sum(), 1e-9)), float(drop[x])


print(__doc__)
hdr = "  ".join(f"{c:>12s}" for c in CN)
print(f"{'run':10s} {'seed':>4s}  acc / experts used per condition:{'':6s}{hdr}   A-own locA  B-own locB  sep  rescA rescB")
for tag in ("oracle", "sub02", "sub10", "nopen", "nosub"):
    for r in by.get(tag, []):
        bc = r["by_condition"]
        cells = "  ".join(f"{bc[c]['acc']:5.2f} / {bc[c]['experts_used']:3.1f}" for c in CN)
        xa, la, _ = owner(r, "u"); xb, lb, _ = owner(r, "v")
        rs = r["rescue"]
        ra = rs[f"minus_e{xa}"]["u"] - rs[f"minus_e{xa}"]["none"]; rb = rs[f"minus_e{xb}"]["v"] - rs[f"minus_e{xb}"]["none"]
        print(f"{tag:10s} {r['seed']:4d}  {'':33s}{cells}   e{xa}   {la:4.2f}  e{xb}   {lb:4.2f}  {'yes' if xa != xb else 'NO ':3s}  {ra:+.2f} {rb:+.2f}")
print("\nSubsets chosen (expert on/off pattern e0..e3, most common) per condition:")
for tag in ("oracle", "sub02", "sub10", "nopen", "nosub"):
    for r in by.get(tag, []):
        print(f"  {tag:8s} s{r['seed']}: " + "  ".join(f"{c}:{r['by_condition'][c]['top_subsets'][0][0]}({r['by_condition'][c]['top_subsets'][0][1]:.2f})" for c in CN))
