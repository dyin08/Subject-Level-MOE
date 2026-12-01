"""Summarize subject-expert runs: quality, routing purity, removal/swap tests, seed consistency."""
import json, math, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
f = sys.argv[1] if len(sys.argv) > 1 else "runs/phase1.jsonl"
rows = [json.loads(l) for l in open(os.path.join(HERE, f))]
SUBJ = rows[0]["subjects"].split(",")


def nmi(a, b):
    na, nb = a.max() + 1, b.max() + 1
    j = np.zeros((na, nb)); np.add.at(j, (a, b), 1); j /= j.sum()
    pa, pb = j.sum(1), j.sum(0); nz = j > 0
    mi = (j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(); hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return mi / max(1e-9, math.sqrt(ha * hb))


L = rows[0]["layers"]
print(f"{'run':16s} {'loss':>6s} {'splice':>6s} {'near':>6s} {'far':>6s} | {'NMI by layer':>23s} {'match':>5s} {'switch':>6s} | "
      f"{'rm own':>6s} {'rm oth':>6s} {'spec':>5s} | {'swap+':>6s}")
for r in sorted(rows, key=lambda r: r["tag"]):
    nm = " ".join(f"{r.get(f'L{l}_nmi', float('nan')):.2f}" for l in range(L))
    g = lambda k, fmt="6.3f": format(r[k], fmt) if isinstance(r.get(k), (int, float)) else " " * int(fmt[0]) + "-"
    print(f"{r['tag']:16s} {r['loss_nat']:6.3f} {r['loss_spliced']:6.3f} {r['loss_sp_near']:6.3f} {r['loss_sp_far']:6.3f} | "
          f"{nm:>23s} {g(f'L{L-1}_matched_acc', '5.2f')} {g(f'L{L-1}_switch_rate')} | "
          f"{g('removal_own')} {g('removal_other')} {g('removal_specificity', '5.1f')} | {g('swap_other_minus_own')}")

# seed consistency: same tokens, do two seeds partition them the same way? (NMI between expert assignments)
print("\nseed consistency (NMI between seed 0 and seed 1 expert assignments, per layer, natural val text)")
for tag in sorted({r["tag"].rsplit("_s", 1)[0] for r in rows}):
    a, b = (os.path.join(HERE, f"runs/{tag}_s{s}.npz") for s in (0, 1))
    if os.path.exists(a) and os.path.exists(b):
        A, B = np.load(a)["nat"], np.load(b)["nat"]
        print(f"  {tag:16s}", " ".join(f"{nmi(A[l].ravel(), B[l].ravel()):.2f}" for l in range(A.shape[0])))

# per-subject detail for chosen runs
for tag in sys.argv[2:]:
    r = next(x for x in rows if x["tag"] == tag)
    print(f"\n== {tag}: last-layer expert x subject (% of each subject's tokens)")
    conf = np.array(r[f"L{L-1}_conf"]); pct = 100 * conf / conf.sum(0, keepdims=True)
    print("        " + " ".join(f"{s[:6]:>6s}" for s in SUBJ))
    for e in range(conf.shape[0]):
        print(f"  exp{e}  " + " ".join(f"{v:6.0f}" for v in pct[e]))
    rem = np.array(r["removal"])
    print("  removal: rows = subject whose experts are removed, cols = loss increase on each subject")
    print("        " + " ".join(f"{s[:6]:>6s}" for s in SUBJ))
    for i, s in enumerate(SUBJ):
        print(f"  {s[:6]:6s}" + " ".join(f"{v:6.3f}" for v in rem[i]))
