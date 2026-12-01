# Where does a model trained with its shelf differ from the ordinary model? Per bucket of validation targets (what the shelf has for the
# target's context): the two models' own loss, and their loss with the shelf blended in (same cross-fitted blend as lib_h2h.py).
import numpy as np, sys
import shelf
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(","); TR = [np.load(f"data/{s}_train.npy").astype(np.int64) for s in S]
SH = shelf.build(TR, S, "shelf"); NAME = {-1: "nothing on the shelf", 1: "2-token context, seen 2-4x", 2: "2-token context, seen 5+x", 4: "4-token, 2-4x", 5: "4-token, 5+x", 7: "8-token, 2-4x", 8: "8-token, 5+x"}
for a, b in [v.split(">") for v in sys.argv[1:]]:
    za, zb = np.load(f"tokloss/lib_{a}.npz"), np.load(f"tokloss/lib_{b}.npz"); x = za["x"].astype(np.int64); N, T1 = x.shape
    assert np.array_equal(x, zb["x"])
    bk, ps = shelf.feats(x, np.repeat(za["subj"][:, :1].astype(np.int64), T1, 1), np.tile(np.arange(T1), (N, 1)), SH)
    la, lb = za["loss"].astype(np.float64), zb["loss"].astype(np.float64); oa, wa = shelf.blend(la, bk, ps); ob, wb = shelf.blend(lb, bk, ps)
    print(f"\n{a} (ordinary)  vs  {b} (trained with the shelf)")
    print(f"{'targets where the shelf has':28} {'share':>6} | {'alone: ordinary':>15} {'with-shelf-trained':>19} | {'+shelf: ordinary':>16} {'with-shelf-trained':>19} | blend weight: ordinary, trained")
    for k in (-1, 1, 2, 4, 5, 7, 8):
        m = bk == k; w1 = np.mean([w for (bb, f), w in wa.items() if bb == k]) if k > 0 else 0; w2 = np.mean([w for (bb, f), w in wb.items() if bb == k]) if k > 0 else 0
        print(f"{NAME[k]:28} {100 * m.mean():5.1f}% | {la[m].mean():15.3f} {lb[m].mean():19.3f} | {oa[m].mean():16.3f} {ob[m].mean():19.3f} | {w1:.2f}, {w2:.2f}")
    print(f"{'all targets':28} {100.0:5.1f}% | {la.mean():15.4f} {lb.mean():19.4f} | {oa.mean():16.4f} {ob.mean():19.4f} |")
