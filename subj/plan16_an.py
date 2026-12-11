# plan 16 analysis (plan.md, registered 12-11 11:37): a small GCSR model. 16a deletion by word type; 16b adding philosophy.
# 128 windows per subject; differences per window, +/- s.e. over windows.
import os, numpy as np
SE = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
z = lambda n: np.load(f"tokloss/{n}.npz") if os.path.exists(f"tokloss/{n}.npz") else None
c = np.stack([np.bincount(np.load(f"data/{s}_train.npy"), minlength=4096).astype(float) for s in SE]) + 1
P = c / c.sum(1, keepdims=True); R = P / P.mean(0)[None]
def se(w): return w.std(ddof=1) / np.sqrt(len(w))
print("16a, deleting one subject's GCSR module [predicted: own +0.005 to +0.05; selectivity >= 10; over-used / shared rise >= 2]")
for s in (0, 1):
    b = z(f"p16_gcsr_s{s}"); D = [z(f"p16_gcsr_drop{x}_s{s}") for x in range(8)]
    if b is None or any(d is None for d in D): print(f"  seed {s}: not ready"); continue
    L = b["loss"].astype(float); sub = b["subj"][:, 0].astype(int); y = b["x"][:, 1:]
    own, oth, wt = [], [], []
    for x in range(8):
        assert np.array_equal(D[x]["x"], b["x"]); d = D[x]["loss"].astype(float) - L
        own.append(d[sub == x].mean()); oth.append(d[sub != x].mean())
        r = R[x][y[sub == x]]; dx = d[sub == x]
        wt.append([dx[r >= 2].mean(), dx[(r >= 0.5) & (r < 2)].mean(), dx[r < 0.5].mean()])
    own, oth, wt = np.array(own), np.array(oth), np.array(wt)
    print(f"  seed {s}: own rise {own.mean():+.4f} (range {own.min():+.4f} to {own.max():+.4f}) | others {oth.mean():+.5f} | selectivity {own.mean() / max(oth.mean(), 1e-9):.0f}x"
          f" (per subject {np.median(own / np.maximum(oth, 1e-9)):.0f}x median)")
    print(f"    own rise by word type: over-used {wt[:, 0].mean():+.4f} | shared {wt[:, 1].mean():+.4f} | under-used {wt[:, 2].mean():+.4f} | over-used / shared {wt[:, 0].mean() / wt[:, 1].mean():.1f}")
    print("    per subject own rise: " + ", ".join(f"{SE[x]} {own[x]:+.4f}" for x in range(8)))
print("\n16b, adding philosophy [predicted: new module leaves old subjects unchanged; its gain > label-only and >= half the edit arm's; edit raises biology >= +0.005]")
for s in (0, 1):
    b = z(f"p16_base9_s{s}")
    if b is None: print(f"  seed {s}: not ready"); continue
    L0 = b["loss"].astype(float); sub = b["subj"][:, 0].astype(int); ph, old = sub == 8, sub < 8
    print(f"  seed {s}: before: old {L0[old].mean():.4f}, philosophy {L0[ph].mean():.4f}")
    for arm, lab in (("emb", "label row only"), ("new", "new module"), ("edit", "edit biology's module"), ("rep", "half replay, whole model")):
        a = z(f"p16_ad_{arm}_s{s}")
        if a is None: print(f"    {lab}: not ready"); continue
        assert np.array_equal(a["x"], b["x"]); A = a["loss"].astype(float)
        g = (L0[ph] - A[ph]).mean(1); f = (A[old] - L0[old]).mean(1); bio = (A[sub == 2] - L0[sub == 2]).mean()
        mx = np.abs(A[old] - L0[old]).max()
        print(f"    {lab:26s} philosophy gain {g.mean():+.4f} ± {se(g):.4f} | old subjects {f.mean():+.5f} ± {se(f):.5f} (largest token change {mx:.1e}) | biology {bio:+.4f}"
              f" | gain / forgetting {g.mean() / f.mean() if f.mean() > 1e-6 else float('inf'):.1f}")
