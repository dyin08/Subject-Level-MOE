# plan4_q.sh analysis. Paired per window over the same 1,024 windows, +/- s.e.; + = second arm (walls) better.
# A/C: last-layer walls on real text. B: seeds 0-2 of the two designs that won at maximum conflict (full width, 4 per subject).
import os, numpy as np
def seen_mask(x):
    m = np.zeros((x.shape[0], x.shape[1] - 1), bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(x.shape[1] - 1): m[i, t] = x[i, t + 1] in s; s.add(x[i, t + 1])
    return m
_masks = {}
def pair(a, b, name):
    if not all(os.path.exists(f"tokloss/{k}.npz") for k in (a, b)): print(f"  {name:52} not run"); return None
    A, B = np.load(f"tokloss/{a}.npz"), np.load(f"tokloss/{b}.npz"); x = A["x"]; assert np.array_equal(x, B["x"])
    SEEN = _masks.setdefault((x.shape, x[:3].tobytes()), None)
    if SEEN is None: SEEN = _masks[(x.shape, x[:3].tobytes())] = seen_mask(x)
    d = A["loss"].astype(float) - B["loss"].astype(float); subj = A["subj"][:, 0].astype(int)
    def part(m):
        w = np.array([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()]); return w.mean(), w.std(ddof=1) / np.sqrt(len(w))
    (a_, ae), (n_, ne), (r_, re_) = part(np.ones_like(SEEN)), part(~SEEN), part(SEEN)
    won = sum(d[subj == s].mean() > 0 for s in range(8))
    print(f"  {name:52} all {a_:+.4f} ± {ae:.4f} ({won}/8) | new {n_:+.4f} ± {ne:.4f} | repeated {r_:+.4f} ± {re_:.4f}")
    return a_, n_, r_

print("A/C. Walls (11 private experts per subject) in the last layer only vs flat 88, real text, seed 0")
print("     predictions: Stack Exchange -0.03 to +0.01 (bet -0.01); languages +0.01 to +0.03 (bet +0.02)")
pair("rse_flat_glast", "rse_grp_glast", "Stack Exchange tiny (walls in layer 1 of 2)")
pair("rwkm_flat_glast", "rwkm_grp_glast", "languages mid size (walls in layer 2 of 3)")
pair("rse_flat_shexp", "rse_grp_shexp", "reference: Stack Exchange, walls + shared expert")
pair("rwkm_flat_shexp", "rwkm_grp_shexp", "reference: languages, walls + shared expert")

print("\nB. Seeds, full width 2L, 32 experts (4 per subject), CONFLICT=3796")
print("   predictions: each design beats its flat rival on every seed; means +0.05 ± 0.02 (shared expert), +0.04 ± 0.02 (last layer)")
out = {"sh": [], "gl": [], "sh_vs_plain": []}
for s in (0, 1, 2):
    print(f" seed {s}")
    r = pair(f"fx32l2sh_flat_c3796_s{s}", f"fx32l2sh_groups_c3796_s{s}", "walls + shared expert vs flat + shared expert")
    if r: out["sh"].append(r)
    r = pair(f"fx32l2_flat_c3796_s{s}", f"fx32l2g1_groups_c3796_s{s}", "last-layer walls vs plain flat")
    if r: out["gl"].append(r)
    r = pair(f"fx32l2_flat_c3796_s{s}", f"fx32l2sh_groups_c3796_s{s}", "walls + shared expert vs plain flat")
    if r: out["sh_vs_plain"].append(r)
    pair(f"fx32l2_flat_c3796_s{s}", f"fx32l2sh_flat_c3796_s{s}", "(flat + shared expert vs plain flat)")
print(" combination, seed 0: last-layer walls + shared expert (additive model predicts +0.02 vs plain flat; above +0.06 = compounding)")
pair("fx32l2_flat_c3796_s0", "fx32l2g1sh_groups_c3796_s0", "last-layer walls + shared expert vs plain flat")
pair("fx32l2sh_flat_c3796_s0", "fx32l2g1sh_groups_c3796_s0", "last-layer walls + shared expert vs flat + shared expert")
pair("fx32l2g1_groups_c3796_s0", "fx32l2g1sh_groups_c3796_s0", "last-layer walls + shared expert vs last-layer walls")
for k, n in (("sh", "walls + shared expert vs flat + shared expert"), ("gl", "last-layer walls vs plain flat"),
             ("sh_vs_plain", "walls + shared expert vs plain flat")):
    if out[k]:
        v = np.array(out[k]); sd = v[:, 0].std(ddof=1) if len(v) > 1 else float("nan")
        print(f"  mean over {len(v)} seeds, {n:46} all {v[:, 0].mean():+.4f} (seed s.d. {sd:.4f}) | new {v[:, 1].mean():+.4f} | repeated {v[:, 2].mean():+.4f}")
