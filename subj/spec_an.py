# Where do walls win and lose on real text? Split target tokens by how subject-specific the target id is.
# Specificity of token id v = max over subjects s of p(s | v), with p(s | v) from each subject's training frequency of v (subjects
# weighted equally): 1/8 = used equally by every subject, 1 = used by one subject only.
# Also split by repeated / new (target already in the window). Paired walls - flat per token, + = walls better.
import os, sys, numpy as np
SETS = {"se": ("data", "math,physics,biology,chemistry,cs,law,history,cooking"), "wiki": ("data_wiki", "en,fr,es,de,it,pt,nl,sv")}
PAIRS = [("se", "rse_flat_shexp", "rse_grp_shexp", "Stack Exchange tiny, walls + shared expert"),
         ("se", "rse_flat_glast", "rse_grp_glast", "Stack Exchange tiny, last-layer walls"),
         ("wiki", "rwkm_flat_shexp", "rwkm_grp_shexp", "languages mid size, walls + shared expert"),
         ("wiki", "rwkm_flat_glast", "rwkm_grp_glast", "languages mid size, last-layer walls")]
BINS = [0.125, 0.25, 0.5, 0.75, 0.95, 1.0001]
_spec = {}
def spec(name):
    if name not in _spec:
        d, subs = SETS[name]; V = 4096
        f = np.stack([np.bincount(np.load(f"{d}/{s}_train.npy").astype(np.int64), minlength=V)[:V] for s in subs.split(",")]).astype(float)
        f = f / f.sum(1, keepdims=True)                      # per-subject frequency
        p = f / np.maximum(f.sum(0, keepdims=True), 1e-30)   # p(s | v), equal subject weights
        _spec[name] = (p.max(0), f.mean(0))
    return _spec[name]
for ds, a, b, title in PAIRS:
    if not all(os.path.exists(f"tokloss/{k}.npz") for k in (a, b)): print(f"{title}: not run\n"); continue
    A, B = np.load(f"tokloss/{a}.npz"), np.load(f"tokloss/{b}.npz"); x = A["x"]; assert np.array_equal(x, B["x"])
    y = x[:, 1:]; d = A["loss"].astype(float) - B["loss"].astype(float)
    seen = np.zeros_like(y, bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(y.shape[1]): seen[i, t] = y[i, t] in s; s.add(y[i, t])
    sp, fr = spec(ds); S = sp[y]
    print(f"{title}: all {d.mean():+.4f} | tokens with specificity >= 0.5: {(S >= 0.5).mean():.1%}")
    print(f"   specificity bin   share   walls-flat all    new        repeated   (flat loss)")
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (S >= lo) & (S < hi)
        if m.sum() < 200: continue
        nm, rm = m & ~seen, m & seen
        f = lambda mm: f"{d[mm].mean():+.4f}" if mm.sum() > 100 else "   n/a "
        print(f"   [{lo:.3f}, {min(hi, 1):.3f})    {m.mean():5.1%}   {f(m)}        {f(nm)}    {f(rm)}    ({A['loss'][m].astype(float).mean():.3f})")
    print(f"   share of the total gap from tokens with specificity >= 0.5: {(d * (S >= 0.5)).sum() / d.sum():+.0%}\n")
