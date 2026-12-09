# Shared helpers for the paired analyses from plan 9 on. Every score file (tokloss/<name>.npz) holds per-token validation losses on
# the same windows; differences are taken per window, +/- s.e. over windows. "new" / "repeated": the target has not / has already
# appeared earlier in its window. The first file loaded fixes the windows; every later file must match them.
import os, numpy as np
REF = {}
def seen_mask(x):
    m = np.zeros((x.shape[0], x.shape[1] - 1), bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(x.shape[1] - 1): m[i, t] = x[i, t + 1] in s; s.add(x[i, t + 1])
    return m
def load(n):
    p = f"tokloss/{n}.npz"
    if not os.path.exists(p): return None
    z = np.load(p)
    if not REF: REF.update(x=z["x"], subj=z["subj"][:, 0].astype(int), seen=seen_mask(z["x"]))
    assert np.array_equal(z["x"], REF["x"]), f"{n}: different windows"
    return z["loss"].astype(np.float64)
def experts(fmt, n=8):
    """Each subject's windows scored by that subject's own model (fmt has {k}). Rows of missing subjects are NaN. Returns (losses, done)."""
    parts = {k: load(fmt.format(k=k)) for k in range(n)}; done = [k for k, v in parts.items() if v is not None]
    if not done: return None, []
    e = np.full(parts[done[0]].shape, np.nan)
    for k in done: e[REF["subj"] == k] = parts[k][REF["subj"] == k]
    return e, done
def pair(a, b, rows=None):
    """b - a per window (+ = a better) on the given rows (default: rows where both are scored)."""
    if rows is None: rows = ~np.isnan(a).any(1) & ~np.isnan(b).any(1)
    d = (b - a)[rows]; S = REF["seen"][rows]; sj = REF["subj"][rows]
    w = d.mean(1); part = lambda m: np.mean([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()])
    subs = np.unique(sj)
    return dict(all=w.mean(), se=w.std(ddof=1) / np.sqrt(len(w)), won=int(sum(w[sj == q].mean() > 0 for q in subs)), n=len(subs),
                new=part(~S), rep=part(S))
def fmt(r): return f"{r['all']:+.4f} ± {r['se']:.4f} ({r['won']}/{r['n']}) | new {r['new']:+.4f} | repeated {r['rep']:+.4f}"
