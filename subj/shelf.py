# Subject shelves for use while training (SHELFMIX=1 in subj_moe.py) and for checks.
# A shelf = for one subject and one context length n, counts of what followed every n-token context in that subject's training text,
# with contexts seen only once dropped (same pruned shelf as lib_h2h.py). feats() gives, for every target in a batch of windows, what
# the shelf of the target's own subject says: the longest stored context (lengths 8, 4, 2) and the share of its occurrences that were
# followed by the target. For training windows the counts leave out the window's own neighbourhood (R tokens either side), so the shelf
# never "remembers" the very text being predicted and looks to the model the way it will look on unseen text.
import numpy as np, os
from libhash import key1, key2, table, look, B12
NS = (2, 4, 8); NB = len(NS) * 3; GRID = np.arange(0, 0.96, 0.05); M12 = np.uint64(4095)


def build(streams, names, cache):
    """per subject, per length: (context keys, context totals, (context,next) keys, counts), memory-mapped from `cache`"""
    os.makedirs(cache, exist_ok=True); out = []
    for st, nm in zip(streams, names):
        row = []
        for n in NS:
            fs = [os.path.join(cache, f"{nm}_{n}_{k}.npy") for k in ("uc", "tot", "up", "cnt")]
            if not all(os.path.exists(f) for f in fs):
                up, cnt, uc, tot = table(st, n); keep = tot >= 2; pk = np.isin(up >> B12, uc[keep])
                for f, a in zip(fs, (uc[keep], tot[keep], up[pk], cnt[pk])):
                    np.save(f[:-4] + ".tmp.npy", a); os.replace(f[:-4] + ".tmp.npy", f)
            row.append(tuple(np.asarray(np.load(f, mmap_mode="r")) for f in fs))
        out.append(row)
    return out


def _count(sorted_keys, q):
    return np.searchsorted(sorted_keys, q, side="right") - np.searchsorted(sorted_keys, q, side="left")


def feats(x, subj, pos, shelves, streams=None, R=None, debug=None):
    """x, subj, pos: [B, T+1] token, its subject, its position in that subject's stream (a window may be spliced from several places).
    Returns bucket [B, T] (-1 = nothing stored; else 3 * length index + 1 if the context was seen fewer than 5 times, + 2 otherwise)
    and ps [B, T] = share of the stored context's occurrences that were followed by the target, for the targets x[:, 1:].
    R = None: plain lookup (text that is not on the shelf, e.g. validation). R >= 0: leave out everything within R tokens of the
    contiguous piece the target sits in (needs `streams`, the text the shelves were built from)."""
    B, T1 = x.shape; bucket = np.full((B, T1 - 1), -1, np.int64); ps = np.zeros((B, T1 - 1))
    cut = (subj[:, 1:] != subj[:, :-1]) | (pos[:, 1:] != pos[:, :-1] + 1)
    seg = np.concatenate([np.zeros((B, 1), np.int64), np.cumsum(cut, 1)], 1)
    pieces = []
    if R is not None:
        for i in range(B):
            e = np.flatnonzero(cut[i]) + 1; c0 = np.concatenate([[0], e]); c1 = np.concatenate([e, [T1]]) - 1
            pieces += [(i, int(a), int(b)) for a, b in zip(c0, c1)]
    for ni in range(len(NS) - 1, -1, -1):
        n = NS[ni]; h, nxt = key2(x, n); ok = seg[:, n:] == seg[:, :-n]; sj = subj[:, n:]
        tot = np.zeros(h.shape, np.int64); cnt = np.zeros(h.shape, np.int64)
        for r in np.unique(sj[ok]):
            m = ok & (sj == r); uc, tt, up, cc = shelves[int(r)][ni]; q = h[m]
            t_ = look(uc, tt, q).astype(np.int64); c_ = np.zeros(len(q), np.int64); f = t_ > 0
            if f.any(): c_[f] = look(up, cc, (q[f] << B12) | nxt[m][f])
            tot[m] = t_; cnt[m] = c_
        for i, c0, c1 in pieces:                                   # leave the piece's own neighbourhood out of the counts
            if c1 - c0 < n: continue
            js = slice(c0, c1 - n + 1)                             # column j <-> target at window index j + n, context j .. j + n - 1
            f = tot[i, js] > 0
            if not f.any(): continue
            st = streams[int(subj[i, c0])]; a = max(0, int(pos[i, c0]) - R); b = min(len(st), int(pos[i, c1]) + 1 + R)
            k, nx = key1(st[a:b], n); kn = np.sort((k << B12) | nx); q = h[i, js][f] << B12; idx = np.flatnonzero(f) + c0
            tot[i, idx] -= np.searchsorted(kn, q | M12, side="right") - np.searchsorted(kn, q, side="left")   # every continuation of the context
            cnt[i, idx] -= _count(kn, q | nxt[i, js][f])
        match = ok & (tot >= 2) & (bucket[:, n - 1:] < 0)
        bucket[:, n - 1:][match] = (ni * 3 + np.where(tot < 5, 1, 2))[match]; ps[:, n - 1:][match] = cnt[match] / tot[match]
        if debug is not None: debug[n] = (tot.copy(), cnt.copy(), ok.copy())
    return bucket, ps


def blend(loss, bucket, ps):
    """same cross-fitted blend as lib_h2h.py: one weight per bucket, fitted on every other window, scored on the rest"""
    pm = np.exp(-loss); fold = (np.arange(loss.shape[0]) % 2)[:, None] * np.ones_like(loss, int); out = loss.copy(); ws = {}
    for b in range(NB):
        for f in (0, 1):
            tune = (bucket == b) & (fold != f); app = (bucket == b) & (fold == f)
            if tune.sum() < 50 or app.sum() == 0: continue
            sc = [(-np.log((1 - w) * pm[tune] + w * ps[tune] + 1e-30)).mean() for w in GRID]; w = GRID[int(np.argmin(sc))]
            out[app] = -np.log((1 - w) * pm[app] + w * ps[app] + 1e-30); ws[(b, f)] = float(w)
    return out, ws
