# Checks for shelf.py before it is used in training:
#  1. plain lookups reproduce lib_h2h.py's numbers for the tiny dense model (alone 4.1570, with shelf 3.7189);
#  2. the leave-the-neighbourhood-out counts agree with a brute-force recount;
#  3. on training windows with the neighbourhood left out, the shelf looks like it does on validation text (no leak), and how wide the
#     left-out neighbourhood has to be for that;
#  4. cost per training batch.
import numpy as np, time
import shelf
from libhash import key1
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(","); T = 128
TR = [np.load(f"data/{s}_train.npy").astype(np.int64) for s in S]; VA = [np.load(f"data/{s}_val.npy").astype(np.int64) for s in S]
t0 = time.time(); SH = shelf.build(TR, S, "shelf"); print(f"shelves ready in {time.time() - t0:.0f}s", flush=True)

# 1. reproduce lib_h2h
z = np.load("tokloss/lib_tiny_d384.npz"); x = z["x"].astype(np.int64); N = len(x)
sb = np.repeat(z["subj"][:, :1].astype(np.int64), T + 1, 1); ps_ = np.tile(np.arange(T + 1), (N, 1))
bk, pv = shelf.feats(x, sb, ps_, SH); out, ws = shelf.blend(z["loss"].astype(np.float64), bk, pv)
print(f"1. tiny dense 384: alone {z['loss'].mean():.4f}  with shelf {out.mean():.4f}   (lib_h2h.py: 4.1570, 3.7189)")
print("   fitted weights by bucket (length, count level):", {f"{shelf.NS[b // 3]}{'lo' if b % 3 == 1 else 'hi'}": round(np.mean([w for (bb, f), w in ws.items() if bb == b]), 2) for b in (1, 2, 4, 5, 7, 8)})


def sample(streams, n_nat, n_spl, rng, seg_mean=96):  # same recipe as subj_moe.py's natural() and spliced()
    x = np.zeros((n_nat + n_spl, T + 1), np.int64); sb = np.zeros_like(x); ps = np.zeros_like(x)
    for i in range(n_nat):
        s = rng.integers(8); o = rng.integers(len(streams[s]) - T - 1); x[i] = streams[s][o:o + T + 1]; sb[i] = s; ps[i] = np.arange(o, o + T + 1)
    for i in range(n_nat, n_nat + n_spl):
        t, prev = 0, -1
        while t < T + 1:
            s = rng.integers(7); s = s + (s >= prev) if prev >= 0 else rng.integers(8)
            L = min(T + 1 - t, max(16, int(rng.geometric(1 / seg_mean))))
            o = rng.integers(len(streams[s]) - L); x[i, t:t + L] = streams[s][o:o + L]; sb[i, t:t + L] = s; ps[i, t:t + L] = np.arange(o, o + L); t += L; prev = s
    return x, sb, ps


# 2. brute-force recount of the left-out counts
R = 2048; rng = np.random.default_rng(1); x, sb, ps_ = sample(TR, 24, 24, rng); dbg = {}; bk, pv = shelf.feats(x, sb, ps_, SH, TR, R, dbg)
full = {}; bad = 0; tested = 0; kept = 0
for n in shelf.NS:
    tot, cnt, ok = dbg[n]; cand = np.argwhere(ok & np.isin(sb[:, n:], (0, 6))); cand = cand[rng.permutation(len(cand))[:150]]
    for i, j in cand:
        t = j + n; r = int(sb[i, t]); c0 = t; c1 = t
        while c0 > 0 and sb[i, c0 - 1] == r and ps_[i, c0 - 1] == ps_[i, c0] - 1: c0 -= 1
        while c1 < T and sb[i, c1 + 1] == r and ps_[i, c1 + 1] == ps_[i, c1] + 1: c1 += 1
        a = max(0, ps_[i, c0] - R); b = min(len(TR[r]), ps_[i, c1] + 1 + R)
        if (r, n) not in full: full[(r, n)] = key1(TR[r], n)
        kf, nf = full[(r, n)]; q, tg = key1(x[i, t - n:t + 1], n); same = kf == q[0]; jj = np.flatnonzero(same); outside = ~((jj >= a) & (jj < b - n))
        tf = int(same.sum()); tb = int(outside.sum()); cb = int((outside & (nf[jj] == tg[0])).sum())
        want = (tb, cb) if tf >= 2 else (0, 0)                      # contexts seen once in all the text are not on the shelf
        got = (int(tot[i, j]), int(cnt[i, j])) if tf >= 2 else (max(int(tot[i, j]), 0), max(int(cnt[i, j]), 0))
        tested += 1; bad += got != want; kept += tb >= 2
print(f"2. brute-force recount: {tested} targets checked, {bad} disagree; {kept} keep a context after leaving the neighbourhood out")


# 3. does the shelf look the same on training windows (neighbourhood left out) as on validation windows?
def stats(bk, pv):
    row = []
    for b in (7, 8, 4, 5, 1, 2):
        m = bk == b; row.append(f"{100 * m.mean():5.1f}% {pv[m].mean():.3f}")
    return " | ".join(row) + f" | any {100 * (bk >= 0).mean():5.1f}%  mean share on the target {pv.mean():.4f}"
print("3. per bucket: share of targets, mean share of the context's occurrences followed by the target. Buckets: 8-token context seen 2-4x, 5+x | 4-token 2-4x, 5+x | 2-token 2-4x, 5+x")
xv, sv, pvv = sample(VA, 512, 512, np.random.default_rng(2)); bk, pv = shelf.feats(xv, sv, pvv, SH); print("   validation text          ", stats(bk, pv))
xt, st_, pt = sample(TR, 512, 512, np.random.default_rng(3)); bk, pv = shelf.feats(xt, st_, pt, SH); print("   training, nothing left out", stats(bk, pv))
for R in (0, 256, 2048, 16384):
    bk, pv = shelf.feats(xt, st_, pt, SH, TR, R); print(f"   training, R = {R:<13}", stats(bk, pv))
# natural windows only, validation vs training with R = 2048 (spliced windows have short pieces)
bk, pv = shelf.feats(xv[:512], sv[:512], pvv[:512], SH); print("   validation, whole windows ", stats(bk, pv))
bk, pv = shelf.feats(xt[:512], st_[:512], pt[:512], SH, TR, 2048); print("   training R=2048, whole    ", stats(bk, pv))

# 4. cost per training batch (8 whole + 8 spliced windows)
rng = np.random.default_rng(4); ts = []
for it in range(40):
    x, sb, ps_ = sample(TR, 8, 8, rng); t = time.perf_counter(); shelf.feats(x, sb, ps_, SH, TR, 2048); ts.append(time.perf_counter() - t)
print(f"4. shelf features for one training batch: {1000 * np.median(ts[5:]):.1f} ms")
