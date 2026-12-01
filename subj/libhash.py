# Shared helpers for the lookup-library probes: hash the previous n tokens into a 52-bit key and count what follows.
import numpy as np
P = np.uint64(1000003); B12 = np.uint64(12); M1 = np.uint64(0xff51afd7ed558ccd); M2 = np.uint64(0xc4ceb9fe1a85ec53); S33 = np.uint64(33)
def _mix(h):  # 64-bit finaliser, so that dropping the low 12 bits does not drop the most recent token
    h = h ^ (h >> S33); h = h * M1; h = h ^ (h >> S33); h = h * M2; h = h ^ (h >> S33)
    return h >> B12
def key1(a, n):  # 1-D token stream -> key of tokens [t-n, t) for t = n..len-1, and the token at t
    a = a.astype(np.uint64); h = np.zeros(len(a) - n, np.uint64)
    for j in range(n): h = h * P + a[j:len(a) - n + j] + np.uint64(1)
    return _mix(h), a[n:]
def key2(x, n):  # [N, T+1] windows -> keys [N, T+1-n] for targets t = n..T, and the targets
    x = x.astype(np.uint64); T1 = x.shape[1]; h = np.zeros((len(x), T1 - n), np.uint64)
    for j in range(n): h = h * P + x[:, j:T1 - n + j] + np.uint64(1)
    return _mix(h), x[:, n:]
def table(a, n):  # -> (context,next) keys, their counts, context keys, context totals
    k, nx = key1(a, n); up, cnt = np.unique((k << B12) | nx, return_counts=True)
    uc, st = np.unique(up >> B12, return_index=True)
    return up, cnt.astype(np.uint32), uc, np.add.reduceat(cnt, st).astype(np.uint32)
def look(keys, vals, q):
    pos = np.searchsorted(keys, q); pos[pos == len(keys)] = 0
    return np.where(keys[pos] == q, vals[pos], 0)
if __name__ == "__main__":  # self-check: distinct contexts get distinct keys; the last token matters
    rng = np.random.default_rng(0); a = rng.integers(0, 4096, 200000)
    for n in (1, 2, 3, 8):
        k, _ = key1(a, n); ctxs = np.stack([a[j:len(a) - n + j] for j in range(n)], 1)
        print(n, "unique contexts", len(np.unique(ctxs, axis=0)), "unique keys", len(np.unique(k)))
    b = a.copy(); b[7] += 1; print("changing only the last context token changes the key:", key1(a[:9], 8)[0][0] != key1(b[:9], 8)[0][0])
