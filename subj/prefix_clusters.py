"""Document-memory clusters: for every token, the cluster of its document SO FAR (causal, includes text before the
model's 256-token window).

Feature at position t = mean over tokens of the same document up to and including t of z[token], where
z = idf[token] * proj[token] (fixed 128-d tf-idf word vectors from clusters/kmeans.npz, fitted on training windows only).
A streaming model keeps this as a running sum: 128 adds per token. Clusters: balanced spherical k-means on a sample of
training positions; centres/bias are then fixed.

Writes clusters/{name}_{subject}_{split}_tok.npy (uint8 cluster per token, aligned with data/{subject}_{split}.npy),
plus clusters/{name}.npz and prints how well clusters match subjects at different depths into the document.
Usage: python3 prefix_clusters.py --K 8 --name pfx8
"""
import argparse, json, os, numpy as np
from scipy.optimize import linear_sum_assignment

p = argparse.ArgumentParser()
p.add_argument("--K", type=int, default=8)
p.add_argument("--name", default="pfx8")
p.add_argument("--sample", type=int, default=300000)
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); CL = os.path.join(HERE, "clusters")
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
EOS = json.load(open(os.path.join(DATA, "meta.json")))["eos"]
km = np.load(os.path.join(CL, "kmeans.npz"))
Z = (km["idf"][:, None] * km["proj"]).astype(np.float32)  # [V, 128]
rng = np.random.default_rng(0)


def doc_features(arr, positions=None):
    """yield (start, end, feats[end-start, 128]) per document; feats[t] = mean z over doc tokens [start, start+t]"""
    ends = np.flatnonzero(arr == EOS)
    starts = np.r_[0, ends + 1]; stops = np.r_[ends + 1, len(arr)]
    for s, e in zip(starts, stops):
        if e <= s: continue
        cs = np.cumsum(Z[arr[s:e]], 0)
        yield s, e, cs / np.arange(1, e - s + 1, dtype=np.float32)[:, None]


# 1. sample training positions -> fit balanced spherical k-means
X, ys, depth = [], [], []
per = a.sample // len(SUBJ)
for i, s in enumerate(SUBJ):
    arr = np.load(os.path.join(DATA, f"{s}_train.npy")).astype(np.int64)
    pick = np.sort(rng.choice(len(arr), per, replace=False))
    for st, en, f in doc_features(arr):
        lo, hi = np.searchsorted(pick, [st, en])
        if hi > lo: idx = pick[lo:hi]; X.append(f[idx - st]); depth += (idx - st).tolist(); ys += [i] * len(idx)
X = np.concatenate(X); ys = np.array(ys); depth = np.array(depth)
mu = X.mean(0); nrm = lambda F: (F - mu) / np.maximum(1e-9, np.linalg.norm(F - mu, axis=1, keepdims=True))
Xn = nrm(X)


def balance(S, iters=300):
    b = np.zeros(S.shape[1])
    for i in range(iters):
        c = np.bincount((S - b).argmax(1), minlength=S.shape[1]) / len(S); b += 0.05 * (c - 1 / S.shape[1]) * (1 - i / iters)
    return b


cent = Xn[rng.choice(len(Xn), a.K, replace=False)]
for it in range(30):
    Sc = Xn @ cent.T; asg = (Sc - balance(Sc, 150)).argmax(1)
    cent = np.stack([Xn[asg == k].mean(0) for k in range(a.K)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
bias = balance(Xn @ cent.T)
np.savez(os.path.join(CL, a.name + ".npz"), kind="prefix", mu=mu, centers=cent.astype(np.float32), bias=bias.astype(np.float32))


def nmi_acc(asg, y, K):
    conf = np.zeros((K, len(SUBJ))); np.add.at(conf, (asg, y), 1)
    j = conf / conf.sum(); pa, pb = j.sum(1), j.sum(0); nz = j > 0
    mi = (j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])).sum(); h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    r, c = linear_sum_assignment(-conf) if K >= len(SUBJ) else ([], [])
    return round(float(mi / np.sqrt(h(pa) * h(pb))), 3)


# 2. label every token of every stream
for split in ("train", "val"):
    Ys, As, Ds = [], [], []
    for i, s in enumerate(SUBJ):
        arr = np.load(os.path.join(DATA, f"{s}_{split}.npy")).astype(np.int64)
        lab = np.zeros(len(arr), np.uint8)
        for st, en, f in doc_features(arr):
            lab[st:en] = ((nrm(f) @ cent.T) - bias).argmax(1)
            if split == "val":
                take = np.arange(st, en, 7); As.append(lab[take]); Ys.append(np.full(len(take), i)); Ds.append(take - st)
        np.save(os.path.join(CL, f"{a.name}_{s}_{split}_tok.npy"), lab)
    if split == "val":
        A, Y, D = np.concatenate(As), np.concatenate(Ys), np.concatenate(Ds)
        print("val subject NMI of document-memory clusters, all positions:", nmi_acc(A, Y, a.K))
        for lo, hi in ((0, 16), (16, 64), (64, 256), (256, 10 ** 9)):
            m = (D >= lo) & (D < hi)
            print(f"   tokens {lo:4d}-{hi if hi < 10**9 else 'end':>4} into the document: NMI {nmi_acc(A[m], Y[m], a.K)}  ({m.mean():.0%} of tokens)")
        print("   cluster sizes", np.bincount(A, minlength=a.K).tolist())
