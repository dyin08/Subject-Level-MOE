"""c-BTM-style unsupervised clusters for routing: tf-idf of a token window -> SVD -> balanced spherical k-means.

Writes clusters/{name}.npz with idf [V], proj [V,k], centers [K,k], bias [K] (assignment = argmax(z @ centers.T - bias),
bias chosen so clusters are equal-sized on the training sample, as c-BTM enforces balanced clusters).
  kmeans       : centers from spherical k-means
  randcent     : centers = K random training windows (content-based but unoptimised), same balancing
Also prints how well the clusters recover the true subject on held-out text (never used for fitting).
"""
import argparse, json, os, numpy as np, scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import TruncatedSVD

p = argparse.ArgumentParser()
p.add_argument("--K", type=int, default=8)
p.add_argument("--win", type=int, default=64)
p.add_argument("--per_subj", type=int, default=6000)
p.add_argument("--dim", type=int, default=128)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--suffix", default="")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
os.makedirs(os.path.join(HERE, "clusters"), exist_ok=True)
meta = json.load(open(os.path.join(DATA, "meta.json"))); V = meta["vocab"]
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
rng = np.random.default_rng(a.seed)


def sample(split, n, win):
    X, y = [], []
    for s, name in enumerate(SUBJ):
        st = np.load(os.path.join(DATA, f"{name}_{split}.npy")).astype(np.int64)
        o = rng.integers(len(st) - win, size=n)
        X.append(st[o[:, None] + np.arange(win)]); y += [s] * n
    return np.concatenate(X), np.array(y)


def counts(X):
    r = np.repeat(np.arange(len(X)), X.shape[1])
    return sp.csr_matrix((np.ones(X.size), (r, X.ravel())), shape=(len(X), V))


def embed(C, idf, proj):
    C = C.copy(); C.data = np.log1p(C.data); Z = (C.multiply(idf[None])).tocsr()
    Z = Z.multiply(1 / np.maximum(1e-9, np.sqrt(Z.multiply(Z).sum(1)))).tocsr() @ proj
    return Z / np.maximum(1e-9, np.linalg.norm(Z, axis=1, keepdims=True))


def balance(S, iters=500):
    b = np.zeros(S.shape[1])
    for i in range(iters):
        c = np.bincount((S - b).argmax(1), minlength=S.shape[1]) / len(S)
        b += 0.05 * (c - 1 / S.shape[1]) * (1 - i / iters)
    return b


def score(assign, y, K):
    conf = np.zeros((K, len(SUBJ))); np.add.at(conf, (assign, y), 1)
    j = conf / conf.sum(); pa, pb = j.sum(1), j.sum(0); nz = j > 0
    mi = (j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    r, c = linear_sum_assignment(-conf)
    return round(mi / np.sqrt(h(pa) * h(pb)), 3), round(conf[r, c].sum() / conf.sum(), 3), conf


Xtr, ytr = sample("train", a.per_subj, a.win)
Ctr = counts(Xtr)
df = np.asarray((Ctr > 0).sum(0)).ravel()
idf = np.log((1 + len(Xtr)) / (1 + df)) + 1
C = Ctr.copy(); C.data = np.log1p(C.data); Z = C.multiply(idf[None]).tocsr()
svd = TruncatedSVD(a.dim, random_state=a.seed).fit(Z)
proj = svd.components_.T.astype(np.float32)
E = embed(Ctr, idf, proj)

# spherical k-means (k-means++ style init, 50 iters) with balanced assignment each step
cent = E[rng.choice(len(E), a.K, replace=False)]
for it in range(50):
    Sc = E @ cent.T; b = balance(Sc, 200); asg = (Sc - b).argmax(1)
    cent = np.stack([E[asg == k].mean(0) for k in range(a.K)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
out = {}
for name, cn in (("kmeans", cent), ("randcent", E[rng.choice(len(E), a.K, replace=False)])):
    b = balance(E @ cn.T)
    np.savez(os.path.join(HERE, "clusters", f"{name}{a.suffix}.npz"), idf=idf.astype(np.float32), proj=proj,
             centers=cn.astype(np.float32), bias=b.astype(np.float32))
    res = {"train_sizes": np.bincount((E @ cn.T - b).argmax(1), minlength=a.K).tolist()}
    for w in (16, 64, 256):  # held-out recovery of subject from a w-token window
        Xv, yv = sample("val", 1000, w)
        nmi, acc, conf = score((embed(counts(Xv), idf, proj) @ cn.T - b).argmax(1), yv, a.K)
        res[f"val_w{w}"] = {"nmi": nmi, "matched_acc": acc}
        if w == 64: res["conf_w64_pct"] = (100 * conf / conf.sum(0)).round().astype(int).tolist()
    out[name] = res
    print(name, json.dumps(res))
json.dump(out, open(os.path.join(HERE, "clusters", f"offline{a.suffix}.json"), "w"), indent=1)
