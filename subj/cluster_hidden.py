"""Balanced spherical k-means on dense-LM window embeddings (a stronger, learned feature than tf-idf).
Writes clusters/hid{K}_L{layer}.npz (kind=hidden) and hidrc{K}_L{layer}.npz (random centres), plus offline subject recovery."""
import argparse, json, os, sys, numpy as np, torch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dense_embed import DenseEmbed
p = argparse.ArgumentParser()
p.add_argument("--K", type=int, default=8); p.add_argument("--win", type=int, default=64)
p.add_argument("--per_subj", type=int, default=3000); p.add_argument("--layers", default="0,1,2,3")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
rng = np.random.default_rng(0)


def sample(split, n, win):
    X, y = [], []
    for s, name in enumerate(SUBJ):
        st = np.load(os.path.join(DATA, f"{name}_{split}.npy")).astype(np.int64)
        o = rng.integers(len(st) - win, size=n); X.append(st[o[:, None] + np.arange(win)]); y += [s] * n
    return np.concatenate(X), np.array(y)


def balance(S, iters=500):
    b = np.zeros(S.shape[1])
    for i in range(iters):
        c = np.bincount((S - b).argmax(1), minlength=S.shape[1]) / len(S); b += 0.05 * (c - 1 / S.shape[1]) * (1 - i / iters)
    return b


def score(asg, y, K):
    conf = np.zeros((K, len(SUBJ))); np.add.at(conf, (asg, y), 1)
    j = conf / conf.sum(); pa, pb = j.sum(1), j.sum(0); nz = j > 0
    mi = (j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])).sum(); h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    r, c = linear_sum_assignment(-conf)
    return round(float(mi / np.sqrt(h(pa) * h(pb))), 3), round(float(conf[r, c].sum() / conf.sum()), 3)


Xtr, _ = sample("train", a.per_subj, a.win)
VALS = {w: sample("val", 600, w) for w in (16, 64, 256)}
out = {}
for layer in map(int, a.layers.split(",")):
    emb = DenseEmbed(os.path.join(HERE, "ckpt/dense_s0.pt"), dev, layer=layer)
    f = lambda X: torch.cat([emb(torch.from_numpy(X[i:i + 512]).to(dev)) for i in range(0, len(X), 512)]).cpu().numpy()
    E = f(Xtr)
    mu = E.mean(0); E = E - mu; E /= np.linalg.norm(E, axis=1, keepdims=True)  # centre: residual means share a big common direction
    cent = E[rng.choice(len(E), a.K, replace=False)]
    for it in range(50):
        Sc = E @ cent.T; asg = (Sc - balance(Sc, 200)).argmax(1)
        cent = np.stack([E[asg == k].mean(0) for k in range(a.K)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    for name, cn in ((f"hid{a.K}_L{layer}", cent), (f"hidrc{a.K}_L{layer}", E[rng.choice(len(E), a.K, replace=False)])):
        b = balance(E @ cn.T)
        np.savez(os.path.join(HERE, "clusters", name + ".npz"), kind="hidden", layer=layer, mu=mu.astype(np.float32),
                 centers=cn.astype(np.float32), bias=b.astype(np.float32))
        r = {}
        for w, (Xv, yv) in VALS.items():
            Z = f(Xv) - mu; Z /= np.linalg.norm(Z, axis=1, keepdims=True)
            r[f"w{w}"] = score((Z @ cn.T - b).argmax(1), yv, a.K)
        out[name] = r; print(name, r, flush=True)
json.dump(out, open(os.path.join(HERE, "clusters", f"offline_hid{a.K}.json"), "w"), indent=1)
