"""Embed every document with a sentence-embedding model (MiniLM) and cluster the documents.

1. Recover documents from the token streams (split at EOS), decode to text, embed (first 256 wordpieces).
2. Balanced spherical k-means on training-document embeddings (K clusters), plus random-centre clusters.
3. Write per-token label arrays (each token gets its document's cluster) -> clusters/{name}_{subject}_{split}_tok.npy,
   cluster file clusters/{name}.npz (kind=minilm, centres + balance bias for 64-token windows) for routing.
4. Report how well clusters recover subjects (documents and 64-token windows) and show example titles per cluster.
"""
import argparse, json, os, numpy as np, torch
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer
from sentence_transformers import SentenceTransformer

p = argparse.ArgumentParser()
p.add_argument("--Ks", default="8,32")
p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
p.add_argument("--name", default="mini")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); CL = os.path.join(HERE, "clusters")
EMB = os.path.join(HERE, "emb"); os.makedirs(EMB, exist_ok=True)
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
meta = json.load(open(os.path.join(DATA, "meta.json"))); EOS = meta["eos"]
tok = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(a.model, device=dev)
rng = np.random.default_rng(0)


def docs_of(arr):  # -> list of (start, end) token spans, one per document (end excludes EOS)
    ends = np.flatnonzero(arr == EOS); starts = np.r_[0, ends[:-1] + 1]
    spans = list(zip(starts, ends))
    if len(arr) and arr[-1] != EOS: spans.append((ends[-1] + 1 if len(ends) else 0, len(arr)))  # capped last doc
    return spans


def embed_texts(texts):
    return model.encode(texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)


# ---- 1. embed documents (cached)
D = {}
for s in SUBJ:
    for split in ("train", "val"):
        f = os.path.join(EMB, f"{a.name}_{s}_{split}.npz")
        arr = np.load(os.path.join(DATA, f"{s}_{split}.npy")).astype(np.int64)
        spans = docs_of(arr)
        if not os.path.exists(f):
            texts = tok.decode_batch([arr[i:j].tolist() for i, j in spans])
            np.savez(f, emb=embed_texts(texts).astype(np.float16), spans=np.array(spans), titles=np.array([t.split("\n")[0][:90] for t in texts]))
            print("embedded", s, split, len(spans), flush=True)
        D[s, split] = dict(np.load(f)); D[s, split]["arr"] = arr

Etr = np.concatenate([D[s, "train"]["emb"] for s in SUBJ]).astype(np.float32)
ytr = np.concatenate([np.full(len(D[s, "train"]["emb"]), i) for i, s in enumerate(SUBJ)])
Eva = np.concatenate([D[s, "val"]["emb"] for s in SUBJ]).astype(np.float32)
yva = np.concatenate([np.full(len(D[s, "val"]["emb"]), i) for i, s in enumerate(SUBJ)])
mu = Etr.mean(0)
nrm = lambda Z: (Z - mu) / np.maximum(1e-9, np.linalg.norm(Z - mu, axis=1, keepdims=True))
Etr_c, Eva_c = nrm(Etr), nrm(Eva)

# 64-token windows (what a chunk router sees), embedded once for balancing + evaluation
def windows(split, n, w=64):
    X, y = [], []
    for i, s in enumerate(SUBJ):
        arr = D[s, split]["arr"]; o = rng.integers(len(arr) - w, size=n)
        X += tok.decode_batch([arr[k:k + w].tolist() for k in o]); y += [i] * n
    return nrm(embed_texts(X)), np.array(y)
Wtr, _ = windows("train", 1500); Wva, ywva = windows("val", 500)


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
    return round(float(mi / np.sqrt(h(pa) * h(pb))), 3), round(float(conf[r, c].sum() / conf.sum()), 3), conf


out = {}
for K in map(int, a.Ks.split(",")):
    cent = Etr_c[rng.choice(len(Etr_c), K, replace=False)]
    for it in range(40):
        Sc = Etr_c @ cent.T; asg = (Sc - balance(Sc, 200)).argmax(1)
        cent = np.stack([Etr_c[asg == k].mean(0) for k in range(K)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    for name, cn in ((f"{a.name}{K}", cent), (f"{a.name}rc{K}", Etr_c[rng.choice(len(Etr_c), K, replace=False)])):
        bd = balance(Etr_c @ cn.T)            # balanced over documents (EDL labels)
        bw = balance(Wtr @ cn.T)              # balanced over 64-token windows (chunk routing)
        np.savez(os.path.join(CL, name + ".npz"), kind="minilm", model=a.model, mu=mu, centers=cn.astype(np.float32), bias=bw.astype(np.float32))
        for s in SUBJ:  # per-token document-cluster labels
            for split in ("train", "val"):
                d = D[s, split]; lab = ((nrm(d["emb"].astype(np.float32)) @ cn.T) - bd).argmax(1)
                tl = np.zeros(len(d["arr"]), np.uint8)
                for (i, j), l in zip(d["spans"], lab): tl[i:j + 1] = l
                np.save(os.path.join(CL, f"{name}_{s}_{split}_tok.npy"), tl)
        nd, ad, conf = score((Eva_c @ cn.T - bd).argmax(1), yva, K)
        nw, aw, _ = score((Wva @ cn.T - bw).argmax(1), ywva, K)
        out[name] = {"doc": [nd, ad], "w64": [nw, aw]}
        print(name, "val docs nmi/acc", nd, ad, "| 64-token windows nmi/acc", nw, aw, flush=True)
        if name == f"{a.name}8":
            pct = (100 * conf / conf.sum(0)).round().astype(int)
            print("   cluster x subject (% of each subject's val docs):  " + " ".join(f"{s[:5]:>5s}" for s in SUBJ))
            titles = np.concatenate([D[s, "val"]["titles"] for s in SUBJ]); va = (Eva_c @ cn.T - bd).argmax(1)
            for k in range(K):
                ex = rng.choice(np.flatnonzero(va == k), 3, replace=False)
                print(f"   c{k}: " + " ".join(f"{v:5d}" for v in pct[k]) + "   e.g. " + " | ".join(titles[ex]))
json.dump(out, open(os.path.join(CL, f"offline_{a.name}.json"), "w"), indent=1)
