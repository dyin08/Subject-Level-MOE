# Whole validation documents for scoring the label-free blend once per document. The first 128 documents of each subject's validation
# stream (documents end with EOS; the stream was shuffled by prep.py) are cut into consecutive chunks of T targets; each chunk restarts the
# context. Chunk inputs: [EOS] + document, padded with EOS after its end (causal, so padding changes no real loss). Also writes the labels:
# constant k for copy k, and the subject a word-frequency classifier names from the document so far (causal, across chunks).
# Usage: python3 mk_docs.py 256 | 128. DATADIR=data_wiki: Wikipedia, files prefixed w (wdocs_T128.npz, ...).
import os, sys, json, numpy as np
T = int(sys.argv[1]); ND = 128; DD = os.environ.get("DATADIR", "data"); W = "w" if DD == "data_wiki" else ""
META = json.load(open(f"{DD}/meta.json")); S = META.get("subjects", "math,physics,biology,chemistry,cs,law,history,cooking".split(",")); EOS = META["eos"]
UNI = np.stack([np.log((np.bincount(np.load(f"{DD}/{s}_train.npy"), minlength=4096) + 1.0) / (len(np.load(f"{DD}/{s}_train.npy", mmap_mode="r")) + 4096.0)) for s in S])
X, SUB, DOC, CH, NV, LAB = [], [], [], [], [], []
for si, s in enumerate(S):
    st = np.load(f"{DD}/{s}_val.npy").astype(np.int64); e = np.flatnonzero(st == EOS); a = np.r_[0, e[:-1] + 1]
    for d in range(ND):
        seq = np.r_[EOS, st[a[d]:e[d] + 1]]; n = len(seq) - 1; nc = -(-n // T)
        pad = np.r_[seq, np.full(nc * T + 1 - len(seq), EOS)]
        lab = np.cumsum(UNI[:, pad], axis=1).argmax(0)
        for c in range(nc):
            X.append(pad[c * T:c * T + T + 1]); LAB.append(lab[c * T:c * T + T + 1])
            SUB.append(si); DOC.append(si * ND + d); CH.append(c); NV.append(min(T, n - c * T))
X, LAB = np.stack(X), np.stack(LAB)
np.savez(f"tokloss/{W}docs_T{T}.npz", x=X, subj=np.array(SUB), doc=np.array(DOC), chunk=np.array(CH), nvalid=np.array(NV))
np.save(f"tokloss/{W}docuni_T{T}.npy", LAB)
for k in range(8): np.save(f"tokloss/{W}docconst{k}_T{T}.npy", np.full(X.shape, k, np.int64))
m = np.arange(T)[None] < np.array(NV)[:, None]
print(f"T {T}: {len(X)} chunks, {ND * 8} documents, {m.sum()} targets; guessed label right on {(LAB[:, 1:][m] == np.array(SUB)[:, None].repeat(T, 1)[m]).mean():.4f}")
