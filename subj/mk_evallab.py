# Labels a label-fed model can be given when nobody tells it the subject: for every position of every validation window, the subject a
# word-frequency classifier names from the tokens seen so far (causal). Also a deliberately wrong label (next subject) as a worst case.
import numpy as np, sys
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
UNI = np.stack([np.log((np.bincount(np.load(f"data/{s}_train.npy"), minlength=4096) + 1.0) / (len(np.load(f"data/{s}_train.npy", mmap_mode="r")) + 4096.0)) for s in S])
for name, tag in [v.split(":") for v in sys.argv[1:]]:           # e.g. tiny_d384:T128
    z = np.load(f"tokloss/lib_{name}.npz"); x = z["x"].astype(np.int64); subj = z["subj"][:, 0].astype(int)
    lab = np.cumsum(UNI[:, x], axis=2).argmax(0)                  # [N, T+1]; position t uses tokens 0..t
    np.save(f"tokloss/evallab_unigram_{tag}.npy", lab); np.save(f"tokloss/evallab_wrong_{tag}.npy", np.repeat(((subj + 1) % 8)[:, None], x.shape[1], 1))
    print(tag, x.shape, "unigram label right for", round(float((lab == subj[:, None]).mean()), 4), "of positions")
