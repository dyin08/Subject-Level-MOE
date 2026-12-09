# Labels for label-free scoring of the plan 10 (full-width, T 256) models on their own validation windows: constant label k for copy k,
# and the subject a word-frequency classifier names from the tokens so far (causal) for the generalist. Windows from tokloss/p10_gen_3e-4.npz.
import numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
UNI = np.stack([np.log((np.bincount(np.load(f"data/{s}_train.npy"), minlength=4096) + 1.0) / (len(np.load(f"data/{s}_train.npy", mmap_mode="r")) + 4096.0)) for s in S])
z = np.load("tokloss/p10_gen_3e-4.npz"); x = z["x"].astype(np.int64); subj = z["subj"][:, 0].astype(int)
lab = np.cumsum(UNI[:, x], axis=2).argmax(0); np.save("tokloss/evallab_unigram_p10.npy", lab)
for k in range(8): np.save(f"tokloss/evallab_const{k}_p10.npy", np.full(x.shape, k, np.int64))
print("p10 windows", x.shape, "unigram label right for", round(float((lab == subj[:, None]).mean()), 4), "of positions")
