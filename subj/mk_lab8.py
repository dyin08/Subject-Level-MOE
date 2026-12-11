# mk_lab8.py: subject-label files clusters/lab8_{subject}_{split}_tok.npy, one id per token = the subject's index (0 math ... 7 cooking).
# Both arms read them: the per-token MoE as an input embedding (--cl_embed lab8), the walled model also to pick the expert group.
# Run from subj/ after prep.py.
import os, numpy as np
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
os.makedirs("clusters", exist_ok=True)
for i, s in enumerate(S):
    for sp in ("train", "val"):
        n = len(np.load(f"data/{s}_{sp}.npy"))
        np.save(f"clusters/lab8_{s}_{sp}_tok.npy", np.full(n, i, np.uint8))
        print(s, sp, n)
