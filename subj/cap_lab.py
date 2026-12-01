# Phase 23: can the right subject expert be chosen without being told the subject, at equal inference time?
# Uses each expert's per-token loss on ALL 1,024 validation windows (every subject). One model runs per token throughout.
#   generalist only | oracle (true subject) | commit at n: generalist for the first n tokens, then the expert a word-frequency
#   classifier names from tokens 0..n, for the rest of the window (one prefill of n tokens when switching)
#   | best-of-8 on the first n tokens: the expert that predicted tokens 1..n best (costs 8 x n tokens of extra compute once per document)
import numpy as np, sys
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(","); lr = sys.argv[1] if len(sys.argv) > 1 else "1e-3"; EP = sys.argv[2] if len(sys.argv) > 2 else "cap_sub"; GN = sys.argv[3] if len(sys.argv) > 3 else f"cap_gen_{lr}"
G = np.load(f"tokloss/lib_{GN}.npz"); x = G["x"]; subj = G["subj"][:, 0].astype(int); g = G["loss"].astype(np.float64); N, T = g.shape
E = np.stack([np.load(f"tokloss/lib_{EP}{k}_{lr}.npz")["loss"].astype(np.float64) for k in range(8)])   # [8, N, T]
lab = np.load("tokloss/evallab_unigram_T128.npy"); ar = np.arange(N)
orc = E[subj, ar]
print(f"generalist {g.mean():.4f} | experts, told the subject {orc.mean():.4f} (gain {g.mean() - orc.mean():.4f})")
print("swap: mean loss of an expert on the other subjects' windows", round(float(np.mean([E[k][subj != k].mean() for k in range(8)])), 4), "vs generalist on those", round(float(g.mean()), 4))
for n in (4, 8, 16, 32, 64):
    pick = lab[:, n]; out = g.copy(); out[:, n:] = E[pick, ar][:, n:]
    best = E[:, :, :n].sum(2).argmin(0); out2 = g.copy(); out2[:, n:] = E[best, ar][:, n:]
    kept = lambda a: 100 * (g.mean() - a.mean()) / (g.mean() - orc.mean())
    print(f"commit at {n:3d}: classifier {out.mean():.4f} (keeps {kept(out):5.1f}%, right subject {100 * (pick == subj).mean():5.1f}%) | best-of-8 on first n {out2.mean():.4f} (keeps {kept(out2):5.1f}%, right {100 * (best == subj).mean():5.1f}%)")
pt = E[lab[:, :T], ar[:, None], np.arange(T)[None]]
print(f"reference, classifier re-picks every token (needs re-running the prefix on a switch): {pt.mean():.4f}")
