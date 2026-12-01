# How much of the text is "look-up-able", and is it found on the subject's own shelf?
# No model involved. For each validation position, take the previous n tokens and ask whether that exact context occurs in a
# subject's training text, and whether the most common continuation there is the true next token.
#   own shelf    : the same subject's training text (about 1/8 of all text)
#   wrong shelf  : another subject's training text (same size; average over the 7 others)
#   any shelf    : upper bound for searching everything (some shelf has the context / predicts correctly)
import numpy as np, time
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
from libhash import key1, table as _table, B12
M12 = np.uint64(4095)
def ctx(a, n): return key1(a, n)
def table(a, n):
    k, nx = key1(a, n); up, cnt = np.unique((k << B12) | nx, return_counts=True); del k, nx
    c = up >> B12; nxt = (up & M12).astype(np.uint16); del up
    st = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]); order = np.lexsort((cnt, c)); ends = np.r_[st[1:], len(c)] - 1
    return c[st], nxt[order][ends]
TR = [np.load(f"data/{s}_train.npy") for s in S]; VA = [np.load(f"data/{s}_val.npy") for s in S]
print("train tokens per subject (millions)", [round(len(t) / 1e6, 1) for t in TR])
for n in (1, 2, 4, 8):
    t0 = time.time(); hv = [ctx(v, n) for v in VA]
    found = [np.zeros((8, len(h)), bool) for h, _ in hv]; corr = [np.zeros((8, len(h)), bool) for h, _ in hv]
    for r in range(8):
        uc, tn = table(TR[r], n)
        for s, (h, nx) in enumerate(hv):
            pos = np.searchsorted(uc, h); pos[pos == len(uc)] = 0; f = uc[pos] == h
            found[s][r] = f; corr[s][r] = f & (tn[pos] == nx)
        del uc, tn
    own_f = np.mean([found[s][s].mean() for s in range(8)]); own_c = np.mean([corr[s][s].mean() for s in range(8)])
    wr_f = np.mean([found[s][[r for r in range(8) if r != s]].mean() for s in range(8)]); wr_c = np.mean([corr[s][[r for r in range(8) if r != s]].mean() for s in range(8)])
    any_f = np.mean([found[s].any(0).mean() for s in range(8)]); any_c = np.mean([corr[s].any(0).mean() for s in range(8)])
    oth_c = np.mean([corr[s][[r for r in range(8) if r != s]].any(0).mean() for s in range(8)])
    print(f"context {n} tokens: found  own {own_f:.3f}  wrong {wr_f:.3f}  any {any_f:.3f} | next token right  own {own_c:.3f}  wrong {wr_c:.3f}  any-of-7-others {oth_c:.3f}  any {any_c:.3f} | own/any {own_c / any_c:.2f}   ({time.time() - t0:.0f}s)")
    if n == 8: print("   by subject, next token right from own shelf:", {S[s]: round(float(corr[s][s].mean()), 3) for s in range(8)})
