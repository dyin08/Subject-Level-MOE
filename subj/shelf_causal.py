# Can the right subject's shelf be used WITHOUT being told the subject?  No training; existing checkpoints' per-token losses.
# Background: the team's residual specialists work when an oracle names the topic, but every causal router lost to the generic bank,
# mostly at the start of a window, and realised loss was too noisy to tell specialists apart (differences of 0.001-0.01 nats per token).
# Shelves differ by tenths of a nat per token, so the text should pick its own shelf within a few tokens.
#
# For every validation window and every one of the 8 shelves s:  p_s = (1 - w) x model + w x shelf_s   (w per bucket, fitted for the
# window's own shelf on the other half of the windows, then used unchanged for every shelf).  Policies, all causal except the oracle:
#   oracle    the window's own shelf (what Phase 20 reported)
#   bayes     running Bayesian average over 9 predictors {no shelf, shelf 1..8}: weight of each = how well it predicted the window so far
#             (its total loss is at most ln 9 = 2.2 nats per window above the best single one, by the standard argument)
#   leader    hard choice: the predictor that has done best so far (no shelf until something beats it)
#   commit    bayes until one shelf's weight passes 0.95, then that shelf alone for the rest of the window (one shelf in memory)
#   unigram   hard choice by a word-frequency classifier of the tokens seen so far (8 x 4,096 table, no shelf access)
#   average   plain average of the 8 shelves, no adaptation (a generic bank)
# Also: the 8 x 8 swap matrix (subject g's text with subject j's shelf) and the team's specificity measure on it.
# Written before running: shelf evidence should name the subject for >= 80% of windows by token 16 and >= 95% by token 64; bayes
# should keep >= 85% of the oracle's gain over the window; a wrong shelf used with own-shelf weights should be worse than no shelf.
import numpy as np, sys
import shelf
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
TR = [np.load(f"data/{s}_train.npy").astype(np.int64) for s in S]; SH = shelf.build(TR, S, "shelf")
UNI = np.stack([np.log((np.bincount(t, minlength=4096) + 1.0) / (len(t) + 4096.0)) for t in TR])   # [8, V] log word frequencies


def run(name):
    z = np.load(f"tokloss/lib_{name}.npz"); x = z["x"].astype(np.int64); N, T1 = x.shape; T = T1 - 1; subj = z["subj"][:, 0].astype(int)
    loss = z["loss"].astype(np.float64); pm = np.exp(-loss); pos = np.tile(np.arange(T1), (N, 1)); ar = np.arange(N)
    BK = np.zeros((8, N, T), np.int64); PS = np.zeros((8, N, T))
    for s in range(8): BK[s], PS[s] = shelf.feats(x, np.full((N, T1), s), pos, SH)
    own, ws = shelf.blend(loss, BK[subj, ar], PS[subj, ar])
    W = np.zeros((2, shelf.NB + 1))                                    # weight by (fold of the window, bucket); last column = no match
    for (b, f), w in ws.items(): W[f, b] = w
    fold = (ar % 2)[:, None] * np.ones((N, T), int)
    P = np.stack([pm] + [(1 - W[fold, BK[s]]) * pm + W[fold, BK[s]] * PS[s] for s in range(8)])   # [9, N, T]; index 0 = no shelf
    L = -np.log(P + 1e-30); orc = L[subj + 1, ar]
    assert abs(orc.mean() - own.mean()) < 1e-9
    # causal policies
    lw = np.zeros((9, N)); bayes = np.zeros((N, T)); leader = np.zeros((N, T)); commit = np.zeros((N, T)); ident = np.zeros((N, T), bool)
    held = np.full(N, -1); when = np.full(N, T)
    for t in range(T):
        q = np.exp(lw - lw.max(0)); q /= q.sum(0); pb = (q * P[:, :, t]).sum(0); bayes[:, t] = -np.log(pb + 1e-30)
        lead = lw.argmax(0); leader[:, t] = L[lead, ar, t]; ident[:, t] = lw[1:].argmax(0) == subj
        commit[:, t] = np.where(held >= 0, L[np.maximum(held, 0), ar, t], bayes[:, t])
        lw += np.log(P[:, :, t] + 1e-30)
        q = np.exp(lw - lw.max(0)); q /= q.sum(0); new = (held < 0) & (q[1:].max(0) > 0.95)
        held[new] = q[1:].argmax(0)[new] + 1; when[new] = t + 1
    cum = np.cumsum(UNI[:, x[:, :-1]], axis=2); uni_pick = cum.argmax(0); unigram = L[uni_pick + 1, ar[:, None], np.arange(T)[None]]
    average = -np.log(P[1:].mean(0) + 1e-30)
    edges = [0, 8, 16, 32, 64, 128, 256]; bins = [(a, b) for a, b in zip(edges, edges[1:]) if a < T]
    print(f"\n=== {name}: {N} windows of {T} tokens; model alone {loss.mean():.4f}, with its own shelf (oracle) {orc.mean():.4f}, gain {loss.mean() - orc.mean():.4f}")
    hdr = "".join(f"{f'{a}-{min(b, T) - 1}':>10}" for a, b in bins)
    print(f"{'loss by position in the window':34}{'all':>9}{hdr}   kept of oracle gain")
    for nm, A in (("model alone", loss), ("oracle shelf", orc), ("bayes over 9", bayes), ("commit at 0.95", commit), ("leader (hard)", leader), ("unigram classifier (hard)", unigram), ("average of 8 shelves", average)):
        kept = (loss.mean() - A.mean()) / (loss.mean() - orc.mean())
        print(f"{nm:34}{A.mean():9.4f}" + "".join(f"{A[:, a:b].mean():10.4f}" for a, b in bins) + f"   {100 * kept:6.1f}%")
    print(f"{'kept of oracle gain, bayes':34}{'':9}" + "".join(f"{100 * (loss[:, a:b].mean() - bayes[:, a:b].mean()) / (loss[:, a:b].mean() - orc[:, a:b].mean()):9.0f}%" for a, b in bins))
    print(f"{'right subject named, shelf evidence':34}{100 * ident.mean():8.1f}%" + "".join(f"{100 * ident[:, a:b].mean():9.1f}%" for a, b in bins))
    uok = uni_pick == subj[:, None]
    print(f"{'right subject named, unigram':34}{100 * uok.mean():8.1f}%" + "".join(f"{100 * uok[:, a:b].mean():9.1f}%" for a, b in bins))
    done = held >= 0
    print(f"commit: {100 * done.mean():.1f}% of windows commit, median after {int(np.median(when[done]))} tokens (90th pct {int(np.percentile(when[done], 90))}); {100 * (held[done] - 1 == subj[done]).mean():.1f}% commit to the right shelf")
    # swap matrix and the team's specificity measure
    M = np.array([[L[j + 1][subj == g].mean() for j in range(8)] for g in range(8)]); base = np.array([loss[subj == g].mean() for g in range(8)])
    U = -M; spec = (U - U.mean(1, keepdims=True) - U.mean(0, keepdims=True) + U.mean()).diagonal().mean()
    off = (M.sum(1) - M.diagonal()) / 7
    print(f"swap matrix: own shelf is the best one for {int((M.argmin(1) == np.arange(8)).sum())} of 8 subjects; specificity {spec:.4f}")
    print(f"   mean over subjects: no shelf {base.mean():.4f} | own shelf {M.diagonal().mean():.4f} | a wrong shelf (own-shelf weights) {off.mean():.4f}  ->  a wrong shelf is {off.mean() - base.mean():+.4f} against no shelf")
    return dict(alone=loss, oracle=orc, bayes=bayes, commit=commit, unigram=unigram, subj=subj, x=x)


import os
R = {m: run(m) for m in sys.argv[1:]}
# CAUSALPAIRS="a>b,...": model a with a shelf chosen without the label (three ways) against model b alone, paired per window
for a, b in [v.split(">") for v in os.environ.get("CAUSALPAIRS", "").split(",") if v]:
    if b not in R:
        z = np.load(f"tokloss/lib_{b}.npz"); R[b] = dict(alone=z["loss"].astype(np.float64), x=z["x"].astype(np.int64))
    assert np.array_equal(R[a]["x"], R[b]["x"]), "different validation windows"
    out = []
    for k in ("bayes", "commit", "unigram"):
        d = (R[b]["alone"] - R[a][k]).mean(1); sj = R[a]["subj"]; wins = sum(R[b]["alone"][sj == g].mean() > R[a][k][sj == g].mean() for g in range(8))
        out.append(f"{k} {R[a][k].mean():.4f}: better by {d.mean():+.4f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({wins}/8 subjects)")
    print(f"PAIR {a} + label-free shelf  vs  {b} alone {R[b]['alone'].mean():.4f} | " + " | ".join(out))
