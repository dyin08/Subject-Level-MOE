# Does a subject's distinctiveness predict how its copy does against MoE 88 at equal disk? Post hoc, from existing scores (12-10).
# Distinctiveness of subject k = KL(unigram of k's training text || mean unigram over the 8 subjects), add-one smoothed, nats.
# Gap = MoE 88 loss - MoE-8 copy loss on subject k (+ = copy better), told the subject, windows and whole documents, seeds 0 and 1.
# Also the line's value at Wikipedia's mean distinctiveness: a prediction for plan 13, written before plan 13 lands.
import numpy as np
def KL(dd, S):
    c = np.stack([np.bincount(np.load(f"{dd}/{s}_train.npy"), minlength=4096).astype(float) for s in S]) + 1
    p = c / c.sum(1, keepdims=True); return (p * np.log(p / p.mean(0)[None])).sum(1)
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(","); W = "en,fr,es,de,it,pt,nl,sv".split(",")
kl, kw = KL("data", S), KL("data_wiki", W); z = lambda n: np.load(f"tokloss/{n}.npz")
def win(x):
    g8 = z(f"lib_cap_m8gen_{x}"); sub = g8["subj"][:, 0].astype(int); g8 = g8["loss"].astype(float); g88 = z(f"lib_cap_m88gen_{x}")["loss"].astype(float)
    e = [z(f"lib_cap_m8sub{k}_{x}")["loss"].astype(float)[sub == k] for k in range(8)]
    return np.array([(g8[sub == k] - e[k]).mean() for k in range(8)]), np.array([(g88[sub == k] - e[k]).mean() for k in range(8)])
def doc(x):
    D = np.load("tokloss/docs_T128.npz"); m = np.arange(128)[None] < D["nvalid"][:, None]; sub = np.repeat(D["subj"][:, None], 128, 1)[m]
    ld = lambda n: z(n)["loss"].astype(float)[m]; g8, g88 = ld(f"doc_m8gen_told_{x}"), ld(f"doc_m88gen_told_{x}")
    e = [ld(f"doc_m8sub{k}_{x}")[sub == k] for k in range(8)]
    return np.array([(g8[sub == k] - e[k]).mean() for k in range(8)]), np.array([(g88[sub == k] - e[k]).mean() for k in range(8)])
(A0, E0), (A1, E1), (dA0, dE0), (dA1, dE1) = win("1e-3"), win("s1"), doc("1e-3"), doc("s1"); r = lambda a, b: np.corrcoef(a, b)[0, 1]
print("subject    distinct | copy vs MoE 8 (s0, s1) | copy vs MoE 88, windows (s0, s1) | copy vs MoE 88, documents (s0, s1)")
for k in np.argsort(-kl): print(f"{S[k]:10s} {kl[k]:.3f}    | {A0[k]:+.3f} {A1[k]:+.3f}          | {E0[k]:+.3f} {E1[k]:+.3f}                   | {dE0[k]:+.3f} {dE1[k]:+.3f}")
print(f"seed-to-seed r of the per-subject gap vs MoE 88: windows {r(E0, E1):.2f}, documents {r(dE0, dE1):.2f}")
print(f"Wikipedia distinctiveness: " + ", ".join(f"{w} {v:.2f}" for w, v in zip(W, kw)) + f"; mean {kw.mean():.2f} (Stack Exchange mean {kl.mean():.2f})")
for nm, E in (("windows", (E0 + E1) / 2), ("documents", (dE0 + dE1) / 2)):
    b, a = np.polyfit(kl, E, 1); loo = [E[i] - np.polyval(np.polyfit(np.delete(kl, i), np.delete(E, i), 1), kl[i]) for i in range(8)]
    print(f"{nm}: gap = {a:+.3f} + {b:.3f} x distinctiveness, r {r(kl, E):.2f} (8 subjects), zero at {-a / b:.3f}, leave-one-out rmse {np.sqrt(np.mean(np.square(loo))):.3f} "
          f"(sd of gap {E.std(ddof=1):.3f}); at Wikipedia's mean {kw.mean():.2f}: {a + b * kw.mean():+.3f}")
print(f"copy vs MoE 8 generalist against distinctiveness: r {r(kl, (A0 + A1) / 2):.2f}")
