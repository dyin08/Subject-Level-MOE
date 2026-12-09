# Soft label-free choice (plan.md, registered 12-09 15:50): weight the 8 MoE-8 subject copies and the MoE 8 generalist by how well each
# predicted the window so far, w_k(t) ∝ prior_k * exp(-beta * sum_{s<t} loss_k(s)), and score the blend's probability of the actual token,
# p(t) = sum_k w_k(t) exp(-loss_k(t)). Exact from the saved per-token losses (same inputs as lf_an.py; nobody told the subject: each copy is
# fed its own label, the generalist a guessed label). Usage: python3 softlf_an.py 1e-3 | s1.
#   same cost: blend over the first n tokens (all 9 models run there, as in the chooser), then commit to the most likely model.
#   full blend: blend to the end of the window (9x compute; upper bound).
# beta, the generalist's prior and n are picked on even windows; everything is reported on odd ones. Prediction: same cost keeps 30-45% of
# the told gain (below 30% falsifies); full blend 60-90%.
import sys, numpy as np
from pairlib import load, REF
sfx = sys.argv[1] if len(sys.argv) > 1 else "1e-3"
told_gen = load(f"lib_cap_m8gen_{sfx}"); told_exp = np.stack([load(f"lib_cap_m8sub{k}_{sfx}") for k in range(8)])
E = np.stack([load(f"lf_m8sub{k}_{sfx}") for k in range(8)]); g = load(f"lf_m8gen_{sfx}")
subj = REF["subj"]; N, T = g.shape; ar = np.arange(N); orc = told_exp[subj, ar]
ev, od = ar % 2 == 0, ar % 2 == 1
L = np.concatenate([E, g[None]])                                     # 9 x N x T; index 8 = generalist
cum = np.concatenate([np.zeros((9, N, 1)), np.cumsum(L, 2)[:, :, :-1]], 2)   # loss on tokens before t
def lse(a, ax=0):
    m = a.max(ax, keepdims=True); return (m + np.log(np.exp(a - m).sum(ax, keepdims=True))).squeeze(ax)
def blend(beta, pg):
    lp = np.log(np.r_[np.full(8, (1 - pg) / 8), pg])[:, None, None] - beta * cum
    lw = lp - lse(lp)[None]; return -lse(lw - L), lw                  # blend loss per token, log weights
def same_cost(beta, pg, n):
    mix, lw = blend(beta, pg); c = lw[:, :, n].argmax(0)                 # most likely model after the first n tokens
    out = mix.copy(); out[:, n:] = L[c, ar, n:]; return out, c
def chooser(n, delta):                                                # lf_an.py's hard chooser, for reference
    best = E[:, :, :n].mean(2).argmin(0); go = g[:, :n].mean(1) - E[best, ar, :n].mean(1) > delta
    out = g.copy(); out[go, n:] = E[best[go], ar[go], n:]; return out
gain = told_gen[od].mean() - orc[od].mean()
keep = lambda out: 100 * (told_gen[od].mean() - out[od].mean()) / gain
def won(out):
    return sum((g[od & (subj == q)] - out[od & (subj == q)]).mean() > 0 for q in range(8))
B, PG, NS = (0.5, 1.0, 2.0), (1 / 9, 0.5, 0.9), (8, 16, 32, 64)
ch = min(((chooser(n, d)[ev].mean(), n, d) for n in NS for d in (-9, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5)))
chout = chooser(ch[1], ch[2])
sc = min(((same_cost(b, p, n)[0][ev].mean(), b, p, n) for b in B for p in PG for n in NS))
scout, c = same_cost(*sc[1:])
fb = min(((blend(b, p)[0][ev].mean(), b, p) for b in B for p in PG))
fbout = blend(*fb[1:])[0]
wrong = 100 * ((c < 8) & (c != subj))[od].mean(); gen_kept = 100 * (c == 8)[od].mean()
print(f"seed {sfx}, odd windows ({od.sum()}): generalist told {told_gen[od].mean():.4f} | copies told {orc[od].mean():.4f} | gain {gain:.4f} | "
      f"generalist guessed {g[od].mean():.4f}")
for name, out, extra in (("hard chooser", chout, f"n {ch[1]}, delta {ch[2]}"),
                         ("same-cost blend", scout, f"beta {sc[1]}, generalist prior {sc[2]:.2f}, n {sc[3]}; wrong picks {wrong:.1f}%, kept generalist {gen_kept:.1f}%"),
                         ("full blend (9x)", fbout, f"beta {fb[1]}, generalist prior {fb[2]:.2f}")):
    d = (g - out)[od].mean(1)
    print(f"  {name:16} loss {out[od].mean():.4f} | keeps {keep(out):5.1f}% | vs generalist guessed {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} "
          f"({won(out)}/8) | {extra}")
print("  same-cost blend by position: first n tokens / after", f"{(g - scout)[od][:, :sc[3]].mean():+.4f} / {(g - scout)[od][:, sc[3]:].mean():+.4f} vs generalist guessed")
print("  [prediction: same cost keeps 30-45% (below 30% falsifies); full blend 60-90%]")
# Cost check: both policies at each n (params for the blend picked on even windows per n). All 9 models run on the first n tokens.
print("  by n (odd windows; keeps % of told gain):  n | hard chooser | same-cost blend | 9-model tokens per 128-token window")
for n in NS:
    hc = min(((chooser(n, d)[ev].mean(), d) for d in (-9, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5)))
    bc = min(((same_cost(b, p, n)[0][ev].mean(), b, p) for b in B for p in PG))
    print(f"    {n:2d} | {keep(chooser(n, hc[1])):5.1f}% | {keep(same_cost(bc[1], bc[2], n)[0]):5.1f}% | {n}")
told_pos = (g - orc)[od]
print(f"  told copies vs generalist guessed: first 32 {told_pos[:, :32].mean():+.4f} | 32-63 {told_pos[:, 32:64].mean():+.4f} | 64+ {told_pos[:, 64:].mean():+.4f}")
print(f"  told copies vs generalist told:    first 32 {(told_gen - orc)[od][:, :32].mean():+.4f} | 64+ {(told_gen - orc)[od][:, 64:].mean():+.4f}")
# Like for like at n 32 and 64 (blend params picked on even windows): vs the MoE 8 and MoE 88 generalists, both given a guessed label.
g88 = load(f"lf_m88gen_{sfx}")
for n in (32, 64):
    bc = min(((same_cost(b, p, n)[0][ev].mean(), b, p) for b in B for p in PG)); out = same_cost(bc[1], bc[2], n)[0]
    for nm, ref in (("MoE 8 guessed", g), ("MoE 88 guessed", g88)):
        d = (ref - out)[od].mean(1); w = sum((ref - out)[od & (subj == q)].mean() > 0 for q in range(8))
        print(f"  n {n}: blend vs {nm:15} {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({w}/8) | extra compute per 638-token document {8 * n / 638:.0%}")
