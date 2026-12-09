# Full-width blend (plan.md, registered 12-09 18:20): softlf_an.py's blend on plan 11's copies (2,000 own-subject steps from the 45,000-step
# base) and its better generalist (+16,000 mixed steps, lr 3e-4). Windows of 256 tokens. Prediction: keeps 75-100% of the told gain at the
# picked n and beats the guessed-label generalist on >= 7 of 8; below 60% falsifies.
import numpy as np
from pairlib import load, REF
told_gen = load("p11_gen_3e-4"); told_exp = np.stack([load(f"p11_full{k}") for k in range(8)])
E = np.stack([load(f"lf_p11_full{k}") for k in range(8)]); g = load("lf_p11_gen")
subj = REF["subj"]; N, T = g.shape; ar = np.arange(N); orc = told_exp[subj, ar]
assert np.allclose(E[subj, ar], orc, atol=2e-3), "own-label copy on its own subject should equal the told copy"
ev, od = ar % 2 == 0, ar % 2 == 1
L = np.concatenate([E, g[None]]); cum = np.concatenate([np.zeros((9, N, 1)), np.cumsum(L, 2)[:, :, :-1]], 2)
def lse(a, ax=0):
    m = a.max(ax, keepdims=True); return (m + np.log(np.exp(a - m).sum(ax, keepdims=True))).squeeze(ax)
def blend(beta, pg):
    lp = np.log(np.r_[np.full(8, (1 - pg) / 8), pg])[:, None, None] - beta * cum; lw = lp - lse(lp)[None]; return -lse(lw - L), lw
def same_cost(beta, pg, n):
    mix, lw = blend(beta, pg); c = lw[:, :, n].argmax(0); out = mix.copy(); out[:, n:] = L[c, ar, n:]; return out, c
def chooser(n, delta):
    best = E[:, :, :n].mean(2).argmin(0); go = g[:, :n].mean(1) - E[best, ar, :n].mean(1) > delta
    out = g.copy(); out[go, n:] = E[best[go], ar[go], n:]; return out
gain = told_gen[od].mean() - orc[od].mean(); keep = lambda out: 100 * (told_gen[od].mean() - out[od].mean()) / gain
won = lambda out: sum((g - out)[od & (subj == q)].mean() > 0 for q in range(8))
B, PG, NS = (0.5, 1.0, 2.0), (1 / 9, 0.5, 0.9), (8, 16, 32, 64, 128)
print(f"full width seed 1, odd windows ({od.sum()}): generalist told {told_gen[od].mean():.4f} | copies told {orc[od].mean():.4f} | gain {gain:.4f} | "
      f"generalist guessed {g[od].mean():.4f}")
print("  n | hard chooser | blend | blend vs generalist guessed | extra compute per 638-token document")
best = None
for n in NS:
    hc = min(((chooser(n, d)[ev].mean(), d) for d in (-9, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5)))
    bc = min(((same_cost(b, p, n)[0][ev].mean(), b, p) for b in B for p in PG)); out, c = same_cost(bc[1], bc[2], n)
    d = (g - out)[od].mean(1)
    print(f"  {n:3d} | {keep(chooser(n, hc[1])):5.1f}% | {keep(out):5.1f}% | {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({won(out)}/8) | "
          f"{8 * n / 638:.0%}   (beta {bc[1]}, generalist prior {bc[2]:.2f}, wrong picks {100 * ((c < 8) & (c != subj))[od].mean():.1f}%)")
    if best is None or bc[0] < best[0]: best = (bc[0], n, keep(out), won(out))
fb = min(((blend(b, p)[0][ev].mean(), b, p) for b in B for p in PG))
print(f"  picked n {best[1]} (even windows): keeps {best[2]:.1f}% ({best[3]}/8) | full blend (9x) keeps {keep(blend(*fb[1:])[0]):.1f}%")
print("  [prediction: picked n keeps 75-100% and >= 7/8; below 60% falsifies]")
print("blend vs the generalist told the true label (odd windows), same settings as above")
for n in NS:
    bc = min(((same_cost(b, p, n)[0][ev].mean(), b, p) for b in B for p in PG)); out = same_cost(bc[1], bc[2], n)[0]
    d = (told_gen - out)[od].mean(1); w = sum((told_gen - out)[od & (subj == q)].mean() > 0 for q in range(8))
    print(f"  {n:3d} | {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({w}/8)")
