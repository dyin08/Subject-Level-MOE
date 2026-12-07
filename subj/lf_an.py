# plan.md stage 2: choose a MoE-8 subject expert without the label, at equal inference time. Usage: python3 lf_an.py 1e-3 | s1.
# Inputs from lf_score.sh (nobody told the subject) and the usual told-the-subject scores. Chooser: the generalist (guessed label) runs
# the first n tokens while all 8 experts are tried on them (8 x n extra tokens once per document); at token n it commits to the expert
# with the lowest loss so far if that beats the generalist by more than delta nats per token, otherwise it keeps the generalist.
# n and delta are picked on the even-numbered windows; everything is reported on the odd-numbered ones.
# Registered in plan.md: keeps at least half of the told-the-subject gain (generalist told vs experts told), with under 3% wrong picks.
import sys, numpy as np
from pairlib import load, REF
sfx = sys.argv[1] if len(sys.argv) > 1 else "1e-3"
told_gen, told_88 = load(f"lib_cap_m8gen_{sfx}"), load(f"lib_cap_m88gen_{sfx}")
told_exp = np.stack([load(f"lib_cap_m8sub{k}_{sfx}") for k in range(8)])
E = np.stack([load(f"lf_m8sub{k}_{sfx}") for k in range(8)]); g, g88 = load(f"lf_m8gen_{sfx}"), load(f"lf_m88gen_{sfx}")
subj = REF["subj"]; N, T = g.shape; ar = np.arange(N); orc = told_exp[subj, ar]
assert np.allclose(E[subj, ar], orc, atol=2e-3), "own-label expert on its own subject should equal the told expert"
ev, od = ar % 2 == 0, ar % 2 == 1
def policy(n, delta):
    best = E[:, :, :n].mean(2).argmin(0); lead = g[:, :n].mean(1) - E[best, ar, :n].mean(1); go = lead > delta
    out = g.copy(); out[go, n:] = E[best[go], ar[go], n:]
    return out, go, best
print(f"seed {sfx}, odd windows ({od.sum()}): generalist told {told_gen[od].mean():.4f} | experts told {orc[od].mean():.4f} | "
      f"gain {told_gen[od].mean() - orc[od].mean():.4f}\nnot told: generalist (guessed label) {g[od].mean():.4f} | MoE 88 (guessed) {g88[od].mean():.4f} | "
      f"MoE 88 told {told_88[od].mean():.4f}\n")
gain = told_gen[od].mean() - orc[od].mean(); rows = []
for n in (8, 16, 32, 64):
    for delta in (-9, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        out, go, best = policy(n, delta); rows.append((out[ev].mean(), n, delta))
        wrong = 100 * (go & (best != subj))[od].mean()
        print(f"n {n:2d} delta {delta:5.2f}: loss {out[od].mean():.4f} | keeps {100 * (told_gen[od].mean() - out[od].mean()) / gain:5.1f}% | "
              f"committed {100 * go[od].mean():5.1f}% | wrong picks {wrong:4.1f}%")
_, n, delta = min(rows); out, go, best = policy(n, delta); wrong = 100 * (go & (best != subj))[od].mean()
print(f"\npicked on even windows: n {n}, delta {delta}. Odd windows: loss {out[od].mean():.4f}, keeps "
      f"{100 * (told_gen[od].mean() - out[od].mean()) / gain:.1f}% of the told gain, wrong picks {wrong:.1f}%  [prediction: >= 50%, < 3%]")
for ref, name in ((g, "generalist, guessed label"), (told_gen, "generalist told"), (g88, "MoE 88, guessed label"), (told_88, "MoE 88 told")):
    d = (ref - out)[od].mean(1); sj = subj[od]
    print(f"  chooser vs {name:26} {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({sum(d[sj == q].mean() > 0 for q in range(8))}/8)")
