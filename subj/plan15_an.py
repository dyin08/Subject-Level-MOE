# plan 15 analysis (plan.md, registered 12-11 11:02): 15a adding philosophy, 15b removing a subject, 15d the GCSR residual.
# All on 128 windows per subject; + = the first named arm is better (lower loss); +/- s.e. over windows.
import json, os, numpy as np
SE = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
z = lambda n: np.load(f"tokloss/{n}.npz") if os.path.exists(f"tokloss/{n}.npz") else None
def gap(a, b):  # b - a per window
    w = (b - a).mean(1); return w.mean(), w.std(ddof=1) / np.sqrt(len(w))
print("15a, adding philosophy: keep-and-add (untouched base + philosophy-only copy) vs half replay [predicted +0.02 to +0.06 old, +0.05 to +0.15 philosophy]")
for s in (0, 1):
    b, o, r = z(f"p15_base_s{s}"), z(f"p15_ph_only_s{s}"), z(f"p15_ph_rep_s{s}")
    if b is None or o is None or r is None: print(f"  seed {s}: not ready"); continue
    n = b["x"].shape[0]; assert np.array_equal(b["x"], r["x"][:n]) and np.array_equal(o["x"], r["x"])
    sub = r["subj"][:, 0].astype(int); old, ph = sub < 8, sub == 8
    mo, so = gap(b["loss"].astype(float), r["loss"][:n].astype(float)); mp, sp = gap(o["loss"][ph].astype(float), r["loss"][ph].astype(float))
    won = sum((r["loss"][:n][sub[:n] == k] - b["loss"][sub[:n] == k]).mean() > 0 for k in range(8))
    print(f"  seed {s}: keep-and-add old {b['loss'].mean():.4f} / philosophy {o['loss'][ph].mean():.4f} | half replay old {r['loss'][old].mean():.4f} / philosophy {r['loss'][ph].mean():.4f}"
          f" | lead old {mo:+.4f} ± {so:.4f} ({won}/8 subjects), philosophy {mp:+.4f} ± {sp:.4f}")
print("\n15b, removing one subject at a time: rise on the removed subject, mean rise on the other 7, ratio [predicted: walls others 0.000 and own +0.05 to +0.15; per-token others >= 30% of own]")
for arm, lab in (("flat", "per-token MoE 88, its 6 most-used experts banned"), ("wall", "walled MoE, its 6 private experts banned"), ("gcsr", "GCSR, its deviation dropped")):
    for s in (0, 1):
        f = f"runs/p15_drop_{arm}_s{s}.json"
        if not os.path.exists(f): print(f"  {lab}, seed {s}: not ready"); continue
        J = json.load(open(f)); B = np.array(J["base"]); D = np.array(J["drop"]) - B[None]
        own = np.diag(D); oth = np.array([np.delete(D[k], k).mean() for k in range(8)]); mx = np.array([np.delete(D[k], k).max() for k in range(8)])
        print(f"  {lab}, seed {s}: own {own.mean():+.4f} (range {own.min():+.3f} to {own.max():+.3f}) | others {oth.mean():+.4f} (worst single {mx.max():+.3f}) | others/own {oth.mean() / own.mean():.2f}")
print("\n15d, the GCSR residual continued 3,000 steps from the same MoE 88 [predicted: GCSR vs TOKEN 0 to +0.01; GCSR vs GEN-RES -0.005 to +0.005]")
for s in (0, 1):
    g, e, t = z(f"p15_gc_gcsr_s{s}"), z(f"p15_gc_gen_s{s}"), z(f"p15_gc_tok_s{s}")
    if g is None or e is None or t is None: print(f"  seed {s}: not ready"); continue
    assert np.array_equal(g["x"], e["x"]) and np.array_equal(g["x"], t["x"])
    G, E, T = (q["loss"].astype(float) for q in (g, e, t)); sub = g["subj"][:, 0].astype(int)
    for nm, R in (("TOKEN", T), ("GEN-RES", E)):
        m, se = gap(G, R); won = sum((R[sub == k] - G[sub == k]).mean() > 0 for k in range(8))
        print(f"  seed {s}: GCSR {G.mean():.4f} vs {nm} {R.mean():.4f}: {m:+.4f} ± {se:.4f} ({won}/8 subjects)")
