# plan 17 analysis (plan.md, registered 12-11 13:15): GCSR's delete and add tests against a plain per-token MoE and walls.
# 17a from per-subject means (DROP_OUT json for plain MoE and walls; plan 16 tokloss for GCSR). 17b from tokloss, 128 windows per subject.
import os, json, numpy as np
z = lambda n: np.load(f"tokloss/{n}.npz") if os.path.exists(f"tokloss/{n}.npz") else None
def se(w): return w.std(ddof=1) / np.sqrt(len(w))
print("17a, deleting a subject [predicted: plain 6 banned selectivity <= 3.3; plain 1 banned <= 5; walls others exactly 0, own +0.05 to +0.15; walls > GCSR > plain; GCSR own rise smallest]")
for s in (0, 1):
    rows = []
    for lab, f in (("plain MoE, 6 experts banned", f"runs/p17_drop_flat6_s{s}.json"), ("plain MoE, 1 expert banned", f"runs/p17_drop_flat1_s{s}.json"),
                   ("walls, private group banned", f"runs/p17_drop_wall_s{s}.json")):
        if not os.path.exists(f): rows.append((lab, None)); continue
        d = json.load(open(f)); b = np.array(d["base"]); D = np.array(d["drop"]) - b[None]
        rows.append((lab, (np.diag(D), np.array([np.delete(D[k], k).mean() for k in range(8)]), np.abs(D[~np.eye(8, dtype=bool)]).max())))
    b = z(f"p16_gcsr_s{s}"); Dg = [z(f"p16_gcsr_drop{x}_s{s}") for x in range(8)]
    if b is not None and all(d is not None for d in Dg):
        sub = b["subj"][:, 0].astype(int); L = b["loss"].astype(float)
        M = np.array([[(Dg[k]["loss"].astype(float) - L)[sub == q].mean() for q in range(8)] for k in range(8)])
        rows.append(("GCSR, module deleted", (np.diag(M), np.array([np.delete(M[k], k).mean() for k in range(8)]), np.abs(M[~np.eye(8, dtype=bool)]).max())))
    print(f"  seed {s}:")
    for lab, r in rows:
        if r is None: print(f"    {lab:30s} not ready"); continue
        own, oth, mx = r; sel = own.mean() / oth.mean() if oth.mean() > 1e-9 else float("inf")
        print(f"    {lab:30s} own rise {own.mean():+.4f} (range {own.min():+.4f} to {own.max():+.4f}) | others {oth.mean():+.5f} (largest {mx:.1e}) | selectivity {sel:.1f}x")
print("\n17b, adding philosophy [predicted: plain new experts forget +0.002 to +0.05; GCSR new module and walls new group 0; plain fine-tune >= +0.10;"
      " plain replay +0.01 to +0.05; plain new experts and walls new group end below GCSR new module on philosophy; plain label row within 0.05 of GCSR's]")
ARMS = [("GCSR", "p16_base9_s{s}", None, [("label row", "p16_ad_emb_s{s}", "128"), ("new module", "p16_ad_new_s{s}", "11,648"),
                                          ("edit biology's module", "p16_ad_edit_s{s}", "11,392"), ("half replay", "p16_ad_rep_s{s}", "all")]),
        ("plain MoE", "p17_flat9_s{s}", None, [("label row", "p17_emb_s{s}", "128"), ("6 new experts", "p17_newexp_s{s}", "1.19M"),
                                               ("whole model, philosophy only", "p17_phonly_s{s}", "all"), ("half replay", "p17_phrep_s{s}", "all")]),
        ("walls", "p17_wbefore_s{s}", None, [("new private group", "p17_wgrp_s{s}", "1.19M")])]
for s in (0, 1):
    print(f"  seed {s}:")
    for model, base, _, arms in ARMS:
        b = z(base.format(s=s))
        if b is None: print(f"    {model}: base not ready"); continue
        L0 = b["loss"].astype(float); sub = b["subj"][:, 0].astype(int); ph, old = sub == 8, sub < 8
        print(f"    {model}: before: old {L0[old].mean():.4f}, philosophy {L0[ph].mean():.4f}")
        for lab, f, w in arms:
            a = z(f.format(s=s))
            if a is None: print(f"      {lab}: not ready"); continue
            assert np.array_equal(a["x"], b["x"]); A = a["loss"].astype(float)
            g = (L0[ph] - A[ph]).mean(1); fo = (A[old] - L0[old]).mean(1); bio = (A[sub == 2] - L0[sub == 2]).mean(); mx = np.abs(A[old] - L0[old]).max()
            print(f"      {lab:30s} weights {w:>6s} | philosophy after {A[ph].mean():.4f}, gain {g.mean():+.4f} ± {se(g):.4f} | old subjects {fo.mean():+.5f} ± {se(fo):.5f}"
                  f" (largest token change {mx:.1e}) | biology {bio:+.4f}")
