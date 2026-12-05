# theory.md section 8 with a third group size. Full width 2L, CONFLICT=3796, seed 0: m = 4, 11, 16 private experts per subject.
# Pooled token means (the exact identity Delta = pi_new Delta_new + pi_rep Delta_rep), + = walls better.
# Registered (12-02, fitted on m = 4 and 11): m = 16 gives Delta = +0.020, Delta_rep = -0.014; knowledge gain g = +0.046 constant in m.
import os, numpy as np
X = np.load("tokloss/fx32l2_flat_c3796_s0.npz")["x"]
SEEN = np.zeros((X.shape[0], X.shape[1] - 1), bool)
for i in range(X.shape[0]):
    s = {X[i, 0]}
    for t in range(X.shape[1] - 1): SEEN[i, t] = X[i, t + 1] in s; s.add(X[i, t + 1])
pr = SEEN.mean()
rows = []
print(f"pi_rep = {pr:.3f}\n  m  experts   Delta_new   Delta_rep   Delta    flat rep loss -> walls   flat new loss -> walls   flat all")
for m, E in ((4, 32), (11, 88), (16, 128)):
    a, b = f"tokloss/fx{E}l2_flat_c3796_s0.npz", f"tokloss/fx{E}l2_groups_c3796_s0.npz"
    if not (os.path.exists(a) and os.path.exists(b)): print(f"{m:3d}  {E:4d}      not run"); continue
    F, W = np.load(a)["loss"].astype(float), np.load(b)["loss"].astype(float)
    dn, dr = (F - W)[~SEEN].mean(), (F - W)[SEEN].mean(); d = (F - W).mean()
    rows.append((m, dn, dr, d))
    print(f"{m:3d}  {E:4d}   {dn:+9.4f}   {dr:+9.4f}   {d:+.4f}   {F[SEEN].mean():.3f} -> {W[SEEN].mean():.3f}          "
          f"{F[~SEEN].mean():.3f} -> {W[~SEEN].mean():.3f}          {F.mean():.4f}")
if len(rows) == 3:
    m, dn, dr, d = map(np.array, zip(*rows))
    print(f"\nprediction at m = 16: Delta +0.020, Delta_rep -0.014 | observed Delta {d[2]:+.4f}, Delta_rep {dr[2]:+.4f}")
    print(f"knowledge term across m: {', '.join(f'{v:+.3f}' for v in dn)} (law: constant +0.046)")
    neg = dr < 0
    if neg.sum() >= 2:
        b_, la = np.polyfit(np.log(m[neg]), np.log(-dr[neg]), 1)
        print(f"power law refit on the {neg.sum()} negative points: Delta_rep = -{np.exp(la):.2f} m^{b_:.2f}")
    # alternative with a floor: Delta_rep = c - a / m (copying damage shrinks like 1/m toward an asymptote c)
    A = np.c_[np.ones(3), 1 / m]; (c, a_), *_ = np.linalg.lstsq(A, dr, rcond=None)
    print(f"1/m law with asymptote (3 points, 2 parameters): Delta_rep = {c:+.3f} - {-a_:.3f}/m; residuals "
          + ", ".join(f"{v:+.4f}" for v in dr - (c + a_ / m)))
    gbar = dn.mean()
    print(f"break-even m* where {1 - pr:.3f} * {gbar:+.3f} + {pr:.3f} * Delta_rep(m) = 0 under the 1/m law: "
          + (f"{a_ / (-(1 - pr) * gbar / pr - c):.1f}" if (-(1 - pr) * gbar / pr - c) != 0 else "n/a"))
