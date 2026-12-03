# plan2_q.sh (1): do flat models serve copying through a few busy shared experts? Reads routes/<tag>.npz (expert per token and layer,
# [L, N, T], same 1,024 windows as the per-token losses) and splits tokens by whether their target already appeared in the window.
# Written before running (12-02):
#   (a) flat 88 (aux 0.01), layer 1: its 5 busiest experts are enriched in repeated targets: repeated share among their tokens >= 0.60
#       (base rate 0.43). If not, the "copy experts" reading of the balancing result is wrong.
#   (b) the balanced flat (aux 0.05) has lower copy specialisation (normalised MI between expert and repeated/new) than flat aux 0.01.
#   (c) walls: within a subject, copy specialisation is lower with 4 experts per subject than with 11 (fewer experts to dedicate).
import numpy as np, os
X = np.load("tokloss/fx32l2_flat_c3796_s0.npz")["x"]
SEEN = np.zeros((X.shape[0], X.shape[1] - 1), bool)  # target x[:, t+1] already appeared in x[:, :t+1]
for i in range(X.shape[0]):
    s = {X[i, 0]}
    for t in range(X.shape[1] - 1): SEEN[i, t] = X[i, t + 1] in s; s.add(X[i, t + 1])
SUBJ = np.repeat(np.arange(8), X.shape[0] // 8)
def nmi(r, flag, E):  # I(expert; repeated) / H(repeated)
    j = np.zeros((E, 2)); np.add.at(j, (r.ravel(), flag.ravel().astype(int)), 1); p = j / j.sum()
    pe, pr = p.sum(1, keepdims=True), p.sum(0, keepdims=True); m = p > 0
    return float((p[m] * np.log(p[m] / (pe @ pr)[m])).sum() / -(pr * np.log(pr)).sum()), p
print(f"base rate of repeated targets: {SEEN.mean():.3f}\n")
print(f"{'model':30} layer  copy NMI  within-subject NMI  repeated share: 5 busiest / all   busiest 5 load   'copy experts' (>70% repeated)")
for tag, E in (("FX88L2_flat_c3796_s0", 88), ("FX88L2_flat_aux05_c3796_s0", 88), ("FX88L2_groups_c3796_s0", 88),
               ("FX32L2_flat_c3796_s0", 32), ("FX32L2_groups_c3796_s0", 32)):
    if not os.path.exists(f"routes/{tag}.npz"): print(tag, "missing"); continue
    R = np.load(f"routes/{tag}.npz")["nat"]; assert R.shape[1:] == SEEN.shape, (R.shape, SEEN.shape)
    for l in range(R.shape[0]):
        r = R[l]; m_all, p = nmi(r, SEEN, E)
        m_sub = np.mean([nmi(r[SUBJ == k], SEEN[SUBJ == k], E)[0] for k in range(8)])
        load = p.sum(1); top = np.argsort(-load)[:5]; rep_top = p[top, 1].sum() / load[top].sum()
        frac = p[:, 1] / np.maximum(load, 1e-12); cx = int(((frac > 0.7) & (load > 0.5 / E)).sum())
        print(f"{tag:30} {l:5d}  {m_all:8.3f}  {m_sub:17.3f}  {rep_top:22.2f} / {SEEN.mean():.2f}   {load[top].sum():14.1%}   {cx:3d} of {E}")
