# plan1_q.sh analysis. Every paired comparison is split into new targets (not yet in the window) and repeated targets (already in it),
# the split that showed walls add knowledge but break copying. + = second arm better. Paired per window over 1,024 windows, +/- s.e.
import json, re, os, numpy as np
def res(tag):
    try: return json.loads(re.search(r"^RESULT \S+ (\{.*\})", open(f"runs/{tag}.log").read(), re.M).group(1))
    except Exception: return None
def idle(r):  # layer-1 experts below half their fair share, and the busiest expert's load over the mean
    u = r.get("L1_util") if r else None
    return f"{sum(x < 0.5 / len(u) for x in u)}/{len(u)} idle, busiest {max(u) * len(u):.1f}x" if u else "?"
_rows = {}
for l in open("runs/conf.jsonl"):
    if l.strip(): r = json.loads(l); _rows[r.get("tag")] = r
print("1a. Tiny, CONFLICT=3700, 88 experts: loss_nat and layer-1 balance (from runs/conf.jsonl)")
for t in ("CEILT_flat", "CEILT_flat_s1", "CEILT_flat_s2", "CEILT_flat_aux05", "CEILT_flat_aux10", "CEILT_grp", "CEILT_grp_s1", "CEILT_grp_s2"):
    r = _rows.get(t); print(f"  {t:18} " + (f"{r['loss_nat']:.4f}  {idle(r)}" if r else "not run"))
X = np.load("tokloss/fx32l2_flat_c3796_s0.npz")["x"]
SEEN = np.zeros((X.shape[0], X.shape[1] - 1), bool)  # target x[:, t+1] already appeared in x[:, :t+1]
for i in range(X.shape[0]):
    s = {X[i, 0]}
    for t in range(X.shape[1] - 1): SEEN[i, t] = X[i, t + 1] in s; s.add(X[i, t + 1])
def pair(a, b, name):
    if not (os.path.exists(f"tokloss/{a}.npz") and os.path.exists(f"tokloss/{b}.npz")): print(f"  {name:52} not run"); return
    A, B = np.load(f"tokloss/{a}.npz"), np.load(f"tokloss/{b}.npz"); assert np.array_equal(A["x"], B["x"]) and np.array_equal(A["x"], X)
    d = A["loss"].astype(float) - B["loss"].astype(float)
    def part(m):
        w = np.array([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()]); return f"{w.mean():+.4f} ± {w.std(ddof=1) / np.sqrt(len(w)):.4f}"
    subj = A["subj"][:, 0].astype(int); won = sum(d[subj == k].mean() > 0 for k in range(8))
    print(f"  {name:52} all {part(np.ones_like(SEEN))} ({won}/8 subj) | new {part(~SEEN)} | repeated {part(SEEN)}")
print("\n1b. Full width 2L, 88 experts, CONFLICT=3796, seed 0: balanced flat rival")
for n in ("05", "10"):
    t = f"FX88L2_flat_aux{n}_c3796_s0"; r = res(t)
    if r: print(f"  {t}: loss_nat {r['loss_nat']:.4f}, {idle(r)} (aux 0.01 flat: {idle(res('FX88L2_flat_c3796_s0'))}; groups: {idle(res('FX88L2_groups_c3796_s0'))})")
    pair(f"fx88l2_flat_c3796_s0", f"fx88l2_flat_aux{n}_c3796_s0", f"flat aux 0.{n} vs flat aux 0.01")
    pair(f"fx88l2_flat_aux{n}_c3796_s0", "fx88l2_groups_c3796_s0", f"groups vs flat aux 0.{n}")
pair("fx88l2_flat_c3796_s0", "fx88l2_groups_c3796_s0", "groups vs flat aux 0.01 (reference)")
print("\n2. Full width 2L, 32 experts (4 per subject), always-on shared expert in both arms")
pair("fx32l2sh_flat_c3796_s0", "fx32l2sh_groups_c3796_s0", "groups vs flat, with shared expert")
pair("fx32l2_flat_c3796_s0", "fx32l2_groups_c3796_s0", "groups vs flat, without (reference)")
pair("fx32l2_flat_c3796_s0", "fx32l2sh_flat_c3796_s0", "flat: shared expert vs none")
pair("fx32l2_groups_c3796_s0", "fx32l2sh_groups_c3796_s0", "groups: shared expert vs none")
print("\n3. Full width 2L, 32 experts: walls in one layer only")
pair("fx32l2_flat_c3796_s0", "fx32l2g0_groups_c3796_s0", "walls in layer 0 only vs flat")
pair("fx32l2_flat_c3796_s0", "fx32l2g1_groups_c3796_s0", "walls in layer 1 only vs flat")
pair("fx32l2_flat_c3796_s0", "fx32l2_groups_c3796_s0", "walls in both layers vs flat (reference)")
