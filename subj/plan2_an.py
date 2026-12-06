# plan2_q.sh analysis: (4) the best walls design on real text, (2) 16 private experts per subject, (3a) equal-memory rival,
# (3b) fair-dispatch timing. Paired per window, +/- s.e.; + = second arm better. Split into new / repeated targets where possible.
import json, os, glob, numpy as np
def seen_mask(x):
    m = np.zeros((x.shape[0], x.shape[1] - 1), bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(x.shape[1] - 1): m[i, t] = x[i, t + 1] in s; s.add(x[i, t + 1])
    return m
_masks = {}
def pair(a, b, name, A=None, B=None):
    if A is None:
        if not (os.path.exists(f"tokloss/{a}.npz") and os.path.exists(f"tokloss/{b}.npz")): print(f"  {name:58} not run"); return
        A, B = np.load(f"tokloss/{a}.npz"), np.load(f"tokloss/{b}.npz")
    x = A["x"]; assert np.array_equal(x, B["x"])
    k = x.shape; SEEN = _masks.setdefault((k, x[:3].tobytes()), seen_mask(x))
    d = A["loss"].astype(float) - B["loss"].astype(float); subj = A["subj"][:, 0].astype(int)
    def part(m):
        w = np.array([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()]); return f"{w.mean():+.4f} ± {w.std(ddof=1) / np.sqrt(len(w)):.4f}"
    won = sum(d[subj == s].mean() > 0 for s in range(8))
    print(f"  {name:58} all {part(np.ones_like(SEEN))} ({won}/8) | new {part(~SEEN)} | repeated {part(SEEN)}")
    return d.mean()

print("4. Best walls design from plan1 on real text (11 private experts per subject; flat = same design minus the walls)")
print("  " + (open("runs/plan2_design.log").read().strip() if os.path.exists("runs/plan2_design.log") else "design not chosen yet"))
for D in ("shexp", "g0", "glast"):
    pair(f"rse_flat_{D}", f"rse_grp_{D}", f"Stack Exchange tiny, walls ({D}) vs flat")
    pair(f"rwkm_flat_{D}", f"rwkm_grp_{D}", f"languages mid size, walls ({D}) vs flat")

print("\n2. Full width 2L, CONFLICT=3796: 16 private experts per subject (theory.md section 8 predicts total +0.020, repeated -0.014)")
pair("fx128l2_flat_c3796_s0", "fx128l2_groups_c3796_s0", "128 experts: walls vs flat")
pair("fx88l2_flat_c3796_s0", "fx88l2_groups_c3796_s0", "88 experts (reference, seed 0)")

print("\n3a. Equal resident memory, real text (tiny): MoE 88 cut to each subject's k most-used experts vs MoE-8 subject experts")
G = np.load("tokloss/lib_cap_m88gen_1e-3.npz")
subx = {s: np.load(f"tokloss/lib_cap_m8sub{s}_1e-3.npz") for s in range(8)}
rows = G["subj"][:, 0].astype(int)
SUB = {"x": G["x"], "subj": G["subj"], "loss": np.concatenate([subx[s]["loss"][rows == s] for s in range(8)])}
assert all(np.array_equal(subx[s]["x"], G["x"]) for s in range(8))
print(f"  full MoE 88 {G['loss'].mean():.4f} (18.0M weights resident) | MoE-8 subject experts {SUB['loss'].mean():.4f} (2.3M resident)")
pair(None, None, "subject experts vs full MoE 88 (reference)", A=G, B=SUB)
for k in (8, 16, 32):
    f = f"tokloss/prune_m88_k{k}.npz"
    if not os.path.exists(f): print(f"  pruned k={k}: not run"); continue
    P = np.load(f); print(f"  MoE 88 pruned to {k} experts per layer per subject: {P['loss'].mean():.4f}")
    pair(None, None, f"subject experts vs pruned MoE 88, k={k}", A=P, B=SUB)

print("\n3b. Inference time, fair dispatch (microseconds per token; capacity = fixed slots, no GPU sync; padded = training dispatch)")
for f in sorted(glob.glob("runs/bench2*_*.jsonl")) + sorted(glob.glob("runs/bench3*_*.jsonl")):  # bench3 = idle-machine re-run (12-06)
    us = {}
    for l in open(f):
        r = json.loads(l); us[(r["batch"], r["arm"])] = r["us_per_token"]
    print(f"  {f}")
    for b in sorted({k[0] for k in us}):
        g = lambda a: us.get((b, a), float("nan"))
        print(f"    batch {b:3d}: dense {g('dense 384'):.2f} | capacity: MoE 8 {g('MoE 8 capacity'):.2f}, MoE 11 {g('MoE 11 capacity'):.2f}, "
              f"MoE 88 {g('MoE 88 capacity'):.2f} (88/8 {g('MoE 88 capacity') / g('MoE 8 capacity'):.2f}) | padded 88/8 "
              f"{g('MoE 88 padded') / g('MoE 8 padded'):.2f} | loop 88/8 {g('MoE 88 dispatch') / g('MoE 8 dispatch'):.2f}")
