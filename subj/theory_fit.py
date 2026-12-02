# theory_fit.py: fits and checks the quantitative models in theory.md from saved results only (no training, no GPU).
# A. inference: per-expert-call overhead   B. training: padding x imbalance   C. equal-time break-even
# D. conflict dose-response                 E. walls = knowledge gain + copying damage (and predictions for plan1_q.sh)
import json, glob, math, numpy as np

def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]
def tagged(tag):
    for f in glob.glob("runs/*.jsonl"):
        for l in open(f):
            if tag in l and l.strip():
                r = json.loads(l)
                if r.get("tag") == tag: return r

print("=" * 100 + "\nA. Inference: MoE time - dense time = kappa * (expert calls) + delta * tokens  (bench_time.py loop dispatch)")
T, L = 128, 2
for dev in ("mps", "cpu"):
    us = {(r["batch"], r["arm"]): r["us_per_token"] for r in rows(f"runs/bench_bs_{dev}.jsonl")}
    Bs = (1, 16, 64, 256)
    calls = lambda E, N: L * E * (1 - (1 - 1 / E) ** N)      # distinct experts hit per layer by N tokens (uniform router), times layers
    extra = lambda E, B: (us[(B, f"MoE {E} dispatch")] - us[(B, "dense 384")]) * B * T  # microseconds per forward
    # fit kappa, delta on MoE 88 only (least squares over the 4 batch sizes); then predict MoE 8 with no new parameters
    X = np.array([[calls(88, B * T), B * T] for B in Bs]); y = np.array([extra(88, B) for B in Bs])
    (kap, dl), *_ = np.linalg.lstsq(X, y, rcond=None)
    print(f"{dev.upper()}: kappa = {kap:.0f} us per expert call, delta = {dl:.3f} us per token")
    for E in (88, 8):
        for B in Bs:
            pred = kap * calls(E, B * T) + dl * B * T; obs = extra(E, B)
            print(f"   MoE {E:2d} batch {B:3d}: overhead observed {obs / 1000:7.1f} ms, model {pred / 1000:7.1f} ms ({(pred - obs) / obs:+.0%})"
                  + ("   <- fitted" if E == 88 else "   <- predicted"))
    tok = {B: B * T for B in Bs}
    print("   model ratio MoE88/MoE8 if each expert call cost nothing extra (kappa = 0): "
          + ", ".join(f"batch {B}: {(us[(B, 'dense 384')] * tok[B] + dl * tok[B]) / (us[(B, 'dense 384')] * tok[B] + dl * tok[B]):.2f}" for B in Bs))

print("=" * 100 + "\nB. Training step time: per-token cost ~ (1 - s) + s * mean padding factor (dispatch pads every expert to the busiest one)")
mps = {(r["batch"], r["arm"]): r["us_per_token"] for r in rows("runs/bench_bs_mps.jsonl")}
w = np.array([384, 768, 1536, 3072]); t256 = np.array([mps[(256, f"dense {h}")] for h in w])
slope, icpt = np.polyfit(w, t256, 1)
s = slope * 384 / mps[(256, "dense 384")]   # share of a balanced FFN (hid 384) in the per-token time, from the inference width sweep
print(f"FFN share s from the GPU width sweep at batch 256 (dense 384/768/1536/3072: {', '.join(f'{x:.2f}' for x in t256)} us): s = {s:.3f}")
phi = {}
for k in ("88", "8"):
    r = tagged(f"_spd2_{k}_b256_r1"); phi[k] = np.mean([max(r[f"L{l}_util"]) * len(r[f"L{l}_util"]) for l in (0, 1)])
    print(f"   MoE {k}: padding factor (busiest expert / mean), mean over 2 layers = {phi[k]:.2f}")
pred_r = ((1 - s) + s * phi["88"]) / ((1 - s) + s * phi["8"])
import re
def rate(f):
    t = {int(a): float(b) for a, b in re.findall(r"^step (\d+) loss \S+ t (\S+)", open(f).read(), re.M)}; return (t[999] - t[500]) / 499
st = {(k, b): min(rate(f"runs/SPD2_{k}_b{b}_r{i}.log") for i in (1, 2)) for k in ("88", "8", "8s") for b in (16, 64, 256)}
marg = (st[("88", 256)] - st[("88", 64)]) / (st[("8", 256)] - st[("8", 64)])
print(f"Predicted large-batch ratio MoE88/MoE8 (no free parameters): {pred_r:.3f}. Measured: marginal 64->256 {marg:.3f}; "
      f"at 256 {st[('88', 256)] / st[('8', 256)]:.3f}; at 64 {st[('88', 64)] / st[('8', 64)]:.3f}; at 16 {st[('88', 16)] / st[('8', 16)]:.3f}")
fx = {k: np.polyfit([16, 64, 256], [st[(k, b)] for b in (16, 64, 256)], 1) for k in ("88", "8")}
print(f"Linear fits t = a + b*batch: MoE 88 a = {fx['88'][1] * 1000:.0f} ms, MoE 8 a = {fx['8'][1] * 1000:.0f} ms (fixed per-step overhead, "
      f"difference {(fx['88'][1] - fx['8'][1]) * 1000:.0f} ms, not explained by FLOPs)")
d, E88, E8, h, V = 128, 88, 8, 384, 4096
flops = L * (6 * d * d + 2 * d * d + 4 * T * d + 4 * d * h) + 2 * d * V   # per layer: qkv, proj, attention (full T), FFN (two matrices); then unembedding
r_ideal = (flops + 2 * L * d * E88) / (flops + 2 * L * d * E8)
print(f"Ideal kernels (no padding, no per-call overhead): FLOPs per token {flops:,}; router adds 2*d*E per layer -> ratio {r_ideal:.3f}")

print("=" * 100 + "\nC. Equal training time (Phase 23). n(r) = (90,000 r - 30,000) / 8 own-subject steps per expert, r = MoE88/MoE8 step-time ratio")
M88, N0, L0, N1, L1 = 3.413, 7500, 3.423, 32402, 3.311
Ln = lambda n: L0 + (L1 - L0) * math.log(n / N0) / math.log(N1 / N0)
nstar = N0 * math.exp((M88 - L0) / (L1 - L0) * math.log(N1 / N0)); rstar = (8 * nstar + 30000) / 90000
print(f"Break-even: experts tie MoE 88 at n* = {nstar:,.0f} steps, i.e. r* = {rstar:.3f}. Subject experts win at equal time iff MoE 88's step costs "
      f"more than {rstar:.3f}x a MoE-8 step.")
for name, r in (("batch 16 (measured)", st[("88", 16)] / st[("8", 16)]), ("batch 256 (measured)", st[("88", 256)] / st[("8", 256)]),
                ("large batch, padding model", pred_r), ("ideal kernels", r_ideal)):
    n = (90000 * r - 30000) / 8; print(f"   {name:28} r = {r:.3f} -> {n:,.0f} steps -> lead {M88 - Ln(n):+.3f}")

print("=" * 100 + "\nD. Conflict dose-response, tiny model, 88 experts (+ = walls better). f = share of target tokens whose id is shuffled")
S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
v = np.concatenate([np.load(f"data/{x}_val.npy").astype(np.int64) for x in S])
f = {c: float(((v >= 300) & (v < 300 + c)).mean()) for c in (0, 100, 500, 1000, 2000, 3700)}
ln = lambda *tags: np.mean([tagged(t)["loss_nat"] for t in tags])
flat = {0: 3.907, 100: ln("D100_flat", "D100_flat_s1", "D100_flat_s2"), 500: ln("D500_flat"), 1000: ln("D1000_flat"),
        2000: ln("X88L_s0", "X88L_s1", "X88L_s2"), 3700: ln("CEILT_flat", "CEILT_flat_s1", "CEILT_flat_s2")}
grp = {0: ln("OGRP88_s0"), 100: ln("D100_grp"), 500: ln("D500_grp"), 1000: ln("D1000_grp"), 2000: ln("XGRP88_s0", "XGRP88_s1", "XGRP88_s2"),
       3700: ln("CEILT_grp", "CEILT_grp_s1", "CEILT_grp_s2")}
mix = {0: ln("SH40_c0"), 100: ln("SH40_c100", "SH40_c100_s1", "SH40_c100_s2"), 500: ln("SH40_c500"), 2000: ln("SH40_c2000", "SH40_c2000_s1", "SH40_c2000_s2")}
for name, arm in (("groups (11 private/subject)", grp), ("mixed (40 shared + 6 private)", mix)):
    cs = sorted(arm); F = np.array([f[c] for c in cs]); D = np.array([flat[c] - arm[c] for c in cs])
    G, H0 = np.polyfit(F, D, 1); res = D - (G * F + H0); r2 = 1 - (res ** 2).sum() / ((D - D.mean()) ** 2).sum()
    cgrid = np.arange(0, 3797); fgrid = np.array([((v >= 300) & (v < 300 + c)).mean() for c in range(0, 3797, 10)])
    cstar = int(np.arange(0, 3797, 10)[np.searchsorted(fgrid, -H0 / G)])
    print(f"{name}: gap = {G:.3f} f {H0:+.3f}  (R^2 {r2:.3f}); break-even f* = {-H0 / G:.3f}, about {cstar} shuffled ids")
    for c, ff, dd, rr in zip(cs, F, D, res): print(f"   {c:5d} ids, f = {ff:.3f}: gap {dd:+.3f}, residual {rr:+.3f}")
    print("   conflict cost per unit f (loss at f minus loss at f = 0, over f): flat "
          + ", ".join(f"{(flat[c] - flat[0]) / f[c]:.2f}" for c in cs if c) + " | this arm " + ", ".join(f"{(arm[c] - arm[0]) / f[c]:.2f}" for c in cs if c))

print("=" * 100 + "\nE. Walls = knowledge gain on new targets + copying damage on repeated targets (pooled token means, exact identity)")
X = np.load("tokloss/fx32l2_flat_c3796_s0.npz")["x"]
SEEN = np.zeros((X.shape[0], X.shape[1] - 1), bool)
for i in range(X.shape[0]):
    seen = {X[i, 0]}
    for t in range(X.shape[1] - 1): SEEN[i, t] = X[i, t + 1] in seen; seen.add(X[i, t + 1])
pr = SEEN.mean(); pn = 1 - pr
def split(a, b):
    A, B = (np.load(f"tokloss/{k}.npz")["loss"].astype(float) for k in (a, b)); dd = A - B
    return dd.mean(), dd[~SEEN].mean(), dd[SEEN].mean(), A[SEEN].mean(), B[SEEN].mean()
out = {}
for m, a, b in ((4, "fx32l2_flat_c3796_s0", "fx32l2_groups_c3796_s0"), (11, "fx88l2_flat_c3796_s0", "fx88l2_groups_c3796_s0")):
    tot, dn, dr, lfa, lga = split(a, b); out[m] = (dn, dr)
    print(f"full 2L, {m:2d} private experts/subject: total {tot:+.4f} = {pn:.3f} x {dn:+.4f} (new) + {pr:.3f} x {dr:+.4f} (repeated)"
          f" -> {pn * dn + pr * dr:+.4f}; repeated-target loss flat {lfa:.3f}, walls {lga:.3f}")
g = np.mean([out[4][0], out[11][0]])
beta = math.log(out[4][1] / out[11][1]) / math.log(11 / 4); Bc = -out[4][1] * 4 ** beta
mstar = (pr * Bc / (pn * g)) ** (1 / beta)
print(f"Fit (2 points, exact): knowledge gain g = {g:+.4f} (constant in m); copying damage = -{Bc:.2f} m^-{beta:.2f}")
print(f"   predicted break-even: m* = {mstar:.1f} private experts per subject")
for m in (8, 16, 22):
    print(f"   prediction m = {m:2d} ({8 * m} experts): total {pn * g - pr * Bc * m ** -beta:+.4f} (repeated {-Bc * m ** -beta:+.4f})")
print(f"Predictions for plan1_q.sh (4 private experts per subject; without changes: total {pn * out[4][0] + pr * out[4][1]:+.4f}):")
print(f"   (2) always-on shared expert, if it carries what copying needs: repeated -> 0, total -> {pn * out[4][0]:+.4f}")
print(f"   (3) H_out (damage comes from the last FFN writing over the copied signal): walls in layer 0 only: total in [0, {pn * out[4][0]:+.4f}];"
      f" walls in layer 1 only: total in [{pr * out[4][1]:+.4f}, {pn * out[4][0] + pr * out[4][1]:+.4f}]")
print(f"       H_in  (damage comes from early walls corrupting what attention matches on): the reverse order")
for tag, k in (("tiny 32 experts", "ceilt32_flat_s0"), ("full 2L 32", "fx32l2_flat_c3796_s0")):
    Lr = np.load(f"tokloss/{k}.npz")
    xs = Lr["x"]; sm = np.zeros((xs.shape[0], xs.shape[1] - 1), bool)
    for i in range(xs.shape[0]):
        seen = {xs[i, 0]}
        for t in range(xs.shape[1] - 1): sm[i, t] = xs[i, t + 1] in seen; seen.add(xs[i, t + 1])
    ll = Lr["loss"].astype(float); print(f"   copying skill of the flat model, {tag}: loss on repeated targets {ll[sm].mean():.3f}, on new {ll[~sm].mean():.3f}")
