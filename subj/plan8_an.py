# plan8 analysis (plan.md stage 1): one part trained per subject from the 90,000-step generalist, against that generalist given the
# same extra steps (its better learning rate). Same 1,024 windows, told the subject, paired per window; + = subject part better.
# Parts still running are reported on the subjects finished so far.
import os, numpy as np
def seen_mask(x):  # target already appeared earlier in the window
    m = np.zeros((x.shape[0], x.shape[1] - 1), bool)
    for i in range(x.shape[0]):
        s = {x[i, 0]}
        for t in range(x.shape[1] - 1): m[i, t] = x[i, t + 1] in s; s.add(x[i, t + 1])
    return m
base = np.load("tokloss/lib_tiny_d384_30k.npz"); x = base["x"]; subj = base["subj"][:, 0].astype(int); SEEN = seen_mask(x)
def load(n):
    if not os.path.exists(f"tokloss/{n}.npz"): return None
    z = np.load(f"tokloss/{n}.npz"); assert np.array_equal(z["x"], x); return z["loss"].astype(np.float64)
def experts(fmt):  # each subject's windows scored by that subject's model; rows of unfinished subjects are NaN
    e = np.full(SEEN.shape, np.nan); done = []
    for k in range(8):
        v = load(fmt.format(k=k))
        if v is not None: e[subj == k] = v[subj == k]; done.append(k)
    return e, done
def pair(a, b, rows):  # b - a per window on the given rows; + = a better
    d = (b - a)[rows]; S = SEEN[rows]; sj = subj[rows]
    w = lambda m: np.array([d[i][m[i]].mean() for i in range(len(d)) if m[i].any()])
    al = d.mean(1); won = sum(al[sj == q].mean() > 0 for q in np.unique(sj))
    return al.mean(), al.std(ddof=1) / np.sqrt(len(al)), won, w(~S).mean(), w(S).mean()
WEIGHTS = {"attn": 0.132, "emb": 0.524, "trunk": 0.707, "ffn": 1.575, "full": 2.282}  # stored weights added per subject (M), MoE 8
PRED = {("m8", "full"): "+0.08..+0.14", ("m8", "trunk"): "+0.05..+0.10", ("m8", "emb"): "+0.04..+0.09", ("m8", "ffn"): "+0.02..+0.06",
        ("m8", "attn"): "0..+0.03", ("m88", "trunk"): "+0.02..+0.06", ("m88", "emb"): "+0.02..+0.05", ("m88", "attn"): "under +0.02"}
for b, name in (("m8", "MoE 8"), ("m88", "MoE 88")):
    start = load(f"lib_cap_{b}gen_1e-3"); gens = {lr: load(f"p8_{b}_gen_{lr}") for lr in ("1e-3", "3e-4")}
    have = {lr: v for lr, v in gens.items() if v is not None}
    print(f"\n{name}: 90,000-step generalist {start.mean():.4f}; +20,000 mixed steps: " +
          ", ".join(f"lr {lr} {v.mean():.4f}" for lr, v in have.items()) + ("" if have else "not run"))
    if not have: continue
    G = have[min(have, key=lambda lr: have[lr].mean())]
    for p in ("attn", "emb", "trunk", "ffn", "full"):
        e, done = experts(f"p8_{b}_{p}" + "{k}")
        if not done: continue
        rows = np.isin(subj, done); a, se, won, n, r = pair(e, G, rows)
        print(f"  {p:5} +{WEIGHTS[p]:.2f}M per subject | loss {e[rows].mean():.4f} | vs generalist {a:+.4f} ± {se:.4f} ({won}/{len(done)}) | "
              f"new {n:+.4f} | repeated {r:+.4f} | predicted {PRED.get((b, p), '-')}" + ("" if len(done) == 8 else f"   [{len(done)} of 8 subjects so far]"))
