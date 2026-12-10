# Commit when confident (plan.md, registered 12-10 07:16). Same scores as softdoc_an.py (tiny Stack Exchange 1e-3 | s1, Wikipedia p9w | p12w).
# Nobody is told the subject: copy k is fed label k, the generalist a guessed label; w_k(t) ∝ prior_k exp(-beta * loss so far). Fixed: every
# document commits at token n. Confident: a document commits at the first token where one model holds weight >= tau, or at token n_max.
# Before the commit the blend serves; after it, the most likely model alone. Extra compute: 8 more models on each document's blended tokens.
# Settings picked on even documents under a compute budget (the fixed blend's even-document compute at n 16 and n 32); reported on odd ones.
import sys, numpy as np
w = sys.argv[1]; wiki = w in ("p9w", "p12w"); T = 128
if wiki: cop, G, D = [f"wdoc_{w}_sub{k}" for k in range(8)], (f"wdoc_{w}_gen_guess", f"wdoc_{w}_gen_told"), np.load("tokloss/wdocs_T128.npz")
else: cop, G, D = [f"doc_m8sub{k}_{w}" for k in range(8)], (f"doc_m8gen_guess_{w}", f"doc_m8gen_told_{w}"), np.load("tokloss/docs_T128.npz")
nv = D["nvalid"]; m = np.arange(T)[None] < nv[:, None]
def ld(n):
    z = np.load(f"tokloss/{n}.npz"); assert np.array_equal(z["x"], D["x"]), n; return z["loss"].astype(np.float64)[m]
doc_c = D["doc"]; dlen = np.bincount(doc_c, weights=nv).astype(int); ND = len(dlen); dsub = np.zeros(ND, int); dsub[doc_c] = D["subj"]
tok_doc = np.repeat(np.arange(ND), dlen); start = np.r_[0, np.cumsum(dlen)[:-1]]; pos = np.arange(len(tok_doc)) - start[tok_doc]
L = np.stack([ld(c) for c in cop] + [ld(G[0])]); told = ld(G[1]); own = L[dsub[tok_doc], np.arange(L.shape[1])]
cs = np.cumsum(L, 1); cum = cs - L - (cs - L)[:, start][:, tok_doc]
ev, od = tok_doc % 2 == 0, tok_doc % 2 == 1; dev, dod = np.arange(ND) % 2 == 0, np.arange(ND) % 2 == 1
gain = told[od].mean() - own[od].mean(); I = np.arange(L.shape[1])
def lse(a):
    mx = a.max(0); return mx + np.log(np.exp(a - mx[None]).sum(0))
def serve(lw, p):  # p: commit position per document
    c = lw[:, start + p].argmax(0); mix = -lse(lw - L); out = np.where(pos < p[tok_doc], mix, L[c[tok_doc], I]); return out, c
def stats(out, p, c, dm, tm):
    return out[tm].mean(), 8 * p[dm].sum() / dlen[dm].sum()
def report(name, out, p, c):
    won = sum((told - out)[od & (dsub[tok_doc] == q)].mean() > 0 for q in range(8)); bad = ((c < 8) & (c != dsub))[dod].mean()
    return (f"{name}: kept {100 * (told[od].mean() - out[od].mean()) / gain:5.1f}% | vs generalist told {(told - out)[od].mean():+.4f} ({won}/8)"
            f" | extra compute {8 * p[dod].sum() / dlen[dod].sum():4.0%} | wrong picks {100 * bad:.1f}%")
LW = {}
for bt in (0.5, 1.0, 2.0):
    for pg in (1 / 9, 0.5, 0.9):
        lp = np.log(np.r_[np.full(8, (1 - pg) / 8), pg])[:, None] - bt * cum; LW[bt, pg] = lp - lse(lp)[None]
print(f"{'Wikipedia' if wiki else 'Stack Exchange'} {w}: {ND} documents, mean length {dlen.mean():.0f}; odd: told gain {gain:.4f}")
for n in (16, 32):
    pf = np.minimum(n, dlen - 1)
    fx = min(((stats(*serve(LW[k], pf)[:1], pf, None, dev, ev)[0], k) for k in LW))[1]; out, c = serve(LW[fx], pf)
    budget = 8 * pf[dev].sum() / dlen[dev].sum()
    best = None
    for k, lw in LW.items():
        mw = lw.max(0)
        for tau in (0.9, 0.95, 0.99, 0.995, 0.999, 0.9999):
            for nmax in (16, 32, 64, 128, 256, 512):
                p = np.minimum.reduceat(np.where((mw >= np.log(tau)) | (pos >= nmax) | (pos == dlen[tok_doc] - 1), pos, 10 ** 9), start)
                if 8 * p[dev].sum() / dlen[dev].sum() > budget: continue
                o, _ = serve(lw, p); s = o[ev].mean()
                if best is None or s < best[0]: best = (s, k, tau, nmax, p)
    o2, c2 = serve(LW[best[1]], best[4])
    print(f"  budget of fixed n {n} ({budget:.0%} on even documents)")
    print("    " + report(f"fixed n {n:3d}          ", out, pf, c))
    print("    " + report(f"confident tau {best[2]}, n_max {best[3]}", o2, best[4], c2) + f" | beta, prior {best[1][0]}, {best[1][1]:.2f}")
