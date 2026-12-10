# Blend once per document (plan.md, registered 12-10 01:25). Whole validation documents (mk_docs.py, doc_score.sh). Nobody is told the
# subject: copy k is fed label k, the generalist a guessed label. Weights w_k(t) ∝ prior_k exp(-beta * loss of model k on the document so
# far); the blend serves the first n tokens of each document, then the most likely model serves the rest. Extra compute: 8 more models on
# min(n, length) tokens of each document. beta and the generalist's prior are picked on even documents; reported on odd ones.
# Usage: python3 softdoc_an.py p10 | p11 (full width) | 1e-3 | s1 (tiny) | p9w | p12w (Wikipedia, tiny; registered 12-10 06:32). Prediction: keeps 80-100% of the told gain at n 64 (tiny) and
# n 128 (full width), below 60% falsifies; tiny n 64 vs MoE 88 with a guessed label +0.02 to +0.05.
import sys, numpy as np
w = sys.argv[1]; full = w in ("p10", "p11"); wiki = w in ("p9w", "p12w"); T = 256 if full else 128
if wiki:
    cop = [f"wdoc_{w}_sub{k}" for k in range(8)]; riv = {"generalist": (f"wdoc_{w}_gen_guess", f"wdoc_{w}_gen_told")}; NS = (8, 16, 32, 64, 128)
elif full:
    cop = [f"doc_{w}_full{k}" for k in range(8)]; riv = {"generalist": (f"doc_{w}_gen_guess", f"doc_{w}_gen_told")}; NS = (16, 32, 64, 128, 256)
else:
    cop = [f"doc_m8sub{k}_{w}" for k in range(8)]; NS = (16, 32, 64, 128)
    riv = {"MoE 8": (f"doc_m8gen_guess_{w}", f"doc_m8gen_told_{w}"), "MoE 88": (f"doc_m88gen_guess_{w}", f"doc_m88gen_told_{w}")}
D = np.load(f"tokloss/{'w' if wiki else ''}docs_T{T}.npz"); nv = D["nvalid"]; m = np.arange(T)[None] < nv[:, None]
def ld(n):
    z = np.load(f"tokloss/{n}.npz"); assert np.array_equal(z["x"], D["x"]), n; return z["loss"].astype(np.float64)[m]
doc_c = D["doc"]; dlen = np.bincount(doc_c, weights=nv).astype(int); ND = len(dlen); dsub = np.zeros(ND, int); dsub[doc_c] = D["subj"]
tok_doc = np.repeat(np.arange(ND), dlen); start = np.r_[0, np.cumsum(dlen)[:-1]]; pos = np.arange(len(tok_doc)) - start[tok_doc]
gname = list(riv)[0]
L = np.stack([ld(c) for c in cop] + [ld(riv[gname][0])]); R = {k: (ld(a), ld(b)) for k, (a, b) in riv.items()}
own = L[dsub[tok_doc], np.arange(L.shape[1])]
cs = np.cumsum(L, 1); cum = cs - L - (cs - L)[:, start][:, tok_doc]          # loss on the document's earlier tokens
ev, od = (tok_doc % 2 == 0), (tok_doc % 2 == 1); dod = np.arange(ND) % 2 == 1
def lse(a, ax=0):
    mx = a.max(ax, keepdims=True); return (mx + np.log(np.exp(a - mx).sum(ax, keepdims=True))).squeeze(ax)
def run(beta, pg, n):
    lp = np.log(np.r_[np.full(8, (1 - pg) / 8), pg])[:, None] - beta * cum; lw = lp - lse(lp)[None]; mix = -lse(lw - L)
    at = np.minimum(start + n, start + dlen - 1); c = lw[:, at].argmax(0)       # choice after the first n tokens
    out = np.where(pos < n, mix, L[c[tok_doc], np.arange(L.shape[1])]); return out, c
told_gen = R[gname][1]; gain = told_gen[od].mean() - own[od].mean()
def cmp(a, out):
    d = np.bincount(tok_doc, weights=a - out, minlength=ND)[dod]; won = sum((a - out)[od & (dsub[tok_doc] == q)].mean() > 0 for q in range(8))
    return f"{(a - out)[od].mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)) / dlen[dod].mean():.4f} ({won}/8)"
print(f"{'Wikipedia ' + w if wiki else 'full width ' + w if full else 'tiny ' + w}: {ND} documents ({dod.sum()} reported), mean length {dlen.mean():.0f} | odd documents: "
      f"{gname} told {told_gen[od].mean():.4f}, guessed {R[gname][0][od].mean():.4f} | copies told {own[od].mean():.4f} | told gain {gain:.4f}"
      + "".join(f" | {k} told {b[od].mean():.4f}, guessed {a[od].mean():.4f}" for k, (a, b) in R.items() if k != gname))
print("  n | kept | " + " | ".join(f"vs {k} told | vs {k} guessed" for k in R) + " | extra compute | wrong picks | beta, generalist prior")
for n in NS:
    b = min(((run(bt, pg, n)[0][ev].mean(), bt, pg) for bt in (0.5, 1.0, 2.0) for pg in (1 / 9, 0.5, 0.9)))
    out, c = run(b[1], b[2], n); long = dod & (dlen > n)
    print(f"  {n:3d} | {100 * (told_gen[od].mean() - out[od].mean()) / gain:5.1f}% | " + " | ".join(f"{cmp(bb, out)} | {cmp(a, out)}" for k, (a, bb) in R.items())
          + f" | {8 * np.minimum(n, dlen).sum() / dlen.sum():.0%} | {100 * ((c < 8) & (c != dsub))[long].mean():.1f}% | {b[1]}, {b[2]:.2f}")
