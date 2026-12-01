"""Interference test: are subject experts better exactly where subjects DISAGREE about what comes next?
Conflict of a previous token a = Jensen-Shannon divergence between the 8 subjects' next-token distributions
P(next | a, subject) (train bigram counts), weighted by subject. Eval positions are bucketed by the conflict of the
token just before the predicted one."""
import numpy as np
from tokenizers import Tokenizer
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
tk = Tokenizer.from_file("data/tokenizer.json"); V = tk.get_vocab_size()
P = []  # per subject: sparse bigram counts as dict-like arrays
cnt_a = np.zeros((len(SUBJ), V))
pairs = []
for i, s in enumerate(SUBJ):
    x = np.load(f"data/{s}_train.npy").astype(np.int64)
    u, c = np.unique(x[:-1] * V + x[1:], return_counts=True)
    pairs.append((u, c)); cnt_a[i] = np.bincount(x[:-1], minlength=V)
allu = np.unique(np.concatenate([u for u, _ in pairs]))
M = np.zeros((len(SUBJ), len(allu)))
for i, (u, c) in enumerate(pairs): M[i, np.searchsorted(allu, u)] = c
a_of = allu // V
w = cnt_a / np.maximum(cnt_a.sum(0, keepdims=True), 1)            # P(subject | a)
p = M / np.maximum(cnt_a[:, a_of], 1)                              # P(next | a, subject)
mix = (w[:, a_of] * p).sum(0)                                      # P(next | a)
H = lambda q: -np.where(q > 0, q * np.log(np.where(q > 0, q, 1)), 0)
Hmix = np.bincount(a_of, H(mix), V)
Hsub = np.stack([np.bincount(a_of, H(p[i]), V) for i in range(len(SUBJ))])
js = Hmix - (w * Hsub).sum(0)                                      # JSD in nats = info subject gives about next token
js[cnt_a.sum(0) < 200] = np.nan
txt = [tk.decode([i]) for i in range(V)]
ok = np.flatnonzero(~np.isnan(js))
print("most conflicting previous tokens (nats of info the subject gives about the next token):")
print("  " + ", ".join(f"{txt[i]!r}:{js[i]:.2f}" for i in ok[np.argsort(-js[ok])][:30]))
M_ = {k: np.load(f"tokloss/L_{k}.npz") for k in ("token", "pfxd", "pfxe", "pfxdsh")}
prev = M_["token"]["x"][:, :-1]; L = M_["token"]["loss"]
c = js[prev]; tot = L.sum()
print(f"\n{'conflict of previous token':30s} {'tokens':>7s} {'loss share':>10s} {'MoE CE':>7s} | {'subj-MoE':>9s} {'MoE+info-MoE':>12s} {'real-random':>11s}")
qs = np.nanquantile(c, [0.5, 0.8, 0.95])
for name, m in (("low (bottom 50%)", c < qs[0]), ("medium (50-80%)", (c >= qs[0]) & (c < qs[1])),
                ("high (80-95%)", (c >= qs[1]) & (c < qs[2])), ("very high (top 5%)", c >= qs[2])):
    print(f"{name:30s} {m.mean():7.1%} {L[m].sum()/tot:10.1%} {L[m].mean():7.3f} | {(M_['pfxd']['loss']-L)[m].mean():+9.4f} "
          f"{(M_['pfxe']['loss']-L)[m].mean():+12.4f} {(M_['pfxd']['loss']-M_['pfxdsh']['loss'])[m].mean():+11.4f}")
