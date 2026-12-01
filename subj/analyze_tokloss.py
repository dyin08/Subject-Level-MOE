"""Where is the loss? Per-token validation losses (tokloss/*.npz, 64 windows x 8 subjects x 256 tokens).
Breaks the loss of the per-token MoE (L_token) down by token type / frequency / position, and shows where subject
models gain or lose against it (same eval tokens, paired)."""
import json, re, numpy as np
from tokenizers import Tokenizer
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
tk = Tokenizer.from_file("data/tokenizer.json"); V = tk.get_vocab_size()
txt = [tk.decode([i]) for i in range(V)]
cnt = sum(np.bincount(np.load(f"data/{s}_train.npy"), minlength=V) for s in SUBJ).astype(float)
rank = np.empty(V, int); rank[np.argsort(-cnt)] = np.arange(V)
# subject-specificity of a token: share of its train count in its most common subject
per = np.stack([np.bincount(np.load(f"data/{s}_train.npy"), minlength=V) for s in SUBJ]).astype(float)
spec = per.max(0) / np.maximum(per.sum(0), 1) / (per.sum(1).max() / per.sum())  # >1: concentrated in one subject

def cls(i):
    t = txt[i]
    if t.strip() == "": return "whitespace/newline"
    if re.fullmatch(r"\s?[\d.,]+", t): return "number"
    if re.fullmatch(r"\s?[^\w\s]+", t): return "punct/symbol/LaTeX"
    if t.startswith(" ") and rank[i] < 150: return "common word (top150)"
    if t.startswith(" "): return "other word start"
    return "word continuation"
C = np.array([cls(i) for i in range(V)])
M = {k: np.load(f"tokloss/L_{k}.npz") for k in ("token", "pfxd", "pfxe", "pfxdsh")}
base = M["token"]; y = base["x"][:, 1:]; L = base["loss"]; dpos = base["dpos"]; subj = base["subj"]
wpos = np.broadcast_to(np.arange(L.shape[1]), L.shape)
seen = np.zeros_like(L, bool)
for r in range(len(y)):
    first = {}
    for j, t in enumerate(base["x"][r]):
        if j > 0 and t in first: seen[r, j - 1] = True
        first.setdefault(t, j)
D = {k: M[k]["loss"] - L for k in ("pfxd", "pfxe")}; D["pfxd-vs-shuffled"] = M["pfxd"]["loss"] - M["pfxdsh"]["loss"]
tot = L.sum()

def table(name, groups):
    print(f"\n== {name}")
    print(f"{'group':28s} {'tokens':>7s} {'loss share':>10s} {'mean CE':>8s} | {'subj(pfxd)-MoE':>14s} {'MoE+info-MoE':>12s} {'real-random clusters':>20s}")
    for g, m in groups:
        if m.sum() == 0: continue
        print(f"{g:28s} {m.mean():7.1%} {L[m].sum()/tot:10.1%} {L[m].mean():8.3f} | {D['pfxd'][m].mean():+14.4f} {D['pfxe'][m].mean():+12.4f} {D['pfxd-vs-shuffled'][m].mean():+20.4f}")
ALL = np.ones_like(L, bool)
table("overall", [("all tokens", ALL)])
table("token type (of the token being predicted)", [(c, C[y] == c) for c in dict.fromkeys(C[y].ravel())])
fr = rank[y]
table("frequency rank of the predicted token", [(f"rank {a}-{b}", (fr >= a) & (fr < b)) for a, b in ((0, 100), (100, 1000), (1000, 4000), (4000, 10**9))])
sp = spec[y]
table("subject-specificity of the predicted token", [("generic (<1.5x)", sp < 1.5), ("somewhat (1.5-3x)", (sp >= 1.5) & (sp < 3)), ("subject-specific (>=3x)", sp >= 3)])
table("already appeared earlier in the window?", [("new in window", ~seen), ("repeat (copyable)", seen)])
table("position in the document", [(f"tokens {a}-{b}", (dpos >= a) & (dpos < b)) for a, b in ((0, 16), (16, 64), (64, 256), (256, 1024), (1024, 10**9))])
table("position in the model's window", [(f"pos {a}-{b}", (wpos >= a) & (wpos < b)) for a, b in ((0, 16), (16, 64), (64, 256))])
table("subject", [(s, subj == i) for i, s in enumerate(SUBJ)])
# highest-loss tokens
avg = np.bincount(y.ravel(), L.ravel(), V); n = np.bincount(y.ravel(), minlength=V)
ok = np.flatnonzero(n >= 30)
print("\nTokens carrying the most total loss (count, mean CE, share of all loss):")
for i in ok[np.argsort(-avg[ok])][:25]: print(f"  {txt[i]!r:16s} n={n[i]:5d}  CE {avg[i]/n[i]:.2f}  {avg[i]/tot:.2%}")
