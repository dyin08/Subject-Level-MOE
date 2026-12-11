"""Subject-expert MoE on Stack Exchange text: does chunk routing produce genuine subject experts?

FFN variants (--ffn):
  dense               : plain FFN (hidden --hid)
  moe                 : E experts, top-1, router mode --route:
      token           : per-token routing
      chunk           : fixed chunks of --chunk tokens; chunk k routed by mean hidden state of chunk k-1
                        (chunk 0: its first token)  [causal]
      label           : oracle, expert = true subject of the token (needs E == #subjects)  [upper bound]
      doc             : expert = cluster of the token's whole document (document embeddings clustered by
                        embed_docs.py, --doc_route <name>, e.g. mini8 / minirc8): the cluster is the "subject"
                        [document-level oracle: needs the whole document's embedding]
      cluster         : c-BTM style fixed router: expert = tf-idf cluster (clusters/<--cl_file>.npz) of a context
                        window, constant per chunk of --chunk tokens. --cl_ctx: prev (previous chunk; chunk 0 uses
                        token 0) [causal] | prefix (all tokens before the chunk) [causal] | window (whole sequence)
                        [non-causal reference]
      randchunk       : random expert per chunk (random-cluster control, no content information)
      randseq         : random expert per sequence (c-BTM's random-cluster baseline)
  hybrid              : general bank (--experts experts of width --hid, per-token router) PLUS subject bank
                        (--experts experts of width --subj_hid), output y = g_i G_i(h) + lambda(h) S_k(h), lambda =
                        sigmoid(w.h + b) a learned per-token gate. All trained jointly from scratch. Subject expert k
                        from --subj: doc (document cluster --doc_route) | label (true subject) | cluster (causal,
                        --cl_file/--cl_ctx of the previous chunk) | self (cluster of the model's OWN token embeddings
                        averaged over the previous chunk; centres learned online by balanced EMA k-means; no extra
                        network, ~free) | slide (same, but PER TOKEN from a sliding window of the last --chunk
                        tokens including the current one: no chunk boundaries, reacts to topic changes) | randchunk (random per chunk: control) | token (its own learned per-token router: control
                        with two generic banks). Removal/swap/exposure tests then probe the SUBJECT bank.
  slot                : TWEAK 1. Per-token router over 9 candidates = 8 general experts + the CURRENT cluster's subject
                        expert (cluster from --subj, e.g. slide); top-2, renormalised gates. Subject expert used only where
                        the router picks it. Its logit gets a bonus fading over the first --lam_warm of training.
                        Experts --hid wide (use 256: two 256-wide experts per token = one 512-wide).
  delta               : TWEAK 2. Ordinary per-token MoE (--experts x --hid) whose chosen expert gets a per-cluster
                        low-rank adjustment of its first layer: gelu(h W1_i + (h U_k) V_k) W2_i, rank --sub_rank,
                        k = cluster from --subj. Compute-match with --hid 488 (rank 16) against 8 x 512.
  film                : TWEAK 3. Ordinary per-token MoE (--experts x --hid, full width) whose chosen expert's hidden
                        units are scaled and shifted per cluster: gelu(h W1_i * (1 + g_k) + b_k) W2_i (~0.4% extra compute).
  --delta_rank r>0    : experts = shared base FFN + per-expert rank-r deltas (else independent experts)
  --edl b             : Expert Divergence Learning (Li et al. 2026) loss with weight b: per layer, mean router softmax
                        per domain, loss = mean over domain pairs of -log JSD. Domain of a token (training only)
                        = --edl_labels: subject (true labels) | <cluster file> (tf-idf cluster of the token's own
                        --chunk window, e.g. kmeans, kmeans32, randcent) | random<K> (uniform random label per chunk)
                        | doc:<name> (each token gets its whole document's cluster, precomputed by embed_docs.py)
  --nudge w           : extra router loss: cross-entropy of router logits vs subject label (E == #subjects)

Training data: mix of 'natural' windows (one subject) and 'spliced' sequences (segments from different subjects).
Evaluation (written to --out, routes to --routes):
  per-subject loss, spliced loss near/far from switches, routing purity (NMI, matched accuracy, purity),
  removal test (ban each subject's matched expert in every layer), swap test (force subject s text through
  subject s' experts).
  --xm_out: exposure-matched single-expert test. For each (layer, expert): ban the expert in that layer only (the
  next-ranked expert takes over; downstream layers recomputed). Its subject = the subject most of its tokens come
  from. Interaction = loss damage on own-subject tokens minus damage on other-subject tokens, measured three ways:
  ordinary (all tokens), routed (only tokens that reached the expert), matched (routed tokens, compared within bins
  of gate, gate margin, baseline loss and position, so own/other tokens have equal exposure).
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

p = argparse.ArgumentParser()
p.add_argument("--ffn", default="moe")
p.add_argument("--route", default="token")
p.add_argument("--chunk", type=int, default=64)
p.add_argument("--cl_file", default="kmeans")
p.add_argument("--cl_ctx", default="prev")
p.add_argument("--edl", type=float, default=0.0)
p.add_argument("--edl_labels", default="subject")
p.add_argument("--experts", type=int, default=8)
p.add_argument("--delta_rank", type=int, default=0)
p.add_argument("--nudge", type=float, default=0.0)
p.add_argument("--aux", type=float, default=0.01)
p.add_argument("--d", type=int, default=256)
p.add_argument("--hid", type=int, default=512)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--T", type=int, default=256)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--spliced_frac", type=float, default=0.5)
p.add_argument("--seg_mean", type=float, default=96)
p.add_argument("--subjects", default="math,physics,biology,chemistry,cs,law,history,cooking")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--eval_seqs", type=int, default=32)
p.add_argument("--tag", default="")
p.add_argument("--out", default="runs/results.jsonl")
p.add_argument("--routes", default="")
p.add_argument("--save", default="")
p.add_argument("--doc_route", default="mini8")  # --route doc: cluster file whose per-document labels pick the expert
p.add_argument("--subj", default="doc")       # --ffn hybrid: how the subject bank picks its expert
p.add_argument("--subj_hid", type=int, default=256)
p.add_argument("--lam_mode", default="gate")  # hybrid subject weight: gate (learned sigmoid) | one (fixed 1) | floor (0.5..1)
#   | warm (fixed 1 for the first --lam_warm of training, then hand over to the gate over 10%; gate starts at 0.9)
#   | ste (gate scales the output, but the subject expert always gets its FULL gradient, as if lambda = 1)
p.add_argument("--lam_warm", type=float, default=0.3)
p.add_argument("--sub_rank", type=int, default=16)
p.add_argument("--n_clusters", type=int, default=0)  # delta/film: number of clusters (default --experts)
p.add_argument("--slot_bonus", type=float, default=2.0)
p.add_argument("--cl_embed", default="")  # per-token MoE + learned embedding of this per-token cluster file added to the input
p.add_argument("--load", default="")      # evaluate a saved checkpoint instead of training
p.add_argument("--xm_out", default="")
p.add_argument("--out_subj", default="")  # output-level subject expert: cluster (expert = document cluster) | token (per-token router)
p.add_argument("--lam_src", default="h")  # hybrid: lambda computed from the layer input h, or from gen = the general expert's output
p.add_argument("--tokloss_out", default="")  # with --load: save per-token val losses (+ tokens, subject, position in document) and exit
p.add_argument("--gen_drop", type=float, default=0.0)   # hybrid (idea 2): drop the general expert on this fraction of tokens in training
p.add_argument("--subj_first", type=float, default=0.0) # hybrid (idea 3): only subject experts for this fraction of training, then general joins (ramp 5%)
p.add_argument("--out_boost", action="store_true")      # out_subj: base trained alone; subject bank trained to fill the gap between the base's
                                                        # (fixed) prediction and the true next token
p.add_argument("--ag_w", type=float, default=1.0)       # out_subj eval: logits = base + w * subject correction (autoguidance-style; w>1 extrapolates)
p.add_argument("--branch_at", default="0.15,0.3,0.45")  # --ffn branch: training fractions at which every expert splits in two
p.add_argument("--branch_subj", type=int, default=0)     # --ffn branch: this many top tree levels are decided by the subject/cluster label
p.add_argument("--prof", action="store_true")   # out_subj "professor": hard on/off gate with a budget, trained on whether the
                                                 # professor actually lowered the loss; professor trained on the gap (base fixed)
p.add_argument("--budget", type=float, default=0.2)  # prof: fraction of tokens the professor is consulted on
p.add_argument("--split_every", type=int, default=250)    # --ffn abranch: check for a useful split this often (steps)
p.add_argument("--split_window", default="0.02,0.6")      # --ffn abranch: splits allowed only in this fraction of training
p.add_argument("--split_thresh", type=float, default=0.02)  # --ffn abranch: min fraction of a leaf's gradient energy a split must resolve
p.add_argument("--split_mode", default="learned")          # --ffn abranch: learned (split along the tokens' own conflict) | subject
p.add_argument("--clone_at", type=float, default=0.5)   # --ffn clone: fraction of training after which every expert is cloned per subject
p.add_argument("--clone_n", type=int, default=8)        # --ffn clone: copies per expert
p.add_argument("--clone_mode", default="subject")       # subject (copy = true subject) | random (copy = random id per document, via --doc_route pfxsh8) | learned (second-level token router)
p.add_argument("--init", default="")                    # start training from this checkpoint (unlike --load, which skips training)
p.add_argument("--train_subj", type=int, default=-1)    # train on this subject only (ceiling check); evaluation still covers all subjects
p.add_argument("--freeze_base", action="store_true")  # train only the follow-up module (ow1/ow2/orouter); the general model stays fixed
p.add_argument("--slot_k", type=int, default=2)  # --ffn slot: experts used per token (1 = strict either/or: one general expert OR the subject expert)
p.add_argument("--gate_cost", type=float, default=0.01)  # out_subj: cost per unit of gate opening (after warm-up)
p.add_argument("--swap_out", default="")  # with --load and --ffn delta: cluster-swap test of the per-cluster adjustments    # write the exposure-matched expert test here (with --load: only that)
args = p.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.environ.get("DATADIR", "data"))  # DATADIR=data_wiki: Wikipedia in 8 languages
dev = os.environ.get("DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(args.seed)
meta = json.load(open(os.path.join(DATA, "meta.json")))
SUBJ = args.subjects.split(",")
S, V, T = len(SUBJ), meta["vocab"], args.T
_load0 = lambda s, split: np.load(os.path.join(DATA, f"{s}_{split}.npy")).astype(np.int64)
# CONFLICT=n: each subject gets its own fixed shuffle of token ids 300..300+n, so the same context calls for a
# different next token in different subjects (train and val alike)
_CONF = int(os.environ.get("CONFLICT", "0"))
def load(s, split):
    a = _load0(s, split)
    if _CONF:
        m = np.arange(V); m[300:300 + _CONF] = 300 + np.random.default_rng(1000 + SUBJ.index(s)).permutation(_CONF); a = m[a]
    return a
TRAIN = [load(s, "train") for s in SUBJ]
VAL = [load(s, "val") for s in SUBJ]
FIXED = ("label", "doc", "cluster", "randchunk", "randseq")
HYB = args.ffn == "hybrid"
HASSUB = args.ffn in ("hybrid", "slot", "delta", "film")
NCL = args.n_clusters or args.experts  # models with a cluster-chosen subject component
PROGRESS = 0.0  # fraction of training done (set in the training loop)
PROF_MODE = "gate"  # prof eval: gate | on | off
SUB_SHIFT = 0  # clone swap test: use the copy of subject (s + SUB_SHIFT) % n instead of s
FORCE_CRID = None  # swap test: apply this cluster's adjustment to every token
ADJ_OFF = False    # swap test: switch the per-cluster adjustment off
if args.cl_embed: args.doc_route = args.cl_embed
DOC_ROUTED = args.route in ("doc", "group") or (args.ffn == "clone" and args.clone_mode == "random") or (args.ffn == "abranch" and args.split_mode == "subject") or (args.ffn == "branch" and args.branch_subj > 0) or args.out_subj == "cluster" or (HASSUB and args.subj == "doc") or bool(args.cl_embed)          # routing labels are document clusters
FIXED_ROUTE = args.route in FIXED or (HYB and args.subj != "token")     # the analysed bank's routing is fixed
if HASSUB: assert args.route == "token", "hybrid/slot/delta: general bank is per-token routed"
if args.route == "label" or args.nudge > 0:
    assert args.experts == S, "label routing / nudge need one expert per subject"


# ---------------- data ----------------
DOC = DOCV = None
_dn = args.doc_route if DOC_ROUTED else args.edl_labels[4:] if args.edl_labels.startswith("doc:") else None
if _dn:
    DOC, DOCV = ([np.load(os.path.join(HERE, "clusters", f"{_dn}_{s}_{sp}_tok.npy")).astype(np.int64) for s in SUBJ] for sp in ("train", "val"))
LAST_DOM = None  # document-cluster labels of the last training batch [n, T+1]
LAST_POS = None  # position of every token of the last batch in its subject's stream [n, T+1]


# SPECSEL=top:f | bot:f : training windows come only from the fraction f of 512-token blocks that are most (top) or least (bot)
# subject-specific. Block score = mean over its tokens of log p(token | this subject) - log p(token | all subjects), unigram counts.
_SEL = os.environ.get("SPECSEL", ""); _BLK = 512; ALLOWED = None
if _SEL:
    _cnt = [np.bincount(st, minlength=V) + 1.0 for st in TRAIN]; _g = np.log(sum(_cnt) / sum(c.sum() for c in _cnt))
    _mode, _f = _SEL.split(":"); _f = float(_f); ALLOWED = []
    for _st, _c in zip(TRAIN, _cnt):
        _nb = len(_st) // _BLK; _sc = (np.log(_c / _c.sum()) - _g)[_st[:_nb * _BLK]].reshape(_nb, _BLK).mean(1)
        _o = np.argsort(_sc); _k = max(1, int(round(_nb * _f))); ALLOWED.append(_o[-_k:] if _mode == "top" else _o[:_k])
    print("SPECSEL", _SEL, "blocks per subject", [len(a) for a in ALLOWED], flush=True)
def _off(s, L, rng, streams):
    if ALLOWED is not None and streams is TRAIN: return int(rng.choice(ALLOWED[s])) * _BLK + int(rng.integers(_BLK - L))
    return rng.integers(len(streams[s]) - L)


_NEWP = float(os.environ.get("NEWP", "-1")); _REPLAY = float(os.environ.get("REPLAY", "0"))  # add-a-subject replay: share of training windows from the last (new) subject
def natural(n, rng, streams):
    x = np.zeros((n, T + 1), np.int64); y = np.zeros((n, T + 1), np.int64); d = np.zeros((n, T + 1), np.int64); pz = np.zeros((n, T + 1), np.int64)
    for i in range(n):
        s = rng.integers(S) if args.train_subj < 0 or streams is not TRAIN else args.train_subj
        if _REPLAY > 0 and streams is TRAIN and args.train_subj >= 0 and rng.random() < _REPLAY: s = rng.integers(S)   # REPLAY=p: share of a specialist's windows drawn from all subjects
        if _NEWP >= 0 and streams is TRAIN: s = S - 1 if rng.random() < _NEWP else rng.integers(S - 1)
        st = streams[s]; o = _off(s, T + 1, rng, streams)
        x[i] = st[o:o + T + 1]; y[i] = s; pz[i] = np.arange(o, o + T + 1)
        if DOC is not None: d[i] = (DOC if streams is TRAIN else DOCV)[s][o:o + T + 1]
    natural.d = d; natural.p = pz
    return x, y


def spliced(n, rng, streams):
    x = np.zeros((n, T + 1), np.int64); y = np.zeros((n, T + 1), np.int64); d = np.zeros((n, T + 1), np.int64); pz = np.zeros((n, T + 1), np.int64)
    for i in range(n):
        t, prev = 0, -1
        while t < T + 1:
            s = rng.integers(S - 1); s = s + (s >= prev) if prev >= 0 else rng.integers(S)
            L = min(T + 1 - t, max(16, int(rng.geometric(1 / args.seg_mean))))
            st = streams[s]; o = _off(s, L, rng, streams)
            x[i, t:t + L] = st[o:o + L]; y[i, t:t + L] = s; pz[i, t:t + L] = np.arange(o, o + L)
            if DOC is not None: d[i, t:t + L] = (DOC if streams is TRAIN else DOCV)[s][o:o + L]
            t += L; prev = s
    spliced.d = d; spliced.p = pz
    return x, y


def batch(n, rng, streams=TRAIN):
    k = int(round(n * args.spliced_frac)) if args.train_subj < 0 else 0
    global LAST_DOM, LAST_POS
    xs, ys = zip(natural(n - k, rng, streams), spliced(k, rng, streams))
    LAST_DOM = np.concatenate([natural.d, spliced.d]); LAST_POS = np.concatenate([natural.p, spliced.p])
    return np.concatenate(xs), np.concatenate(ys)


# ---------------- model ----------------
class MoE(nn.Module):
    def __init__(s):
        super().__init__()
        E, d, h, r = args.experts, args.d, args.hid, args.delta_rank
        if r > 0:
            s.w1s = nn.Parameter(torch.randn(d, h) / math.sqrt(d)); s.w2s = nn.Parameter(torch.randn(h, d) / math.sqrt(h))
            s.a1 = nn.Parameter(torch.randn(E, d, r) / math.sqrt(d)); s.b1 = nn.Parameter(torch.randn(E, r, h) * 0.5 / math.sqrt(r))
            s.a2 = nn.Parameter(torch.randn(E, h, r) / math.sqrt(h)); s.b2 = nn.Parameter(torch.randn(E, r, d) * 0.5 / math.sqrt(r))
        else:
            s.w1 = nn.Parameter(torch.randn(E, d, h) / math.sqrt(d)); s.w2 = nn.Parameter(torch.randn(E, h, d) / math.sqrt(h))
        s.upc = bool(os.environ.get("UPCYCLE"))  # UPCYCLE=1: experts carry the dense layer's biases; with --init from a dense checkpoint, every expert starts as a copy of it
        if s.upc: s.b1 = nn.Parameter(torch.zeros(E, h)); s.b2 = nn.Parameter(torch.zeros(E, d))
        s.router = nn.Linear(d, E, bias=False)
        _sx = int(os.environ.get("SHEXP", "0"))  # SHEXP=n: one shared FFN (hidden n) on every token, added to the routed expert's output (DeepSeekMoE-style shared expert)
        if _sx: s.shw1 = nn.Parameter(torch.randn(d, _sx) / math.sqrt(d)); s.shw2 = nn.Parameter(torch.randn(_sx, d) / math.sqrt(_sx))
        if os.environ.get("GBIAS"): s.gbias = nn.Parameter(torch.zeros(NCL, E))  # learned per-subject router bias on top of the GSOFT prior
        # GCSR=1: the team's GCSR residual beside the MoE: a generic low-rank residual (rank 28) plus K subject deviations (rank 22)
        # centered on their mean, mixed by a soft router with a null choice and a sigmoid gate; the subject label is the group, with a
        # router prior in the first 30% of steps and a persistent router loss (0.0095). GCSR=gen: the generic residual alone, rank 28 + 22K.
        # Output weights start at zero, so a model continued from a checkpoint starts unchanged.
        _gc = os.environ.get("GCSR")
        if _gc:
            K = int(os.environ.get("GCSR_K", "8")); s.gK = K; rg = 28 + (22 * K if _gc == "gen" else 0)
            s.gA = nn.Parameter(torch.randn(d, rg) / math.sqrt(d)); s.gB = nn.Parameter(torch.zeros(rg, d))
            if _gc != "gen":
                s.sA = nn.Parameter(torch.randn(K, d, 22) / math.sqrt(d)); s.sB = nn.Parameter(torch.zeros(K, 22, d))
                s.cr = nn.Linear(d, K + 1, bias=False); nn.init.zeros_(s.cr.weight); s.cg = nn.Linear(d, 1)
        s.force = None   # LongTensor [B,T] of expert ids to use instead of the router's choice
        s.ban = None     # list of expert ids the router may not pick

    def experts(s, buf):  # buf [E, n, d] -> [E, n, d], each slice through its own expert
        if args.delta_rank > 0:
            z = F.gelu(buf @ s.w1s + torch.bmm(torch.bmm(buf, s.a1), s.b1))
            return z @ s.w2s + torch.bmm(torch.bmm(z, s.a2), s.b2)
        if getattr(s, "upc", False): return torch.bmm(F.gelu(torch.bmm(buf, s.w1) + s.b1[:, None]), s.w2) + s.b2[:, None]
        return torch.bmm(F.gelu(torch.bmm(buf, s.w1)), s.w2)

    def route_input(s, h):
        if args.route != "chunk":
            return h
        B, Tn, d = h.shape; C = args.chunk; nc = Tn // C
        hc = h.view(B, nc, C, d)
        rep = torch.cat([hc[:, :1, 0], hc.mean(2)[:, :-1]], 1)
        return rep.unsqueeze(2).expand(B, nc, C, d).reshape(B, Tn, d)

    def forward(s, h, labels):
        logits = s.router(s.route_input(h))
        _gl = os.environ.get("GLAYERS")  # GLAYERS=0 or 1 or 0,1: walls only in these layers (default: all)
        if args.route == "group" and (_gl is None or getattr(s, "lid", -1) in [int(v) for v in _gl.split(",")]):  # hierarchical: document cluster picks a group of E/NCL experts, token router picks within it
            gs = args.experts // NCL
            _g = s.rid % NCL if os.environ.get("GRPMOD") else s.rid  # GRPMOD: label = subject*8 + random doc id; group by the random part
            _sh = int(os.environ.get("GSHARE", "0"))  # GSHARE=n: experts 0..n-1 are open to every subject; the rest are split into subject groups
            _e = torch.arange(args.experts, device=h.device)
            _soft = float(os.environ.get("GSOFT", "0"))  # GSOFT=x: other subjects' private experts are handicapped by x in the router instead of forbidden
            _m = (_e >= _sh) & (((_e - _sh) // max(1, (args.experts - _sh) // NCL)) != _g[..., None])
            if _sh and _soft: logits = logits - _soft * _m + (s.gbias[_g] if hasattr(s, "gbias") else 0)
            elif _sh: logits = logits.masked_fill(_m, float("-inf"))
            else: logits = logits.masked_fill((_e // gs) != _g[..., None], float("-inf"))
        if s.ban is not None:
            logits = logits.clone(); logits[..., s.ban] = float("-inf")
        probs = logits.softmax(-1)
        if s.force is not None:
            idx = s.force
        elif args.route in FIXED:
            idx = s.rid
            if s.ban is not None:  # removed subject's tokens fall back to the next expert
                for b in s.ban:
                    idx = torch.where(idx == b, (idx + 1) % args.experts, idx)
        else:
            idx = probs.argmax(-1)
        gate = torch.ones_like(idx, dtype=h.dtype)[..., None] if args.route in FIXED else probs.gather(-1, idx[..., None])
        if getattr(s, "upc", False): gate = 1 + gate - gate.detach()  # UPCYCLE: output x1, so the copied dense model is unchanged at the start; the router gets the usual gradient
        # TOPK=2: each token goes through its two highest-scoring experts, outputs weighted by their router probabilities renormalised
        # over the two (Mixtral-style). Per-token routing only. Unset: top-1, unchanged.
        _k2 = os.environ.get("TOPK") == "2" and s.force is None and args.route not in FIXED
        if _k2:
            g2, i2 = probs.topk(2, -1); idx, idx2 = i2[..., 0], i2[..., 1]; g2 = g2 / g2.sum(-1, keepdim=True)
        def disp(ix):  # batched dispatch: sort tokens by expert, pad to the largest group, one bmm per weight
            fh, fi = h.reshape(-1, h.shape[-1]), ix.reshape(-1)
            order = torch.argsort(fi); ids = fi[order]
            counts = torch.bincount(fi, minlength=args.experts)
            rank = torch.arange(ids.numel(), device=h.device) - (torch.cumsum(counts, 0) - counts)[ids]
            _up = float(os.environ.get("UNPAD", "0"))  # UNPAD=x: if padding would exceed x times the tokens, run each expert on its own tokens (same results, less memory)
            # BUCKET=1: group sizes rounded up to a few fixed sizes, so MPS builds a bounded set of shapes (same results; UNPAD's
            # varying shapes grew host memory without limit). Unpadded: each expert runs on a window of its rounded size over a
            # zero-extended copy, and rows past its own tokens are masked to zero.
            _bk = os.environ.get("BUCKET") == "1"
            _rnd = lambda m: -(-m // max(16, 1 << max(0, m.bit_length() - 3))) * max(16, 1 << max(0, m.bit_length() - 3))
            if _up and args.delta_rank == 0 and not getattr(s, "upc", False) and args.experts * int(counts.max()) > _up * fi.numel():
                xs, ends = fh[order], torch.cumsum(counts, 0).tolist()
                if _bk:
                    n_ = xs.shape[0]; xe = torch.cat([xs, xs.new_zeros(n_ + 16, xs.shape[1])]); ob = xs.new_zeros(2 * n_ + 16, xs.shape[1])
                    ar = torch.arange(2 * n_ + 16, device=xs.device)
                    for e, (a, b) in enumerate(zip([0] + ends[:-1], ends)):
                        if b > a:
                            M = _rnd(b - a); y = F.gelu(xe[a:a + M] @ s.w1[e]) @ s.w2[e]
                            ob[a:a + M] += y * (ar[:M] < b - a).to(y.dtype)[:, None]
                    ob = ob[:n_]
                else:
                    ob = torch.cat([F.gelu(xs[a:b] @ s.w1[e]) @ s.w2[e] for e, (a, b) in enumerate(zip([0] + ends[:-1], ends)) if b > a])
            else:
                mx = int(counts.max())
                if _bk: mx = _rnd(mx)
                buf = fh.new_zeros(args.experts, mx, fh.shape[-1]).index_put((ids, rank), fh[order])
                ob = s.experts(buf)[ids, rank]
            return torch.empty_like(fh).index_put((order,), ob).view_as(h)
        if _k2:
            out = disp(idx) * g2[..., :1] + disp(idx2) * g2[..., 1:]; gate = torch.ones_like(gate)
        else:
            out = disp(idx)
        if not s.training:
            top2 = probs.topk(2, -1).values; s.last_gm = (top2[..., 0], top2[..., 0] - top2[..., 1])
        onehot = F.one_hot(idx, args.experts).float()
        if _k2: onehot = (onehot + F.one_hot(idx2, args.experts).float()) / 2  # balance counts both choices
        aux = args.experts * (onehot.mean((0, 1)) * probs.mean((0, 1))).sum()
        if args.edl > 0 and s.training:
            aux = aux + (args.edl / args.aux) * edl_loss(probs, s.dom)
        if args.nudge > 0:
            aux = aux + (args.nudge / args.aux) * F.cross_entropy(logits.reshape(-1, args.experts), labels.reshape(-1))
        res = out * gate
        if hasattr(s, "shw1"): res = res + F.gelu(h @ s.shw1) @ s.shw2
        if hasattr(s, "gA"):
            res = res + F.gelu(h @ s.gA) @ s.gB
            if hasattr(s, "sA"):
                K = s.gK; keep = torch.ones(K, device=h.device, dtype=h.dtype)
                _dr = os.environ.get("GCSR_DROP")  # GCSR_DROP=c: remove subject c's deviation (and its router choice); centering over the rest
                if _dr: keep[int(_dr)] = 0
                Sx = torch.einsum("btkr,krd->btkd", F.gelu(torch.einsum("btd,kdr->btkr", h, s.sA)), s.sB) * keep[:, None]
                # GCSR_NEW=1: the last module is a new subject's: left out of the centering and open only to that subject's tokens
                _nw = bool(os.environ.get("GCSR_NEW")); cw = keep.clone()
                if _nw: cw[K - 1] = 0
                Dv = Sx - torch.einsum("k,btkd->btd", cw / cw.sum(), Sx)[:, :, None]
                if _nw: Dv = torch.where((torch.arange(K, device=h.device) == K - 1)[:, None], Sx, Dv)
                cl = s.cr(h); lab = labels.clamp(max=K - 1); _np = bool(os.environ.get("GCSR_NOPRIOR"))  # GCSR_NOPRIOR=1: no router prior or router loss
                if s.training and not _np and PROGRESS < 0.3: cl = cl + 2.0 * F.one_hot(lab, K + 1).to(cl.dtype)
                if _dr: cl = cl.masked_fill(F.one_hot(torch.tensor(int(_dr), device=h.device), K + 1).bool(), float("-inf"))
                if _nw: cl = cl.masked_fill(((torch.arange(K + 1, device=h.device) == K - 1) & (lab != K - 1)[..., None]), float("-inf"))
                res = res + torch.sigmoid(s.cg(h)) * torch.einsum("btk,btkd->btd", cl.softmax(-1)[..., :K], Dv)
                if s.training and not _np: aux = aux + (0.0095 / args.aux) * F.cross_entropy(cl.reshape(-1, K + 1), lab.reshape(-1))
        return res, aux, idx


def dispatch(h, idx, w1, w2, E):  # top-1 batched dispatch: each token through expert idx
    fh, fi = h.reshape(-1, h.shape[-1]), idx.reshape(-1)
    order = torch.argsort(fi); ids = fi[order]
    counts = torch.bincount(fi, minlength=E)
    rank = torch.arange(ids.numel(), device=h.device) - (torch.cumsum(counts, 0) - counts)[ids]
    buf = fh.new_zeros(E, int(counts.max()), fh.shape[-1]).index_put((ids, rank), fh[order])
    ob = torch.bmm(F.gelu(torch.bmm(buf, w1)), w2)[ids, rank]
    return torch.empty_like(fh).index_put((order,), ob).view_as(h)


class SubjBank(nn.Module):  # subject experts; expert chosen by s.rid (fixed) or its own router (--subj token)
    def __init__(s):
        super().__init__()
        K, d, h = args.experts, args.d, args.subj_hid
        s.w1 = nn.Parameter(torch.randn(K, d, h) / math.sqrt(d)); s.w2 = nn.Parameter(torch.randn(K, h, d) / math.sqrt(h))
        s.router = nn.Linear(d, K, bias=False)
        s.force = s.ban = s.rid = None

    def forward(s, h, labels):
        K = args.experts; tok = args.subj == "token"
        logits = s.router(h)
        if s.ban is not None:
            logits = logits.clone(); logits[..., s.ban] = float("-inf")
        probs = logits.softmax(-1)
        if s.force is not None:
            idx = s.force
        elif tok:
            idx = probs.argmax(-1)
        else:
            idx = s.rid
            if s.ban is not None:
                for b in s.ban: idx = torch.where(idx == b, (idx + 1) % K, idx)
        if not s.training:
            top2 = probs.topk(2, -1).values; s.last_gm = (top2[..., 0], top2[..., 0] - top2[..., 1])
        out = dispatch(h, idx, s.w1, s.w2, K)
        if not tok:
            return out, h.new_zeros(()), idx
        aux = K * (F.one_hot(idx, K).float().mean((0, 1)) * probs.mean((0, 1))).sum()
        return out * probs.gather(-1, idx[..., None]), aux, idx


class Hybrid(nn.Module):  # y = general (per-token MoE) + lambda(h) * subject expert
    def __init__(s):
        super().__init__()
        s.gen, s.subj = MoE(), SubjBank()
        s.lam = nn.Linear(args.d, 1); nn.init.zeros_(s.lam.weight); nn.init.zeros_(s.lam.bias)
        if args.lam_mode == "warm": nn.init.constant_(s.lam.bias, math.log(9))  # gate starts at 0.9 when it takes over

    def forward(s, h, labels):
        g, a1, _ = s.gen(h, labels)
        o, a2, idx = s.subj(h, labels)
        lam = torch.sigmoid(s.lam(g.detach() if args.lam_src == "gen" else h))
        if args.lam_mode == "one": lam = torch.ones_like(lam)
        elif args.lam_mode == "floor": lam = 0.5 + 0.5 * lam
        elif args.lam_mode == "warm" and s.training:
            t = min(1.0, max(0.0, (PROGRESS - args.lam_warm) / 0.1))  # 0 = forced on, 1 = gate
            lam = (1 - t) + t * lam
        elif args.lam_mode == "ste":  # forward: lam*S; gradient into S: as if lam = 1
            if not s.training: s.last_lam = lam[..., 0]
            return g + lam * o + (1 - lam).detach() * (o - o.detach()), a1 + a2, idx
        if s.training and args.subj_first > 0:  # idea 3: subject experts learn alone first
            ramp = min(1.0, max(0.0, (PROGRESS - args.subj_first) / 0.05)); g = g * ramp
            if PROGRESS < args.subj_first: lam = torch.ones_like(lam)
        if s.training and args.gen_drop > 0:    # idea 2: subject expert must stand alone on dropped tokens
            keep = (torch.rand(lam.shape, device=h.device) >= args.gen_drop).to(h.dtype)
            g = g * keep; lam = keep * lam + (1 - keep)
        if not s.training: s.last_lam = lam[..., 0]
        return g + lam * o, a1 + a2, idx


class Slot(nn.Module):  # TWEAK 1: subject expert as a 9th candidate inside the per-token router, top-2
    def __init__(s):
        super().__init__()
        E, d, h = args.experts, args.d, args.hid
        s.w1 = nn.Parameter(torch.randn(2 * E, d, h) / math.sqrt(d)); s.w2 = nn.Parameter(torch.randn(2 * E, h, d) / math.sqrt(h))
        s.router = nn.Linear(d, E + 1, bias=False)  # 0..E-1 general experts, E = "the subject expert of this cluster"
        s.rid = None

    def forward(s, h, labels):
        E = args.experts
        logits = s.router(h)
        if s.training and args.slot_bonus > 0:
            bonus = args.slot_bonus * max(0.0, 1 - PROGRESS / max(1e-9, args.lam_warm))
            logits = torch.cat([logits[..., :E], logits[..., E:] + bonus], -1)
        probs = logits.softmax(-1)
        K = args.slot_k
        top, idx = probs.topk(K, -1); g = top / top.sum(-1, keepdim=True) if K > 1 else top
        bank = torch.where(idx == E, E + s.rid[..., None].expand_as(idx), idx)  # subject slot -> expert E + cluster
        out = sum(g[..., j:j + 1] * dispatch(h, bank[..., j], s.w1, s.w2, 2 * E) for j in range(K))
        used = F.one_hot(idx, E + 1).float().sum(-2)  # [B, T, E+1]
        aux = (E + 1) / K * (used.mean((0, 1)) * probs.mean((0, 1))).sum()
        if not s.training: s.last_lam = used[..., E]  # 1 where the subject expert was picked
        return out, aux, None  # evaluated by loss and subject-slot usage, not by the bank tests


class FilmMoE(MoE):  # TWEAK 3: per-token MoE, chosen expert's hidden units scaled/shifted by the token's cluster
    def __init__(s):
        super().__init__()
        s.G = nn.Parameter(torch.zeros(NCL, args.hid)); s.Bt = nn.Parameter(torch.zeros(NCL, args.hid)); s.crid = None

    def forward(s, h, labels):
        E = args.experts
        logits = s.router(h)
        if s.ban is not None:
            logits = logits.clone(); logits[..., s.ban] = float("-inf")
        probs = logits.softmax(-1)
        idx = s.force if s.force is not None else probs.argmax(-1)
        gate = probs.gather(-1, idx[..., None])
        if not s.training:
            top2 = probs.topk(2, -1).values; s.last_gm = (top2[..., 0], top2[..., 0] - top2[..., 1])
        fh, fi, fk = h.reshape(-1, h.shape[-1]), idx.reshape(-1), s.crid.reshape(-1)
        order = torch.argsort(fi); ids = fi[order]
        counts = torch.bincount(fi, minlength=E)
        rank = torch.arange(ids.numel(), device=h.device) - (torch.cumsum(counts, 0) - counts)[ids]
        M = int(counts.max())
        buf = fh.new_zeros(E, M, fh.shape[-1]).index_put((ids, rank), fh[order])
        pre = torch.bmm(buf, s.w1)
        if not ADJ_OFF:
            ko = fk[order]
            pre = pre * (1 + fh.new_zeros(E, M, args.hid).index_put((ids, rank), s.G[ko])) \
                + fh.new_zeros(E, M, args.hid).index_put((ids, rank), s.Bt[ko])
        ob = torch.bmm(F.gelu(pre), s.w2)[ids, rank]
        out = torch.empty_like(fh).index_put((order,), ob).view_as(h)
        aux = E * (F.one_hot(idx, E).float().mean((0, 1)) * probs.mean((0, 1))).sum()
        return out * gate, aux, idx


class DeltaMoE(MoE):  # TWEAK 2: per-token MoE + per-cluster low-rank adjustment of the chosen expert's first layer
    def __init__(s):
        super().__init__()
        K, d, h, r = NCL, args.d, args.hid, args.sub_rank
        s.U = nn.Parameter(torch.randn(K, d, r) / math.sqrt(d)); s.V = nn.Parameter(torch.zeros(K, r, h))
        s.crid = None

    def forward(s, h, labels):
        E, K = args.experts, NCL
        logits = s.router(h)
        if s.ban is not None:
            logits = logits.clone(); logits[..., s.ban] = float("-inf")
        probs = logits.softmax(-1)
        idx = s.force if s.force is not None else probs.argmax(-1)
        gate = probs.gather(-1, idx[..., None])
        if not s.training:
            top2 = probs.topk(2, -1).values; s.last_gm = (top2[..., 0], top2[..., 0] - top2[..., 1])
        fh, fi, fk = h.reshape(-1, h.shape[-1]), idx.reshape(-1), s.crid.reshape(-1)
        a = torch.einsum("nd,kdr->nkr", fh, s.U).gather(1, fk[:, None, None].expand(-1, 1, args.sub_rank))[:, 0]  # [N, r]
        dp = fh.new_zeros(fh.shape[0], args.hid)
        for k in ([] if ADJ_OFF else range(K)):
            m = fk == k
            if m.any(): dp[m] = a[m] @ s.V[k]
        order = torch.argsort(fi); ids = fi[order]
        counts = torch.bincount(fi, minlength=E)
        rank = torch.arange(ids.numel(), device=h.device) - (torch.cumsum(counts, 0) - counts)[ids]
        M = int(counts.max())
        buf = fh.new_zeros(E, M, fh.shape[-1]).index_put((ids, rank), fh[order])
        dbuf = fh.new_zeros(E, M, args.hid).index_put((ids, rank), dp[order])
        ob = torch.bmm(F.gelu(torch.bmm(buf, s.w1) + dbuf), s.w2)[ids, rank]
        out = torch.empty_like(fh).index_put((order,), ob).view_as(h)
        aux = E * (F.one_hot(idx, E).float().mean((0, 1)) * probs.mean((0, 1))).sum()
        return out * gate, aux, idx


class FFN(nn.Module):
    def __init__(s):
        super().__init__()
        s.l1, s.l2 = nn.Linear(args.d, args.hid), nn.Linear(args.hid, args.d)

    def forward(s, h, labels):
        return s.l2(F.gelu(s.l1(h))), h.new_zeros(()), None


class BranchMoE(nn.Module):
    """Branching MoE: a binary tree of experts that grows during training. Starts with one expert per layer; at each
    --branch_at point every current expert is copied into two children (same weights + tiny noise, optimizer state
    copied), so general knowledge learned so far is inherited and each child then only gets updates from its own
    tokens. Routing walks the tree per token per layer from the current hidden state (or, for the top --branch_subj
    levels, from a learned per-subject decision). Final size = E leaves, one active per token (same as flat MoE)."""
    def __init__(s):
        super().__init__()
        E, d, h = args.experts, args.d, args.hid
        s.D = int(round(math.log2(E))); assert 2 ** s.D == E
        s.w1 = nn.Parameter(torch.randn(E, d, h) / math.sqrt(d)); s.w2 = nn.Parameter(torch.randn(E, h, d) / math.sqrt(h))
        s.nodes = nn.Linear(d, E - 1)                       # one decision per internal node (heap order)
        s.sb = nn.Parameter(0.5 * torch.randn(E - 1, 256))  # subject-level nodes: learned left/right per cluster label
        s.register_buffer("depth", torch.tensor(0))
        s.force = s.ban = None

    def split(s, opt):
        k = int(s.depth)
        if k >= s.D: return
        with torch.no_grad():
            for p in range(2 ** k):
                src, dst = p << (s.D - k), (2 * p + 1) << (s.D - k - 1)
                for W in (s.w1, s.w2):
                    W[dst] = W[src] + 0.01 * W[src].std() * torch.randn_like(W[src])
                    st = opt.state.get(W, {})
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in st: st[key][dst] = st[key][src]
        s.depth += 1

    def forward(s, h, labels):
        k = int(s.depth); nl = s.nodes(h)
        node = torch.zeros(h.shape[:2], dtype=torch.long, device=h.device); path = torch.zeros_like(node)
        gate = torch.ones(h.shape[:2], device=h.device, dtype=h.dtype); aux = h.new_zeros(())
        for lvl in range(k):
            lg = s.sb[node, labels] if lvl < args.branch_subj else nl.gather(-1, node[..., None])[..., 0]
            p = torch.sigmoid(lg); bit = (p > 0.5).long()
            gate = gate * torch.where(bit == 1, p, 1 - p)
            fn, fp = node.reshape(-1), p.reshape(-1)  # balance: each node sends ~half its tokens each way
            cnt = torch.zeros(args.experts - 1, device=h.device).index_add(0, fn, torch.ones_like(fp))
            sp = torch.zeros_like(cnt).index_add(0, fn, fp)
            used = cnt > 0
            aux = aux + 20 * ((sp[used] / cnt[used] - 0.5) ** 2).mean()
            node = 2 * node + 1 + bit; path = 2 * path + bit
        leaf = path << (s.D - k)
        if s.force is not None: leaf = s.force
        if s.ban is not None:
            for b in s.ban: leaf = torch.where(leaf == b, (leaf + 1) % args.experts, leaf)
        if not s.training: s.last_gm = (gate, gate)
        out = dispatch(h, leaf, s.w1, s.w2, args.experts)
        return out * (gate / gate.detach())[..., None], aux, leaf


class CloneMoE(nn.Module):
    """Late subject branching on a per-token MoE. E "function" experts with an ordinary per-token router train normally
    until --clone_at; then every expert is cloned into --clone_n copies that inherit its weights and optimizer state.
    From then on the token router still picks the function expert and the copy is picked by the subject
    (--clone_mode subject), a random per-document id (random) or a learned second-level token router (learned).
    All E*n experts exist as parameters from the start; one is active per token (= a flat MoE with E*n experts)."""
    def __init__(s):
        super().__init__()
        E, n, d, h = args.experts, args.clone_n, args.d, args.hid
        s.w1 = nn.Parameter(torch.randn(E * n, d, h) / math.sqrt(d)); s.w2 = nn.Parameter(torch.randn(E * n, h, d) / math.sqrt(h))
        s.router = nn.Linear(d, E, bias=False)
        if args.clone_mode == "learned": s.router2 = nn.Linear(d, E * n, bias=False)
        s.register_buffer("cloned", torch.tensor(False)); s.force = s.ban = None

    @torch.no_grad()
    def clone(s, opt):
        E, n = args.experts, args.clone_n
        for W in (s.w1, s.w2):
            st = opt.state.get(W, {})
            for e in range(E):
                for c in range(1, n):
                    W[e * n + c] = W[e * n] + 0.01 * W[e * n].std() * torch.randn_like(W[e * n])
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in st: st[key][e * n + c] = st[key][e * n]
        s.cloned.fill_(True)

    def forward(s, h, labels):
        E, n = args.experts, args.clone_n; B, Tn, d = h.shape
        logits = s.router(h)
        if s.ban is not None:
            logits = logits.clone(); logits[..., s.ban] = float("-inf")
        probs = logits.softmax(-1); idx = probs.argmax(-1) if s.force is None else s.force
        gate = probs.gather(-1, idx[..., None])
        aux = E * (F.one_hot(idx, E).float().mean((0, 1)) * probs.mean((0, 1))).sum()
        sub = torch.zeros_like(idx)
        if bool(s.cloned):
            if args.clone_mode == "learned":
                p2 = s.router2(h).view(B, Tn, E, n).gather(2, idx[..., None, None].expand(B, Tn, 1, n))[:, :, 0].softmax(-1)
                sub = p2.argmax(-1); g2 = p2.gather(-1, sub[..., None]); gate = gate * (g2 / g2.detach())
                aux = aux + n * (F.one_hot(sub, n).float().mean((0, 1)) * p2.mean((0, 1))).sum()
            else:
                sub = (labels + SUB_SHIFT) % n
        if not s.training:
            top2 = probs.topk(2, -1).values; s.last_gm = (top2[..., 0], top2[..., 0] - top2[..., 1])
        return dispatch(h, idx * n + sub, s.w1, s.w2, E * n) * gate, aux, idx


class AdaptBranch(nn.Module):
    """Adaptive branching MoE. Starts with ONE expert per layer. While training, it records for each leaf expert the
    per-token gradients on that expert's output (what each token wants the expert to change). A leaf is split only when
    its tokens clearly want different things: 2-means on those gradients; gain = share of the leaf's gradient energy
    that becomes coherent when the two groups get separate experts (0 = everyone wants the same change, 1 = two groups
    pull in exactly opposite directions). The best leaf splits if gain > --split_thresh; children inherit the parent's
    weights and optimizer state; the new routing node is initialised to separate the two groups (ridge fit on the
    tokens' inputs) and then trained; no balance constraint, so a split can be 90/10 if that is what the data wants.
    --split_mode subject: the split must follow subject lines (subjects are grouped by their mean gradient), so every
    branch is a group of subjects. Max --experts leaves = same final size as the flat MoE."""
    def __init__(s):
        super().__init__()
        E, d, h = args.experts, args.d, args.hid; MX = 2 * E - 1
        s.w1 = nn.Parameter(torch.randn(E, d, h) / math.sqrt(d)); s.w2 = nn.Parameter(torch.randn(E, h, d) / math.sqrt(h))
        s.nw = nn.Parameter(torch.zeros(MX, d)); s.nb = nn.Parameter(torch.zeros(MX))
        s.register_buffer("left", torch.full((MX,), -1)); s.register_buffer("right", torch.full((MX,), -1))
        s.register_buffer("lexp", torch.full((MX,), -1)); s.lexp[0] = 0
        s.register_buffer("subj_node", torch.zeros(MX, dtype=torch.bool)); s.register_buffer("side", torch.zeros(MX, 256))
        s.register_buffer("nn_", torch.tensor(1)); s.register_buffer("ne_", torch.tensor(1))
        s.force = s.ban = None; s.samples = {}; s.splits = []

    def forward(s, h, labels):
        E = args.experts; B, Tn, d = h.shape
        node = torch.zeros((B, Tn), dtype=torch.long, device=h.device); gate = torch.ones((B, Tn), device=h.device, dtype=h.dtype)
        s._guard = h.new_zeros(())
        for _ in range(E):
            internal = s.left[node] >= 0
            if not bool(internal.any()): break
            lg = torch.where(s.subj_node[node], 4.0 * s.side[node, labels], (h * s.nw[node]).sum(-1) + s.nb[node])
            p = torch.sigmoid(lg); bit = p > 0.5
            gate = torch.where(internal, gate * torch.where(bit, p, 1 - p), gate)
            if s.training and not bool(s.subj_node[node[internal]].all()):
                fn, fp = node[internal], p[internal]
                cnt = torch.zeros(len(s.nb), device=h.device).index_add(0, fn, torch.ones_like(fp))
                sp = torch.zeros_like(cnt).index_add(0, fn, fp); u = (cnt > 0) & ~s.subj_node
                s._guard = s._guard + (F.relu((sp[u] / cnt[u] - 0.5).abs() - 0.4) ** 2).sum() * 100
            node = torch.where(internal, torch.where(bit, s.right[node], s.left[node]), node)
        ex = s.lexp[node]
        if s.force is not None: ex = s.force
        if s.ban is not None:
            for b in s.ban: ex = torch.where(ex == b, (ex + 1) % int(s.ne_), ex)
        out = dispatch(h, ex, s.w1, s.w2, E)
        if s.training and out.requires_grad:
            s._cap = (h.detach().reshape(-1, d), node.reshape(-1), labels.reshape(-1))
            out.register_hook(lambda g: setattr(s, "_g", g.detach().reshape(-1, d)))
        if not s.training: s.last_gm = (gate, gate)
        return out * (gate / gate.detach())[..., None], s._guard / args.aux, ex

    @torch.no_grad()
    def collect(s, per=32, keep=1024):
        if not hasattr(s, "_g"): return
        H, nd, lab = s._cap; G = s._g
        for leaf in torch.unique(nd).tolist():
            idx = torch.nonzero(nd == leaf)[:, 0]; idx = idx[torch.randperm(len(idx), device=idx.device)[:per]]
            old = s.samples.get(leaf)
            new = (H[idx], G[idx], lab[idx])
            s.samples[leaf] = new if old is None else tuple(torch.cat([o, n])[-keep:] for o, n in zip(old, new))
        del s._g

    @torch.no_grad()
    def gain(s, G, grp):
        tot = (G ** 2).sum().clamp_min(1e-12); n = len(G); mu = G.mean(0)
        coh = sum((grp == k).sum() * G[grp == k].mean(0).pow(2).sum() for k in (0, 1) if (grp == k).sum() > 0)
        return float((coh - n * mu.pow(2).sum()) / tot)

    @torch.no_grad()
    def best_split(s, leaf):
        H, G, lab = s.samples[leaf]
        if len(G) < 256: return None
        G = G / G.norm(dim=1, keepdim=True).clamp_min(1e-12)          # each token's wish counts equally
        Gc = G - G.mean(0)
        v = torch.linalg.svd(Gc, full_matrices=False)[2][0]           # main direction tokens disagree along
        if args.split_mode == "subject":
            subs = torch.unique(lab)
            if len(subs) < 2: return None
            proj = torch.stack([(Gc[lab == u] @ v).mean() for u in subs]); cnt = torch.stack([(lab == u).sum() for u in subs])
            side = proj > torch.median(proj) if (proj > 0).all() or (proj <= 0).all() else proj > 0
            grp = side[torch.searchsorted(subs, lab)].long()
            if grp.min() == grp.max(): return None
            return s.gain(G, grp), grp, {int(u): int(sd) for u, sd in zip(subs.tolist(), side.tolist())}
        grp = (Gc @ v > 0).long()
        for _ in range(10):                                            # 2-means on the per-token gradients
            c = torch.stack([G[grp == k].mean(0) if (grp == k).any() else G.mean(0) for k in (0, 1)])
            grp = ((G[:, None] - c[None]).pow(2).sum(-1)).argmin(1)
        if grp.min() == grp.max(): return None
        return s.gain(G, grp), grp, None

    @torch.no_grad()
    def maybe_split(s, opt):
        E = args.experts
        if int(s.ne_) >= E: return
        cands = [(leaf, s.best_split(leaf)) for leaf in list(s.samples) if int(s.left[leaf]) < 0]
        cands = [(l, r) for l, r in cands if r is not None]
        if not cands: return
        leaf, (g, grp, sides) = max(cands, key=lambda t: t[1][0])
        s.checks = getattr(s, "checks", []) + [round(g, 4)]
        if g < args.split_thresh: return
        L, R, src, dst = int(s.nn_), int(s.nn_) + 1, int(s.lexp[leaf]), int(s.ne_)
        s.left[leaf], s.right[leaf] = L, R; s.lexp[L], s.lexp[R] = src, dst; s.lexp[leaf] = -1
        for W in (s.w1, s.w2):
            W[dst] = W[src] + 0.01 * W[src].std() * torch.randn_like(W[src])
            st = opt.state.get(W, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st: st[key][dst] = st[key][src]
        H = s.samples[leaf][0]
        if sides is not None:
            s.subj_node[leaf] = True
            for u, sd in sides.items(): s.side[leaf, u] = 1.0 if sd else -1.0
        else:                                                          # node starts out separating the two groups
            X = torch.cat([H, torch.ones(len(H), 1, device=H.device)], 1); y = grp.float() * 2 - 1
            w = torch.linalg.solve(X.T @ X + 1.0 * torch.eye(X.shape[1], device=H.device), X.T @ y)
            z = X @ w; sc = 3.0 / z.std().clamp_min(1e-6)
            s.nw[leaf] = w[:-1] * sc; s.nb[leaf] = w[-1] * sc
        s.nn_ += 2; s.ne_ += 1
        s.splits.append(dict(step_frac=round(PROGRESS, 3), leaf=leaf, gain=round(g, 4), share=round(float(grp.float().mean()), 3),
                             subjects=None if sides is None else [[SUBJ[u] if u < len(SUBJ) else u for u, sd in sides.items() if sd],
                                                                   [SUBJ[u] if u < len(SUBJ) else u for u, sd in sides.items() if not sd]]))
        for k in (leaf,): s.samples.pop(k, None)


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(args.d), nn.LayerNorm(args.d)
        s.qkv, s.proj = nn.Linear(args.d, 3 * args.d), nn.Linear(args.d, args.d)
        s.ff = (MoE() if args.ffn == "moe" else Hybrid() if HYB else Slot() if args.ffn == "slot"
                else DeltaMoE() if args.ffn == "delta" else FilmMoE() if args.ffn == "film" else BranchMoE() if args.ffn == "branch" else CloneMoE() if args.ffn == "clone" else AdaptBranch() if args.ffn == "abranch" else FFN())

    def forward(s, h, labels):
        B, Tn, d = h.shape
        q, k, v = s.qkv(s.ln1(h)).view(B, Tn, 3, args.heads, d // args.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, Tn, d)
        h = h + s.proj(a)
        y, aux, idx = s.ff(s.ln2(h), labels)
        return h + y, aux, idx


_CL = {}


def clusters(name):
    if name not in _CL:
        z = np.load(os.path.join(HERE, "clusters", name + ".npz"))
        if "kind" in z and str(z["kind"]) == "minilm":  # clusters of sentence-embedding (MiniLM) vectors of decoded text
            from sentence_transformers import SentenceTransformer
            from tokenizers import Tokenizer
            _CL[name] = {k: torch.from_numpy(z[k]).float().to(dev) for k in ("mu", "centers", "bias")}
            _CL[name]["st"] = SentenceTransformer(str(z["model"]), device=dev)
            _CL[name]["tok"] = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
            _CL[name]["cache"] = {}
        elif "kind" in z and str(z["kind"]) == "hidden":  # clusters of frozen dense-LM embeddings
            from dense_embed import DenseEmbed
            _CL[name] = {k: torch.from_numpy(z[k]).float().to(dev) for k in ("mu", "centers", "bias")}
            _CL[name]["emb"] = DenseEmbed(os.path.join(HERE, "ckpt/dense_s0.pt"), dev, layer=int(z["layer"]))
        else:
            _CL[name] = {k: torch.from_numpy(z[k]).float().to(dev) for k in ("idf", "proj", "centers", "bias")}
    return _CL[name]


def cluster_of(ctx, name=args.cl_file):  # ctx [B, n] token ids -> [B] cluster id (tf-idf, SVD, nearest balanced center)
    CL = clusters(name)
    if "st" in CL:
        rows = ctx.cpu().numpy(); out = []; todo = []
        for r in rows:
            k = r.tobytes()
            if k not in CL["cache"]: todo.append(k)
        if todo:
            texts = CL["tok"].decode_batch([np.frombuffer(k, np.int64).tolist() for k in todo])
            with torch.no_grad():
                Z = CL["st"].encode(texts, batch_size=256, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False).float().to(dev)
            Z = Z - CL["mu"]; Z = Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-9)
            a_ = (Z @ CL["centers"].T - CL["bias"]).argmax(1).tolist()
            if not model.training:  # cache only eval contexts (eval re-runs the same text many times)
                CL["cache"].update(zip(todo, a_))
            else:
                tmp = dict(zip(todo, a_)); return torch.tensor([tmp[r.tobytes()] for r in rows], device=ctx.device)
        return torch.tensor([CL["cache"][r.tobytes()] for r in rows], device=ctx.device)
    if "emb" in CL:
        z = CL["emb"](ctx) - CL["mu"]; z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-9)
        return (z @ CL["centers"].T - CL["bias"]).argmax(1)
    c = torch.zeros(ctx.shape[0], V, device=ctx.device).scatter_add_(1, ctx, torch.ones_like(ctx, dtype=torch.float))
    z = torch.log1p(c) * CL["idf"]; z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-9)
    z = z @ CL["proj"]; z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return (z @ CL["centers"].T - CL["bias"]).argmax(1)


def route_ids(x, labels):
    B, Tn = x.shape; C = args.chunk; nc = Tn // C
    if args.route in ("label", "doc"):
        return labels
    if args.route == "randseq":
        return torch.randint(args.experts, (B, 1), device=x.device).expand(B, Tn)
    if args.route == "randchunk":
        r = torch.randint(args.experts, (B, nc), device=x.device)
    elif args.cl_ctx == "window":
        r = cluster_of(x)[:, None].expand(B, nc)
    else:
        cols = []
        for c in range(nc):
            lo = 0 if args.cl_ctx == "prefix" else max(0, (c - 1) * C)
            cols.append(cluster_of(x[:, lo:max(1, c * C)]))
        r = torch.stack(cols, 1)
    return r[:, :, None].expand(B, nc, C).reshape(B, Tn)


def domain_ids(x, labels):  # training-only domain labels for EDL, constant per chunk
    if args.edl_labels == "subject":
        return labels
    if args.edl_labels.startswith("doc:"):
        return torch.from_numpy(LAST_DOM[:, :x.shape[1]]).to(x.device)
    B, Tn = x.shape; C = args.chunk; nc = Tn // C
    if args.edl_labels.startswith("random"):
        r = torch.randint(int(args.edl_labels[6:]), (B, nc), device=x.device)
    else:
        r = torch.stack([cluster_of(x[:, c * C:(c + 1) * C], args.edl_labels) for c in range(nc)], 1)
    return r[:, :, None].expand(B, nc, C).reshape(B, Tn)


def edl_loss(probs, dom):
    K = int(dom.max()) + 1
    oh = F.one_hot(dom, K).float()
    cnt = oh.sum((0, 1)); P = torch.einsum("btk,bte->ke", oh, probs)[cnt > 0] / cnt[cnt > 0, None]
    P = P.clamp_min(1e-9); M = 0.5 * (P[:, None] + P[None])
    kl = lambda a, m: (a * (a.log() - m.log())).sum(-1)
    jsd = 0.5 * (kl(P[:, None], M) + kl(P[None], M))
    i, j = torch.triu_indices(len(P), len(P), 1, device=P.device)
    return -(jsd[i, j] + 1e-8).log().mean()


class LM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, args.d), nn.Embedding(T, args.d)
        s.blocks = nn.ModuleList(Block() for _ in range(args.layers))
        for l, b in enumerate(s.blocks): b.ff.lid = l  # layer index, read by GLAYERS
        s.lnf = nn.LayerNorm(args.d)
        nn.init.normal_(s.emb.weight, std=0.02); nn.init.normal_(s.pos.weight, std=0.02)
        if args.cl_embed: s.clemb = nn.Embedding(256, args.d); nn.init.zeros_(s.clemb.weight)
        if os.environ.get("OUTBIAS"): s.obias = nn.Parameter(torch.zeros(V))  # OUTBIAS=1: a bias on the output logits (word-frequency shift)
        if args.out_subj:  # subject expert applied after the main model, gated by a router that reads the main model's output
            K, d, hs = args.experts, args.d, args.subj_hid
            s.ow1 = nn.Parameter(torch.randn(K, d, hs) / math.sqrt(d)); s.ow2 = nn.Parameter(torch.zeros(K, hs, d))
            s.ogate = nn.Linear(d + 1, 1); nn.init.zeros_(s.ogate.weight); nn.init.constant_(s.ogate.bias, math.log(9))
            if args.out_subj == "token": s.orouter = nn.Linear(d, K, bias=False)
            if args.prof:
                s.pgate = nn.Sequential(nn.Linear(d + 1 + 16, 64), nn.GELU(), nn.Linear(64, 1))
                s.psubj = nn.Embedding(256, 16); s.register_buffer("pthr", torch.tensor(0.0))
        if HASSUB and args.subj in ("self", "slide"):  # online balanced k-means over own embeddings (saved with the model)
            s.register_buffer("cl_C", F.normalize(torch.randn(args.experts, args.d), dim=-1))
            s.register_buffer("cl_b", torch.zeros(args.experts)); s.register_buffer("cl_mu", torch.zeros(args.d))

    def self_clusters(s, x):  # [B, T] -> cluster id per token (causal). self: constant per chunk, from the PREVIOUS
        C, K = args.chunk, args.experts; B, Tn = x.shape; nc = Tn // C   # chunk; slide: per token, window of last C
        if args.subj == "slide":
            e = s.emb(x).detach(); cs = torch.cumsum(e, 1)
            prev = torch.cat([torch.zeros_like(cs[:, :C]), cs[:, :-C]], 1)       # cumsum up to t-C
            n = torch.clamp(torch.arange(1, Tn + 1, device=x.device), max=C).to(e.dtype)
            f = (cs - prev) / n[None, :, None]                                     # [B, T, d]
        else:
            e = s.emb(x).detach().view(B, nc, C, -1)
            f = torch.cat([e[:, :1, 0], e.mean(2)[:, :-1]], 1)                # [B, nc, d]
        z = F.normalize(f - s.cl_mu, dim=-1)
        a = (z @ s.cl_C.T - s.cl_b).argmax(-1)
        if s.training:
            with torch.no_grad():
                s.cl_mu.mul_(0.99).add_(0.01 * f.reshape(-1, f.shape[-1]).mean(0))
                oh = F.one_hot(a, K).float().reshape(-1, K); zz = z.reshape(-1, z.shape[-1])
                cnt = oh.sum(0); m = (oh.T @ zz) / cnt.clamp_min(1)[:, None]; u = cnt > 0
                s.cl_C[u] = F.normalize(0.99 * s.cl_C[u] + 0.01 * m[u], dim=-1)
                s.cl_b.add_(0.01 * (cnt / cnt.sum() - 1 / K))
        return a if args.subj == "slide" else a.repeat_interleave(C, 1)

    def forward(s, x, labels):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        if args.cl_embed: h = h + s.clemb(labels)
        if args.route in FIXED:
            rid = route_ids(x, labels)
            for b in s.blocks: b.ff.rid = rid
        if args.route == "group":
            for b in s.blocks: b.ff.rid = labels
        if HASSUB and args.subj != "token":
            if args.subj in ("self", "slide"):
                rid = s.self_clusters(x)
            elif args.subj == "randchunk":  # random subject expert per chunk: consistent within a chunk, no meaning
                rid = torch.randint(args.experts, (x.shape[0], x.shape[1] // args.chunk), device=x.device).repeat_interleave(args.chunk, 1)
            else:
                rid = labels if args.subj in ("label", "doc") else route_ids(x, labels)
            s.last_rid = rid
            if FORCE_CRID is not None: rid = torch.full_like(rid, FORCE_CRID)
            for b in s.blocks:
                if HYB: b.ff.subj.rid = rid
                elif args.ffn == "slot": b.ff.rid = rid
                else: b.ff.crid = rid
        if args.edl > 0 and s.training:
            dom = domain_ids(x, labels)
            for b in s.blocks: b.ff.dom = dom
        aux, idxs = 0.0, []
        for b in s.blocks:
            h, a, i = b(h, labels); aux = aux + a; idxs.append(i)
        z = s.lnf(h)
        if not args.out_subj:
            return z @ s.emb.weight.T + (s.obias if hasattr(s, "obias") else 0), aux, idxs
        lg0 = z @ s.emb.weight.T  # main model's prediction
        with torch.no_grad():
            p0 = lg0.float().softmax(-1); ent = -(p0 * (p0 + 1e-9).log()).sum(-1, keepdim=True) / math.log(V)
        if args.prof:  # professor: base writes everything; gate decides where to consult the (gap-trained) professor
            zd = z.detach()
            if args.out_subj == "token":
                pr = s.orouter(zd).softmax(-1); rid = pr.argmax(-1); g = pr.gather(-1, rid[..., None])
                K = args.experts; aux = aux + K * (F.one_hot(rid, K).float().mean((0, 1)) * pr.mean((0, 1))).sum()
            else:
                rid = labels if FORCE_CRID is None else torch.full_like(labels, FORCE_CRID); g = 1.0
            s.last_rid = rid
            corr = (dispatch(zd, rid, s.ow1, s.ow2, args.experts) * g) @ s.emb.weight.T.detach()
            gl = s.pgate(torch.cat([zd, ent.to(zd.dtype), s.psubj(labels)], -1))[..., 0]
            if s.training:
                ce0 = F.cross_entropy(lg0.detach().transpose(1, 2), s.tgt, reduction="none")
                ce1 = F.cross_entropy((lg0.detach() + corr).transpose(1, 2), s.tgt, reduction="none")
                ben = (ce0 - ce1).detach()                                   # how much the professor helped here
                y = ((ben > torch.quantile(ben.float(), 1 - args.budget)) & (ben > 0)).float()
                gate_loss = F.binary_cross_entropy_with_logits(gl, y)
                if PROGRESS < args.lam_warm: pl = ce1.mean()                 # professor first learns everywhere
                else:                                                        # then focuses where it is consulted
                    m = (gl.detach() > s.pthr).float(); pl = (m * ce1).sum() / m.sum().clamp_min(1) + 0.1 * ce1.mean()
                with torch.no_grad(): s.pthr.mul_(0.99).add_(0.01 * torch.quantile(gl.detach().float(), 1 - args.budget))
                aux = aux + (pl + gate_loss) / args.aux
                return lg0, aux, idxs
            s.last_gl = gl
            op = (gl > s.pthr).to(z.dtype) if PROF_MODE == "gate" else torch.full_like(gl, float(PROF_MODE == "on"))
            s.last_lam = op
            return lg0 + op[..., None] * corr, aux, idxs
        if args.out_boost:  # gap filling: subject expert sees the base's state, base never sees the subject expert
            zd = z.detach()
            if args.out_subj == "token":
                pr = s.orouter(zd).softmax(-1); rid = pr.argmax(-1); g = pr.gather(-1, rid[..., None])
                K = args.experts; aux = aux + K * (F.one_hot(rid, K).float().mean((0, 1)) * pr.mean((0, 1))).sum()
            else:
                rid = labels if FORCE_CRID is None else torch.full_like(labels, FORCE_CRID); g = 1.0
                if args.out_subj == "single": rid = torch.zeros_like(labels)   # one follow-up module for every token
            corr = (dispatch(zd, rid, s.ow1, s.ow2, args.experts) * g) @ s.emb.weight.T.detach()
            s.last_lam = torch.ones_like(lg0[..., 0])
            if s.training:  # base: ordinary loss; subject bank: loss of (fixed base prediction + correction) on the true token
                aux = aux + F.cross_entropy((lg0.detach() + corr).reshape(-1, V), s.tgt.reshape(-1)) / args.aux
                return lg0, aux, idxs
            return lg0 + args.ag_w * corr, aux, idxs
        lam = torch.sigmoid(s.ogate(torch.cat([z.detach(), ent.to(z.dtype)], -1)))
        if s.training:
            t = min(1.0, max(0.0, (PROGRESS - args.lam_warm) / 0.1))  # 0 = forced on (experts learn), 1 = learned gate
            if t > 0: aux = aux + t * (args.gate_cost / args.aux) * lam.mean()
            lam = (1 - t) + t * lam
        if args.out_subj == "token":
            pr = s.orouter(z).softmax(-1); rid = pr.argmax(-1); g = pr.gather(-1, rid[..., None])
            K = args.experts; aux = aux + K * (F.one_hot(rid, K).float().mean((0, 1)) * pr.mean((0, 1))).sum()
        else:
            rid = labels if FORCE_CRID is None else torch.full_like(labels, FORCE_CRID); g = 1.0
        s.last_rid = rid
        o = dispatch(z, rid, s.ow1, s.ow2, args.experts) * g
        if not s.training: s.last_lam = lam[..., 0]
        return (z + lam * o) @ s.emb.weight.T, aux, idxs


model = LM().to(dev)
moes = [b.ff.subj if HYB else b.ff for b in model.blocks if isinstance(b.ff, (MoE, Hybrid, BranchMoE, AdaptBranch, CloneMoE))]  # analysed bank
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
warm = 200
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, t / args.steps)))))
rng = np.random.default_rng(args.seed)
t0 = time.time(); log = []
_OLD = {}  # FREEZE_OLD: values to restore after every step (everything except the new experts' rows and the new label's embedding)
if args.init:
    _sd = torch.load(args.init, map_location=dev); _cur = model.state_dict(); _grown = 0
    if os.environ.get("UPCYCLE"):  # dense checkpoint -> per-token MoE: each block's feed-forward layer copied into all --experts experts; router starts fresh
        for k_ in [k for k in list(_sd) if k.endswith(".ff.l1.weight")]:
            p_ = k_[:-len("l1.weight")]; E_ = args.experts
            _sd[p_ + "w1"] = _sd.pop(p_ + "l1.weight").t().unsqueeze(0).repeat(E_, 1, 1); _sd[p_ + "b1"] = _sd.pop(p_ + "l1.bias").unsqueeze(0).repeat(E_, 1)
            _sd[p_ + "w2"] = _sd.pop(p_ + "l2.weight").t().unsqueeze(0).repeat(E_, 1, 1); _sd[p_ + "b2"] = _sd.pop(p_ + "l2.bias").unsqueeze(0).repeat(E_, 1)
    for k_ in [k for k in list(_sd) if k.endswith(".ff.cr.weight") and k in _cur and _sd[k].shape[0] < _cur[k].shape[0]]:  # GCSR grown by new modules: null choice stays last, new rows start at zero
        _o, _t = _sd[k_], torch.zeros_like(_cur[k_]); _t[:_o.shape[0] - 1] = _o[:-1]; _t[-1] = _o[-1]; _sd[k_] = _t
    for k_ in list(_sd):  # GROW: checkpoint has fewer experts -> copy them into the first rows, new experts keep their fresh init
        if k_ in _cur and _sd[k_].shape != _cur[k_].shape and _sd[k_].shape[1:] == _cur[k_].shape[1:] and _sd[k_].shape[0] < _cur[k_].shape[0]:
            _n = _sd[k_].shape[0]; _t = _cur[k_].clone(); _t[:_n] = _sd[k_]; _sd[k_] = _t; _grown = _n
    print("init:", model.load_state_dict(_sd, strict=False), "grown from", _grown)
    if os.environ.get("FREEZE_OLD"):
        assert _grown, "FREEZE_OLD needs a grown checkpoint"
        for n_, p_ in model.named_parameters():
            if n_.endswith(("ff.w1", "ff.w2", "ff.router.weight")): _OLD[n_] = (p_, slice(0, _grown), p_.data[:_grown].clone())
            elif n_ == "clemb.weight": _OLD[n_] = (p_, slice(0, S - 1), p_.data[:S - 1].clone())
            else: p_.requires_grad = False
        print("FREEZE_OLD: training only rows >=", _grown, "of", [k for k in _OLD], flush=True)
_ROWS = []  # GCSR_TRAIN: (parameter, rows to restore, saved values), restored after every step
_gt = os.environ.get("GCSR_TRAIN")  # new: only the last module (+ its router row); edit:c: only module c, routing frozen; emb: neither. All three also train the new subject's label row.
if _gt:
    for n_, p_ in model.named_parameters(): p_.requires_grad = False
    def _only(p_, r_):
        p_.requires_grad = True; m_ = torch.ones(p_.shape[0], dtype=torch.bool, device=p_.device); m_[r_] = False; _ROWS.append((p_, m_, p_.data[m_].clone()))
    _only(model.clemb.weight, int(np.load(os.path.join(HERE, "clusters", f"{args.cl_embed}_{SUBJ[-1]}_train_tok.npy"), mmap_mode="r")[0]))  # the new subject's label row
    for m_ in moes:
        if _gt == "new": _only(m_.sA, m_.gK - 1); _only(m_.sB, m_.gK - 1); _only(m_.cr.weight, m_.gK - 1)
        elif _gt.startswith("edit:"): _only(m_.sA, int(_gt[5:])); _only(m_.sB, int(_gt[5:]))
    print("GCSR_TRAIN", _gt, "trainable rows in", len(_ROWS), "tensors", flush=True)
if args.freeze_base:
    for n_, p_ in model.named_parameters(): p_.requires_grad = n_.startswith(("ow1", "ow2", "orouter"))
# TRAINONLY=<preset>: train only these parameters, everything else stays at its loaded value.
# FFSLICE=k: in each dense feed-forward layer train only the last k hidden units (input row, bias, output column).
_PRESET = {"obias": r"^obias$", "bitfit": r"\.bias$|\.ln\d|^lnf", "attn": r"\.qkv\.|\.proj\.", "ffn": r"\.ff\.", "emb": r"^emb\.", "none": r"^$",
           "trunk": r"^(?!.*\.ff\.)"}  # trunk = everything outside the feed-forward experts (word table, positions, attention, norms, label table)
_TO = os.environ.get("TRAINONLY", ""); _FS = int(os.environ.get("FFSLICE", "0")); _MASK = []; ntrain = nparam
if _TO or _FS:
    import re
    _rx = re.compile(_PRESET[_TO or "none"]); ntrain = 0
    for n_, p_ in model.named_parameters():
        if _FS and n_.endswith(("ff.l1.weight", "ff.l1.bias", "ff.l2.weight")):
            m_ = torch.zeros_like(p_, dtype=torch.bool)
            if n_.endswith("ff.l2.weight"): m_[:, -_FS:] = True
            else: m_[-_FS:] = True
            _MASK.append((p_, m_, p_.data.clone())); ntrain += int(m_.sum())
        else:
            p_.requires_grad = bool(_rx.search(n_)); ntrain += p_.numel() * p_.requires_grad
    print("TRAINONLY", _TO, "FFSLICE", _FS, "trainable", ntrain, "of", nparam, flush=True)
if args.load:
    model.load_state_dict(torch.load(args.load, map_location=dev)); args.steps = 0
# SHELFMIX=1: train on the prediction the model will be used with, (1 - w) x model + w x its subject's shelf (shelf.py; exact-match
# count tables over the subject's training text). w is one number per bucket (match length, how often the context was seen), set from
# the batch by an EM step and smoothed. Shelf counts leave out SHELFR tokens either side of the training window, so the shelf looks
# to the model as it does on unseen text. The saved checkpoint is an ordinary model; evaluation below is of the model alone.
_SHELF = os.environ.get("SHELFMIX", "") and args.steps > 0; _SHELFR = int(os.environ.get("SHELFR", "2048")); GATE = None
if _SHELF:
    import shelf as _shelf
    assert not _CONF and os.environ.get("DATADIR", "data") == "data" and args.train_subj < 0 and ALLOWED is None
    SHELVES = _shelf.build(TRAIN, SUBJ, os.path.join(HERE, "shelf")); GATE = torch.full((_shelf.NB,), 0.3, device=dev); _shelf_ms = 0.0
    print("SHELFMIX on, R =", _SHELFR, flush=True)
for step in range(args.steps):
    PROGRESS = step / max(1, args.steps)
    if args.ffn == "clone" and PROGRESS >= args.clone_at and not bool(model.blocks[0].ff.cloned):
        for b in model.blocks: b.ff.clone(opt)
    if args.ffn == "branch":
        need = sum(PROGRESS >= float(f) for f in args.branch_at.split(","))
        for b in model.blocks:
            while int(b.ff.depth) < need: b.ff.split(opt)
    xb, yb = batch(args.bs, rng)
    if _SHELF:
        _t1 = time.time(); _bk, _ps = _shelf.feats(xb, yb, LAST_POS, SHELVES, TRAIN, _SHELFR); _shelf_ms += 1000 * (time.time() - _t1)
    if DOC_ROUTED: yb = LAST_DOM  # routing labels = document clusters
    xb, yb = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
    if args.out_boost or args.prof: model.tgt = xb[:, 1:]
    logits, aux, _ = model(xb[:, :-1], yb[:, :-1])
    if _SHELF:
        bk_ = torch.from_numpy(_bk).to(dev); sp_ = torch.from_numpy(_ps).float().to(dev)
        pm_ = (-F.cross_entropy(logits.transpose(1, 2), xb[:, 1:], reduction="none")).exp()
        w_ = torch.where(bk_ >= 0, GATE[bk_.clamp_min(0)], torch.zeros_like(sp_)); mix_ = (1 - w_) * pm_ + w_ * sp_
        loss = -torch.log(mix_ + 1e-30).mean()
        with torch.no_grad():
            rs_ = (w_ * sp_ / (mix_ + 1e-30)).reshape(-1); ix_ = bk_.clamp_min(0).reshape(-1); in_ = (bk_ >= 0).float().reshape(-1)
            num_ = torch.zeros_like(GATE).index_add_(0, ix_, rs_ * in_); den_ = torch.zeros_like(GATE).index_add_(0, ix_, in_)
            GATE = torch.where(den_ > 0, (0.98 * GATE + 0.02 * num_ / den_.clamp_min(1)).clamp(0.01, 0.95), GATE)   # share of each bucket the shelf accounts for
    else:
        loss = F.cross_entropy(logits.reshape(-1, V), xb[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True); (loss + args.aux * aux).backward()
    if args.ffn == "abranch":
        lo, hi = (float(v) for v in args.split_window.split(","))
        for b in model.blocks:
            b.ff.collect()
            if lo <= PROGRESS <= hi and step % args.split_every == 0: b.ff.maybe_split(opt)
    for p_, m_, v_ in _MASK: p_.grad.mul_(m_)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    for p_, sl_, v_ in _OLD.values(): p_.data[sl_] = v_
    for p_, m_, v_ in _ROWS: p_.data[m_] = v_
    for p_, m_, v_ in _MASK: p_.data.copy_(torch.where(m_, p_.data, v_))
    if step % 500 == 0 or step == args.steps - 1:
        log.append((step, round(loss.item(), 4), round(time.time() - t0, 1)))
        print("step", step, "loss", round(loss.item(), 4), "t", round(time.time() - t0, 1), *((" shelf weights", [round(float(GATE[b_]), 2) for b_ in (1, 2, 4, 5, 7, 8)]) if _SHELF else ()), flush=True)
train_secs = time.time() - t0
if args.prof and not args.load:  # calibrate the consult threshold on training batches: exactly --budget of tokens
    model.eval(); gls = []
    with torch.no_grad():
        for _ in range(8):
            xb, yb = batch(args.bs, rng)
            if DOC_ROUTED: yb = LAST_DOM
            xb, yb = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
            model(xb[:, :-1], yb[:, :-1]); gls.append(model.last_gl.float().ravel())
    model.pthr.fill_(torch.quantile(torch.cat(gls), 1 - args.budget)); model.train()
if args.save and not args.load:
    torch.save(model.state_dict(), args.save)

# ---------------- evaluation ----------------
model.eval()
erng = np.random.default_rng(777)


def windows(s, n):  # n non-overlapping windows from subject s val stream
    st = VAL[s]; step = (len(st) - T - 1) // n
    return np.stack([st[i * step:i * step + T + 1] for i in range(n)])


NAT = [torch.from_numpy(windows(s, args.eval_seqs)).to(dev) for s in range(S)]
SPX, SPY = spliced(S * args.eval_seqs, erng, VAL); SPD = spliced.d
SPX, SPY = torch.from_numpy(SPX).to(dev), torch.from_numpy(SPY).to(dev)
SPYr = torch.from_numpy(SPD).to(dev) if DOC_ROUTED else SPY  # labels the model routes by


@torch.no_grad()
def run(x, y, force=None, ban=None):
    """returns per-token loss [N,T] and list of per-layer expert ids. force/ban: per-layer lists"""
    for l, m in enumerate(moes):
        m.ban = None if ban is None else ban[l]
    losses, routes = [], [[] for _ in moes]
    eb = int(os.environ.get("EVAL_BS", "32"))  # EVAL_BS=n: sequences per eval chunk (same losses; smaller = less memory under forced routing)
    for i in range(0, x.shape[0], eb):
        xb, yb = x[i:i + eb], y[i:i + eb]
        for l, m in enumerate(moes):
            m.force = None if force is None else torch.full_like(yb[:, :-1], force[l])
        lg, _, idxs = model(xb[:, :-1], yb[:, :-1])
        losses.append(F.cross_entropy(lg.transpose(1, 2), xb[:, 1:], reduction="none"))
        for l, ix in enumerate(idxs):
            if ix is not None: routes[l].append(ix)
    for m in moes: m.force = m.ban = None
    return torch.cat(losses).cpu().numpy(), [torch.cat(r).cpu().numpy() for r in routes if r]


@torch.no_grad()
def run_gm(x, y, ban=None):
    """per-token loss [N,T], per-layer expert ids, gate and gate margin [L,N,T]"""
    for l, m in enumerate(moes): m.ban = None if ban is None else ban[l]
    Ls, R, G, M = [], [], [], []
    for i in range(0, x.shape[0], 32):
        xb, yb = x[i:i + 32], y[i:i + 32]
        lg, _, idxs = model(xb[:, :-1], yb[:, :-1])
        Ls.append(F.cross_entropy(lg.transpose(1, 2), xb[:, 1:], reduction="none"))
        R.append(torch.stack(idxs)); G.append(torch.stack([m.last_gm[0] for m in moes])); M.append(torch.stack([m.last_gm[1] for m in moes]))
    for m in moes: m.ban = None
    c = lambda z, d: torch.cat(z, d).float().cpu().numpy()
    return c(Ls, 0), torch.cat(R, 1).cpu().numpy(), c(G, 1), c(M, 1)


def exposure_matched(x, y, lab):
    L0, R0, G0, M0 = run_gm(x, y)
    if FIXED_ROUTE: G0 = np.ones_like(G0); M0 = np.ones_like(M0)  # fixed routes: gate is always 1
    pos = np.broadcast_to(np.arange(T), L0.shape)
    q = lambda v, k: np.searchsorted(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]), v, side="right")
    cells = []
    for l in range(len(moes)):
        for e in range(args.experts):
            rt = R0[l] == e
            if rt.sum() < 200: continue
            s = np.bincount(lab[rt], minlength=S).argmax()
            Lb, _, _, _ = run_gm(x, y, ban=[[e] if k == l else None for k in range(len(moes))])
            d = Lb - L0; own = lab == s
            ordinary = d[own].mean() - d[~own].mean()
            dr, ownr = d[rt], own[rt]
            if ownr.sum() < 20 or (~ownr).sum() < 20: continue
            routed = dr[ownr].mean() - dr[~ownr].mean()
            b = (((q(G0[l][rt], 3) * 3 + q(M0[l][rt], 3)) * 4 + q(L0[rt], 4)) * 4 + pos[rt] * 4 // T)
            diffs, w = [], []
            for k in np.unique(b[ownr]):
                o, c = ownr & (b == k), ~ownr & (b == k)
                if o.sum() >= 3 and c.sum() >= 3: diffs.append(dr[o].mean() - dr[c].mean()); w.append(o.sum())
            if not w: continue
            cells.append(dict(layer=l, expert=e, subject=SUBJ[s], share=float(ownr.mean()), n=int(rt.sum()),
                              ordinary=float(ordinary), routed=float(routed), matched=float(np.average(diffs, weights=w)),
                              coverage=float(sum(w) / ownr.sum())))
    out = dict(cells=cells)
    for k in ("ordinary", "routed", "matched"):
        v = np.array([c[k] for c in cells])
        out[k] = float(v.mean()); out[k + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v))); out[k + "_pos"] = float((v > 0).mean())
    out["share"] = float(np.mean([c["share"] for c in cells])); out["coverage"] = float(np.mean([c["coverage"] for c in cells]))
    return out


def nmi(a, b, na, nb):
    j = np.zeros((na, nb)); np.add.at(j, (a, b), 1); j /= j.sum()
    pa, pb = j.sum(1), j.sum(0); nz = j > 0
    mi = (j[nz] * np.log(j[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(); hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / max(1e-9, math.sqrt(ha * hb)))


res = dict(vars(args)); res.update(params=nparam, train_secs=round(train_secs, 1), log=log)
res.update(trainable=int(ntrain), env={k_: os.environ[k_] for k_ in ("TRAINONLY", "FFSLICE", "OUTBIAS", "SPECSEL", "CONFLICT", "DATADIR", "SHELFMIX", "SHELFR", "REPLAY", "SHEXP", "TOPK", "BUCKET", "GCSR", "GCSR_K", "GCSR_NEW", "GCSR_TRAIN", "GCSR_NOPRIOR") if os.environ.get(k_)})
if _SHELF: res.update(shelf_gate=[round(float(GATE[b_]), 4) for b_ in (1, 2, 4, 5, 7, 8)], shelf_ms_per_step=round(_shelf_ms / max(1, args.steps), 2))
if args.ffn == "abranch":
    res["split_checks"] = [getattr(b.ff, "checks", []) for b in model.blocks]
    res["splits"] = [b.ff.splits for b in model.blocks]; res["n_experts"] = [int(b.ff.ne_) for b in model.blocks]
    print("SPLITS", json.dumps(res["splits"]), flush=True)
labels_nat = np.concatenate([np.full((args.eval_seqs, T), s) for s in range(S)])
nat_x = torch.cat(NAT); nat_y = torch.from_numpy(np.concatenate([np.full((args.eval_seqs, T + 1), s) for s in range(S)])).to(dev)
if DOC_ROUTED:  # route by document cluster; subject metrics still use the true subject
    def _wd(s, n):
        st = DOCV[s]; step = (len(VAL[s]) - T - 1) // n
        return np.stack([st[i * step:i * step + T + 1] for i in range(n)])
    nat_yr = torch.from_numpy(np.concatenate([_wd(s, args.eval_seqs) for s in range(S)])).to(dev)
else:
    nat_yr = nat_y
# EVALX=file.npz (x [N, T+1], subj [N]): score these windows instead of the usual ones (for example whole validation documents cut into
# consecutive chunks, mk_docs.py); with --tokloss_out the losses on them are saved.
if os.environ.get("EVALX"):
    _z = np.load(os.environ["EVALX"]); nat_x = torch.from_numpy(_z["x"].astype(np.int64)).to(dev)
    labels_nat = np.repeat(_z["subj"][:, None], T, 1); nat_y = torch.from_numpy(np.repeat(_z["subj"][:, None], T + 1, 1).astype(np.int64)).to(dev)
    nat_yr = nat_y; assert nat_x.shape[1] == T + 1, nat_x.shape
# EVALLAB=file.npy: at evaluation feed these labels [N, T+1] to the model instead of the true ones (for example a subject guessed
# causally from the text so far), to score a label-fed model when nobody tells it the subject.
if os.environ.get("EVALLAB"):
    nat_yr = torch.from_numpy(np.load(os.environ["EVALLAB"]).astype(np.int64)).to(dev); assert nat_yr.shape == nat_x.shape, (nat_yr.shape, nat_x.shape)
    print("EVALLAB", os.environ["EVALLAB"], "agrees with the true label on", round(float((nat_yr == nat_y).float().mean()), 4), flush=True)
L_nat, R_nat = run(nat_x, nat_yr)
if args.ffn == "clone" and args.clone_mode != "learned":  # swap test: right subject copy vs every wrong one
    sw = []
    for k in range(1, args.clone_n):
        SUB_SHIFT = k; sw.append(float(run(nat_x, nat_yr)[0].mean()))
    SUB_SHIFT = 0; res["clone_swap"] = dict(correct=round(float(L_nat.mean()), 4), wrong_mean=round(float(np.mean(sw)), 4), wrong_min=round(float(np.min(sw)), 4))
    print("CLONESWAP", res["clone_swap"], flush=True)
if args.prof:
    res["prof_modes"] = {}
    for _m in ("off", "on", "gate"):
        PROF_MODE = _m; res["prof_modes"][_m] = round(float(run(nat_x, nat_yr)[0].mean()), 4)
    PROF_MODE = "gate"; print("PROF", res["prof_modes"], flush=True)
if args.out_boost:
    _w = args.ag_w; res["ag_scan"] = {}
    for w in (0.0, 0.5, 1.0, 1.25, 1.5, 2.0):
        args.ag_w = w; res["ag_scan"][str(w)] = round(float(run(nat_x, nat_yr)[0].mean()), 4)
    args.ag_w = _w; print("AG", res["ag_scan"], flush=True)
if args.tokloss_out:
    _pk = int(os.environ.get("PRUNE", "0"))  # PRUNE=k: score a per-subject pruned model: each subject keeps its k most-used experts per layer (counted on 256 of its training windows), the rest are banned
    if _pk:
        _rng, _keep = np.random.default_rng(4321), []
        for s_ in range(S):
            st = TRAIN[s_]; o = _rng.integers(0, len(st) - T - 1, 256)
            xt = torch.from_numpy(np.stack([st[i:i + T + 1] for i in o])).to(dev)
            _, rt = run(xt, torch.full_like(xt, s_))
            kp = [np.argsort(-np.bincount(r.ravel(), minlength=args.experts))[:_pk].tolist() for r in rt]; _keep.append(kp)
            rows = np.flatnonzero(labels_nat[:, 0] == s_); ri = torch.as_tensor(rows, device=dev)
            L_nat[rows] = run(nat_x[ri], nat_yr[ri], ban=[[e for e in range(args.experts) if e not in k] for k in kp])[0]
        print("PRUNE", _pk, "kept per subject and layer:", _keep, flush=True)
    if os.environ.get("ROUTES_OUT"):  # ROUTES_OUT=file.npz: also save each token's expert per layer [L, N, T] on the same windows
        np.savez_compressed(os.environ["ROUTES_OUT"], nat=np.stack(run(nat_x, nat_yr)[1]))
    pos = []
    for s_ in ([] if os.environ.get("EVALX") else range(S)):
        st = VAL[s_]; step = (len(st) - T - 1) // args.eval_seqs
        e = np.flatnonzero(st == meta["eos"]); a = np.arange(len(st))
        last = np.r_[-1, e][np.searchsorted(e, a, side="left")]  # last EOS strictly before a
        since = a - last - 1  # tokens of the same document before a
        pos.append(np.stack([since[i * step + 1:i * step + T + 1] for i in range(args.eval_seqs)]))
    np.savez_compressed(args.tokloss_out, loss=L_nat, x=nat_x.cpu().numpy(), subj=labels_nat, dpos=np.concatenate(pos) if pos else np.zeros(0))
    print("saved", args.tokloss_out)
    _dk = os.environ.get("DROP")  # DROP=k: remove one subject at a time (ban its k most-used experts per layer), score every subject.
    # DROP=wall: ban the removed subject's private group (GSHARE walls). DROP=gcsr: GCSR_DROP the subject's deviation. Writes DROP_OUT (json).
    if _dk:
        _rng = np.random.default_rng(4321); out_ = {"base": [float(L_nat[labels_nat[:, 0] == q].mean()) for q in range(S)], "drop": []}
        for s_ in range(S):
            if _dk == "gcsr":
                os.environ["GCSR_DROP"] = str(s_); Ld = run(nat_x, nat_yr)[0]; del os.environ["GCSR_DROP"]
            else:
                if _dk == "wall":
                    sh_ = int(os.environ.get("GSHARE", "0")); gs_ = (args.experts - sh_) // NCL; bl = list(range(sh_ + s_ * gs_, sh_ + (s_ + 1) * gs_))
                    bans = [bl for _ in moes]
                else:
                    st = TRAIN[s_]; o = _rng.integers(0, len(st) - T - 1, 256)
                    xt = torch.from_numpy(np.stack([st[i:i + T + 1] for i in o])).to(dev)
                    _, rt = run(xt, torch.full_like(xt, s_))
                    bans = [np.argsort(-np.bincount(r.ravel(), minlength=args.experts))[:int(_dk)].tolist() for r in rt]
                Ld = run(nat_x, nat_yr, ban=bans)[0]
            out_["drop"].append([float(Ld[labels_nat[:, 0] == q].mean()) for q in range(S)])
            print("DROP", _dk, SUBJ[s_], " ".join(f"{v - b_:+.3f}" for v, b_ in zip(out_["drop"][-1], out_["base"])), flush=True)
        json.dump(out_, open(os.environ["DROP_OUT"], "w")); print("saved", os.environ["DROP_OUT"])
    raise SystemExit
if args.swap_out:  # cluster-swap test: correct cluster vs adjustment off vs each wrong cluster
    def _pass():
        torch.manual_seed(0); Ls, Rs = [], []
        with torch.no_grad():
            for i in range(0, nat_x.shape[0], 32):
                xb, yb = nat_x[i:i + 32], nat_yr[i:i + 32]
                lg, _, _ = model(xb[:, :-1], yb[:, :-1])
                Ls.append(F.cross_entropy(lg.transpose(1, 2), xb[:, 1:], reduction="none")); Rs.append(model.last_rid)
        return torch.cat(Ls).cpu().numpy(), torch.cat(Rs).cpu().numpy()
    K = NCL
    L_true, R_true = _pass()
    ADJ_OFF = True; L_off, _ = _pass(); ADJ_OFF = False
    L_force = []
    for j in range(K):
        FORCE_CRID = j; L_force.append(_pass()[0])
    FORCE_CRID = None
    M = np.array([[float((L_force[j] - L_true)[R_true == k].mean()) for j in range(K)] for k in range(K)])  # [true k, forced j]
    off_k = np.array([float((L_off - L_true)[R_true == k].mean()) for k in range(K)])
    wrong_k = np.array([np.mean([M[k, j] for j in range(K) if j != k]) for k in range(K)])
    sub = labels_nat
    sw = dict(tag=args.tag, loss_true=float(L_true.mean()), loss_off=float(L_off.mean()),
              off_damage=float((L_off - L_true).mean()), wrong_damage=float(np.mean(wrong_k)),
              wrong_minus_off=float(np.mean(wrong_k - off_k)), wrong_gt_off_frac=float(np.mean(wrong_k > off_k)),
              off_by_subject=dict(zip(SUBJ, [round(float((L_off - L_true)[sub == t].mean()), 4) for t in range(S)])),
              cluster_subject_nmi=nmi(R_true.ravel(), sub.ravel(), K, S),
              cluster_share=np.bincount(R_true.ravel(), minlength=K).round().tolist(), swap_matrix=M.round(4).tolist(),
              off_by_cluster=off_k.round(4).tolist(), wrong_by_cluster=wrong_k.round(4).tolist())
    with open(os.path.join(HERE, args.swap_out), "a") as f: f.write(json.dumps(sw) + "\n")
    print("SWAP", json.dumps({k: v for k, v in sw.items() if not isinstance(v, (list, dict))}), flush=True)
    raise SystemExit
if HYB or args.ffn == "slot" or args.out_subj:  # lambda (slot: fraction of tokens that picked the subject expert)
    with torch.no_grad():
        lams = []
        for i in range(0, nat_x.shape[0], 32):
            model(nat_x[i:i + 32, :-1], nat_yr[i:i + 32, :-1]); lams.append(model.last_lam[None] if args.out_subj else torch.stack([b.ff.last_lam for b in model.blocks]))
    lam = torch.cat(lams, 1).float().cpu().numpy()  # [layers, N, T], at the input token
    res["lam_mean"] = lam.mean((1, 2)).round(3).tolist()
    res["lam_by_subject"] = dict(zip(SUBJ, [round(float(lam.mean(0)[labels_nat[:, 0] == s].mean()), 3) for s in range(S)]))
    from tokenizers import Tokenizer
    _tk = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
    tk, lm = nat_x[:, :-1].cpu().numpy().ravel(), lam.mean(0).ravel()
    cnt = np.bincount(tk, minlength=V); avg = np.bincount(tk, weights=lm, minlength=V) / np.maximum(cnt, 1)
    ok = np.flatnonzero(cnt >= 20); ok = ok[np.argsort(avg[ok])]
    res["lam_low"] = [[_tk.decode([int(i)]), round(float(avg[i]), 3)] for i in ok[:25]]
    res["lam_high"] = [[_tk.decode([int(i)]), round(float(avg[i]), 3)] for i in ok[::-1][:25]]
base_subj = np.array([L_nat[labels_nat[:, 0] == s].mean() for s in range(S)])
res["loss_nat"] = float(L_nat.mean()); res["loss_by_subject"] = dict(zip(SUBJ, map(float, base_subj.round(4))))
L_sp, R_sp = run(SPX, SPYr)
ysp = SPY[:, :-1].cpu().numpy()
since = np.zeros_like(ysp)
for t in range(1, T):
    since[:, t] = np.where(ysp[:, t] == ysp[:, t - 1], since[:, t - 1] + 1, 0)
since[:, 0] = 999
res["loss_spliced"] = float(L_sp.mean())
res["loss_sp_near"] = float(L_sp[since < 16].mean()); res["loss_sp_far"] = float(L_sp[since >= 64].mean())

match = []  # per layer: subject -> expert it is mostly routed to
if moes:
    for l, (rn, rs) in enumerate(zip(R_nat, R_sp)):
        conf = np.zeros((args.experts, S)); np.add.at(conf, (rn.ravel(), labels_nat.ravel()), 1)
        r_, c_ = linear_sum_assignment(-conf) if args.experts >= S else ([], [])
        res[f"L{l}_nmi"] = nmi(rn.ravel(), labels_nat.ravel(), args.experts, S)
        res[f"L{l}_nmi_spliced"] = nmi(rs.ravel(), ysp.ravel(), args.experts, S)
        res[f"L{l}_matched_acc"] = float(conf[r_, c_].sum() / conf.sum()) if len(r_) else None
        res[f"L{l}_purity"] = float(conf.max(1).sum() / conf.sum())          # each expert -> its main subject
        res[f"L{l}_concentration"] = float((conf.max(0) / conf.sum(0)).mean())  # share of a subject in its top expert
        res[f"L{l}_util"] = (conf.sum(1) / conf.sum()).round(3).tolist()
        res[f"L{l}_conf"] = conf.astype(int).tolist()
        match.append(conf.argmax(0))  # subject s -> expert most of its tokens go to
        # routing switch rate within natural text, and lag after a subject switch in spliced text
        res[f"L{l}_switch_rate"] = float((rn[:, 1:] != rn[:, :-1]).mean())
    if args.xm_out:
        xm = exposure_matched(nat_x, nat_yr, labels_nat)
        with open(os.path.join(HERE, args.xm_out), "a") as f:
            f.write(json.dumps(dict(tag=args.tag, loss_nat=res["loss_nat"], L3_nmi=res.get("L3_nmi"), **xm)) + "\n")
        print("XM", args.tag, json.dumps({k: v for k, v in xm.items() if not isinstance(v, list)}), flush=True)
        if args.load: raise SystemExit
    # removal: ban subject s's matched expert in every layer; delta loss on every subject
    rem = np.zeros((S, S))
    for s in range(S):
        Ls, _ = run(nat_x, nat_yr, ban=[[int(m[s])] for m in match])
        rem[s] = [Ls[labels_nat[:, 0] == t].mean() - base_subj[t] for t in range(S)]
    res["removal"] = rem.round(4).tolist()
    diag = np.diag(rem); off = (rem.sum(1) - diag) / (S - 1)
    res["removal_own"] = float(diag.mean()); res["removal_other"] = float(off.mean())
    res["removal_specificity"] = float(np.mean(diag / np.maximum(off, 1e-3)))
    # swap: subject t's text forced through subject s's matched experts in every layer
    swap = np.zeros((S, S))
    for t in range(S):
        xt, yt = NAT[t], nat_yr[labels_nat[:, 0] == t]
        for s in range(S):
            Ls, _ = run(xt, yt, force=[int(m[s]) for m in match])
            swap[t, s] = Ls.mean()
    res["swap"] = swap.round(4).tolist()
    sd = np.diag(swap); so = (swap.sum(1) - sd) / (S - 1)
    res["swap_own_minus_base"] = float((sd - base_subj).mean()); res["swap_other_minus_own"] = float((so - sd).mean())
    if args.routes:
        np.savez_compressed(args.routes, nat=np.stack(R_nat), sp=np.stack(R_sp), ysp=ysp)

os.makedirs(os.path.dirname(os.path.join(HERE, args.out)), exist_ok=True)
with open(os.path.join(HERE, args.out), "a") as f:
    f.write(json.dumps(res) + "\n")
keys = ["loss_nat", "loss_spliced", "loss_sp_near", "loss_sp_far", "L1_nmi", "L3_nmi", "L3_matched_acc",
        "removal_own", "removal_other", "removal_specificity", "swap_other_minus_own", "train_secs"]
print("RESULT", args.tag, json.dumps({k: (round(res[k], 4) if isinstance(res.get(k), float) else res.get(k)) for k in keys}))
