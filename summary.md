# Subject experts vs per-token MoE: what we did and what we found

Written 2026-11-25, headline updated 2026-12-05. Covers work from 2026-11-07 onward.

## The question

Can a Mixture-of-Experts language model whose experts are *subject experts* (chosen per chunk, per document or per subject) beat an ordinary MoE that picks an expert for every token? "Beat" means lower validation loss in a fair test: same parameters, same training steps, same compute per token, same information.

**Theory:** `theory.md` (12-02) has the formal results and fitted models behind these findings, with predictions registered for the queued runs; `subj/theory_fit.py` recomputes every number.

**Plan:** `plan.md` (12-07) is the staged plan to 12-11: the bar for "clearly better", three claims to land (memory-bound serving, equal disk with a subject-level trunk, a new subject arriving), the runs for each with predictions, and the gates between stages.

## The answer so far

- **Real text at equal time and loaded memory: subject copies win on two seeds and two bases.** Copies of the 88-expert MoE, each trained 7,500 steps on its subject, beat the 88-expert generalist by +0.085 and +0.096 (8 of 8 each). Copies of the 8-expert MoE beat the 8-expert generalist by +0.136 and +0.141. On Wikipedia in eight languages the same recipe gains +0.282 and +0.292 (8 of 8 each, 2 seeds); on whole articles +0.288 and +0.310, and the label-free blend over the first 32 tokens keeps 93% and 94%. At full width (5.9M weights per copy) MoE-8 copies gain +0.069 and +0.071 (8 of 8 each, 2 seeds). There, per document, the blend keeps 99% and 94% over the first 128 tokens and beats the generalist told the subject by +0.069 and +0.066 (8 of 8). Without the label, blending the copies over each document's first 32 tokens keeps 93–97% of the gain and beats the generalist told the subject (8 of 8, both seeds), at 39% more compute per document; it ties MoE 88 with a guessed label (−0.007, +0.008). Speed per token, loaded weights and training steps are equal; the price is 8× the disk. At equal disk the MoE-8 copies tie MoE 88 (−0.005 over 2 seeds).
- **Real text at equal disk: no win.** On Wikipedia the language copies tie MoE 88 at equal disk (−0.008 and +0.019, 2 seeds; plan 13, 12-10). On Stack Exchange every walled subject-expert design tied or lost against a fair per-token MoE (walls −0.163 on the tiny model; with an always-on shared expert −0.099, mostly on new targets). On Wikipedia in eight languages, mixed walls won by 0.032 on 5 tiny seeds but lost at mid size (−0.020; −0.018 with a shared expert). Walls in the last layer only shrink the Stack Exchange loss to −0.025 (0 of 8 subjects): the copying damage is gone (repeated targets −0.001), but new targets still lose 0.039. The languages run was dropped on 12-06, after last-layer walls failed on seeds (below).
- **Constructed conflict data: wins, and we know where they come from.** When subjects are made to disagree, walled subject experts beat a same-size flat MoE by about 0.07 on 3 tiny seeds. At full width they lose with 4 private experts per subject (−0.053), win with 11 (+0.013 and +0.045, 2 seeds) and win more with 16 (+0.043, 8 of 8 subjects). The loss is entirely on targets the model could copy from earlier in the window (repeated targets −0.187; new targets +0.047).
- **One fix makes 4-per-subject walls win at full width, on all 3 seeds and all 8 subjects every time:** an always-on shared expert. Against a flat MoE with the same expert: +0.067, +0.066, +0.087 (mean +0.073). Against the plain flat: +0.039, +0.040, +0.059 (mean +0.046). **Plan 14 (12-11, 2 of 3 seeds): against a per-token MoE with top-2 routing, the same weights and the same two expert passes per token, the lead is +0.017 (8 of 8) and −0.001 (5 of 8). By the registered rule the +0.046 comes from the second expert pass, not the walls.** Walls in the last layer only looked like a second fix on seed 0 (+0.048) but depend on the seed: +0.018 on seed 1, −0.103 on seed 2 (copying collapses, repeated targets −0.182). Their 3-seed mean, −0.013, is below the registered +0.01 bar, so that design is withdrawn, and so is the claim that copying damage enters only through early walls.
- **Speed:** the equal-time lead at small batch (+0.098 at batch 16) came from per-expert call overhead in our dispatch loop. With fixed-capacity dispatch MoE 88 costs 1.00–1.07× MoE 8 at batch ≥ 16 (measured 12-05), so at equal inference time subject experts must win on accuracy at equal steps (`theory.md` sections 4 and 6).
- **Memory:** when only one subject's weights can be resident, subject experts (3.423) beat the per-token MoE cut to each subject's most-used 8 / 16 / 32 experts per layer (6.61 / 5.52 / 4.31, no retraining). They also beat the cut retrained with the same recipe and total steps (3.450; by 0.027 on 8 of 8, and again by 0.027 on 8 of 8 on seed 1). They stay level with the full MoE 88 (−0.010 and +0.001 on seeds 0 and 1) with 1/8 of its weights loaded, and beat the MoE 8 generalist of the same memory by 0.136 and 0.141 (8 of 8 each). Per-token routing spreads every subject over nearly all experts.
- **The experts are real specialists.** In every design, swapping in the wrong subject's expert hurt. Specialisation was never the problem; it just did not buy accuracy.
- **Why real text resists:** a per-token MoE that is told the subject can already do anything a subject router can (`theory.md` Proposition 1), and on real text subjects share most of what is to be known (0.1–0.3% of gradient conflict is between subjects; about 11% of tokens are subject-specific), so walls split shared knowledge eight ways.

All losses below are validation cross-entropy in nats (`loss_nat`). Lower is better.

---

## Setup

### Requirements

Python 3.12, torch 2.12 (Apple MPS GPU or CPU), numpy 1.26, scipy 1.13, tokenizers 0.23, pyarrow 14 (Wikipedia only), sentence-transformers and scikit-learn (MiniLM clusters only).

### Code

| File | What it is |
|---|---|
| `chunk_moe.py`, `bench_*.py`, `sim_offload*.py`, `sweep*.sh`, `analyze.py` | Phase 1 toy model, speed benchmarks |
| `subj/prep.py` | Builds tokenizer and token streams from Stack Exchange |
| `subj/subj_moe.py` | The main model and every variant (all later phases) |
| `subj/cluster.py`, `cluster_hidden.py`, `dense_embed.py`, `embed_docs.py`, `prefix_clusters.py` | Cluster files used as "subjects" |
| `subj/subst.py` | Substitution-defined experts (synthetic) |
| `subj/prep_wiki.py` | Wikipedia in 8 languages |
| `subj/xm_all.py`, `subj/analyze_*.py` | Analysis scripts |
| `subj/*_sweep.sh`, `subj/*_q.sh` | Queue scripts: the exact commands for every run |
| `subj/runs/*.jsonl` | One JSON row per finished run |

`replication_code.zip` (next to this file) holds all of the above except data, checkpoints and logs.

Every queue script starts with a comment saying what it tests. Run them from inside `subj/` with zsh. `subj_moe_v1..v25*.py` are backups of earlier versions; older queue scripts were written against the version current at the time and were not re-tested against the latest one.

### Data

1. Stack Exchange Q&A from the Hugging Face dataset `flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl`. Put the per-site `.jsonl.gz` files in `subj/raw/`.
2. `cd subj && python3 prep.py` → `data/{subject}_{train,val,test}.npy`, `data/tokenizer.json`, `data/meta.json`. Eight subjects: math (MathOverflow), physics, biology, chemistry, cs, law, history, cooking. Shared BPE vocabulary of 4,096. 500 validation documents per subject, 8.8–12M training tokens each.
3. Label files in `subj/clusters/`, named `{name}_{subject}_{split}_tok.npy`, one id per token:
   - `lab8`: the true subject (constant per subject file).
   - `pfxsh8`: a random id 0–7 per document.
   - `labrnd`: `lab8*8 + pfxsh8`.
   - `pfx8`: `python3 prefix_clusters.py --K 8 --name pfx8`.
   - `kmeans`, `randcent`: `cluster.py`. `hid8`: `dense_embed.py` then `cluster_hidden.py`. `mini8`: `embed_docs.py`.

   `lab8`, `pfxsh8`, `labrnd` and `minish8` were made with short inline snippets, not a saved script. To rebuild the first three:

   ```python
   import numpy as np, json
   S = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
   rng = np.random.default_rng(0)
   for i, s in enumerate(S):
       for sp in ("train", "val"):
           a = np.load(f"data/{s}_{sp}.npy"); doc = np.cumsum(a == 0) - (a == 0)
           rid = rng.integers(0, 8, doc.max() + 1)[doc]
           np.save(f"clusters/lab8_{s}_{sp}_tok.npy", np.full(len(a), i, np.uint8))
           np.save(f"clusters/pfxsh8_{s}_{sp}_tok.npy", rid.astype(np.uint8))
           np.save(f"clusters/labrnd_{s}_{sp}_tok.npy", (i * 8 + rid).astype(np.uint8))
   ```

   The random ids will differ from the originals, so random-control numbers will match only approximately.

### Two model sizes

| | Tiny | Full |
|---|---|---|
| Layers / width / heads | 2 / 128 / 4 | 4 / 256 / 4 |
| Context / batch | 128 / 16 | 256 / 24 |
| Experts (baseline) | 8 × 384, top-1 | 8 × 512, top-1 |
| Parameters (baseline) | 2.25M | 10.57M |
| Steps | 10,000 | 3,000, later 9,000 |
| Flags | `--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384` | defaults |

### Fairness rules used

- Rival has the same parameter count, the same steps and schedule, and one expert per token.
- If the subject design uses the subject label, the rival gets it too, as an input embedding (`--cl_embed lab8`).
- Random-partition control: same structure with a random id per document in place of the subject.
- Wrong-subject swap: force each subject's text through another subject's experts. Reported as `swap_other_minus_own`.
- Results from 3,000-step runs are weak evidence: in that regime a plain dense model matches the MoE, so capacity is not the limit.

---

## Phase 1 — Toy chunk routing (11-07 to 11-10)

**Idea.** Route a whole chunk of tokens to one expert. The first aim was speed and cache reuse, not loss.

**Setup.** Synthetic data: 8 hidden domains, each a sparse Markov chain, switching with probability 1/`seg_len`. 2 layers, width 64, 8 experts, 2,000 steps, 2 seeds.

```bash
python3 chunk_moe.py --router chunk_first --chunk 16 --seg_len 128 --seed 0 --steps 2000 --T 128 --bs 32 --d 64 --hid 128 --vocab 32 --out results.jsonl
```

Queues: `sweep.sh`, `sweep_hybrid.sh`, `sweep_ideas.sh`, `sweep_deep.sh`. Results: `results*.jsonl`.

| Router | seg_len 4 | 32 | 128 |
|---|---|---|---|
| Per token | 2.64 | 2.01 | 1.92 |
| Dense (no experts) | 2.72 | 2.22 | 2.15 |
| Chunk of 16 | 2.91 | 2.41 | 2.18 |
| Chunk of 16, sees the future (reference) | 2.75 | 2.22 | 1.96 |

**Finding.** Per-token routing wins everywhere. Chunk routing makes experts follow the domain but costs 0.26–0.40. On speed, chunk routing needs 13–15× fewer expert loads in an offload simulation and is 1.6–3× faster per expert call on CPU when experts do not all fit in cache (`bench_cache.py`, `sim_offload.py`). A shared base plus small per-expert deltas kept most of the speed gain for +0.09 to +0.14 loss.

## Phase 2 — Subject-wise MoE on Stack Exchange (11-14)

**Idea.** Same question on real text with 8 subjects. Full-size model, 3,000 steps.

```bash
python3 subj_moe.py --route chunk --chunk 64 --seed 0 --tag chunk64_s0 --steps 3000 --bs 24 --out runs/phase1.jsonl
```

Queue: `phase1.sh`. Results: `runs/phase1.jsonl`. Analysis: `analyze_subj.py`.

| Routing | Loss (seed 0, seed 1) |
|---|---|
| Per token | 3.932, 3.954 |
| Dense | 3.952 |
| True subject label picks the expert | 4.234, 4.203 |
| Chunk of 64 | 4.276, 4.274 |
| Chunk of 64 + nudge towards the label | 4.379, 4.401 |

**Finding.** Chunk routing does produce subject experts, but even perfect subject routing is about 0.28 worse than per-token: each expert sees an eighth of the data.

## Phase 3 — Clusters as subjects, and EDL (11-20 to 11-22)

**Idea.** Use unsupervised clusters instead of labels. Two ways: fixed routing by the previous chunk's cluster (c-BTM style), and Expert Divergence Learning (Li et al. 2026), a loss that pushes different domains' routing apart on a per-token router.

```bash
python3 subj_moe.py --route cluster --cl_file kmeans --cl_ctx prev --seed 0 --tag cl_km_prev_s0 --steps 3000 --bs 24 --out runs/cluster.jsonl
python3 subj_moe.py --route token --edl 0.005 --edl_labels subject --seed 0 --tag edl_subj_s0 --steps 3000 --bs 24 --out runs/edl.jsonl
```

Queues: `cluster_sweep.sh`, `edl_sweep.sh`, `followup_sweep.sh`, `weak_sweep.sh`, `minilm_sweep.sh`. Analysis: `analyze_cluster.py`.

| Fixed routing by | Loss |
|---|---|
| Random expert per chunk | 4.449, 4.515 |
| tf-idf k-means | 4.377, 4.365 |
| Hidden states of a frozen model (uses a second model) | 4.288, 4.306 |
| MiniLM embeddings (uses a second model) | 4.303, 4.320 |

| EDL labels (per-token baseline 3.943) | Loss |
|---|---|
| True subject | 3.987, 4.019 |
| tf-idf clusters | 3.965, 4.022 |
| Random per chunk | 4.091, 4.225 |
| Weak EDL (0.0005), subject | 3.976 |

**Finding.** Better clusters give lower loss, but all fixed routing is far behind per-token. EDL makes routing follow subjects at a cost of 0.03–0.06; the paper's gain did not reproduce at this scale. One early "random labels are best" result (3.971) was retracted when its second seed gave 4.072.

## Phase 4 — Friend's report and the exposure-matched test (11-22)

Compared with `MOE_RESEARCH_COMPLETE_EXPERIMENT_HISTORY.md` (larger models, 32 experts top-4, 3–4 seeds). Both found hard chunk routing loses. Their EDL gained about 0.01 where ours lost. Their key point: removing an expert and seeing its subject suffer proves little, because that expert simply saw more of that subject.

Added an exposure-matched test: ban one expert, compare damage on own-subject and other-subject tokens within matched bins.

```bash
zsh xm_key.sh   # runs subj_moe.py --load <ckpt> --xm_out ... ; then python3 analyze_xm.py
```

**Finding.** Per-token experts (with or without EDL) show no real subject specialisation once exposure is matched. Experts routed consistently over spans do (+12 to +25 thousandths of a nat).

## Phase 5 — Document clusters (11-23)

Route every token by its whole document's MiniLM cluster (`--route doc --doc_route mini8`). Queue: `doc_sweep.sh`.

| | Loss |
|---|---|
| Document cluster | 4.231, 4.223 |
| True label | 4.234, 4.203 |
| Shuffled per document | 4.502, 4.613 |

**Finding.** Clusters are as good as labels and meaning matters, but still 0.28 behind per-token.

## Phase 6 — Hybrid: general + subject experts (11-23)

**Idea.** Output = general expert (per token) + λ × subject expert, trained jointly, matched in size to the 8 × 512 MoE.

```bash
python3 subj_moe.py --ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --lam_mode one --subj slide --seed 0 --tag hyb1_slide_s0 --out runs/hybrid.jsonl
```

Queues: `hyb_sweep.sh` … `hyb_sweep7.sh`. Analysis: `analyze_hybrid.py`.

| | Loss |
|---|---|
| Two per-token banks (control) | 3.950 |
| Subject bank, learned gate | 4.034 (gate closes to about 0.05) |
| Subject bank forced on | 4.222, 4.153 |

**Finding.** Given the choice, the model switches the subject experts off. Forcing them on is worse.

## Phase 7 — Three tweaks: slot, delta, film (11-23)

| Tweak | Flag | Result |
|---|---|---|
| Slot: subject expert is a ninth choice for the router | `--ffn slot` | 3.998 vs 3.932 |
| Delta: per-token MoE + low-rank per-cluster adjustment | `--ffn delta --hid 488` | 3.951, 3.976 vs 3.932, 3.954 |
| Film: per-cluster scale and shift | `--ffn film --hid 512` | 3.947, 3.934 |

Queues: `hyb_sweep7.sh`, `seeds_delta.sh`. The delta swap test (`--swap_out`) confirmed the right cluster's adjustment was best for all 8 subjects. **Finding:** ties at best.

## Phase 8 — Document-memory clusters and longer training (11-23)

**Idea.** A causal, nearly free subject signal: the running average of word vectors over the document so far (`prefix_clusters.py`). Info-matched control: give the same cluster id to the per-token MoE as input (`--cl_embed pfx8`).

```bash
python3 subj_moe.py --ffn delta --hid 488 --subj doc --doc_route pfx8 --steps 9000 --bs 24 --seed 0 --tag L_pfxd_s0 --out runs/long.jsonl
```

Queues: `pfx_sweep2.sh`, `long_sweep.sh`.

| 9,000 steps, seed 0 | Loss |
|---|---|
| Per-token MoE | 3.311 |
| Per-token MoE + cluster id as input | 3.321 |
| Delta with document-memory clusters | 3.357 |
| Delta with random clusters | 3.370 |
| Dense | 3.427 |

**Finding.** At 3,000 steps nothing separated. At 9,000 steps, where capacity matters, the subject design loses by 0.046. Token-level breakdown (`analyze_tokloss.py`, `analyze_conflict.py`): the subject model is about 0.04 worse on every token type.

## Phase 9 — Substitution-defined experts (11-23)

**Idea.** Define an expert by what can replace it: if supplying an intermediate result makes an expert unnecessary, that expert "owns" that computation. Synthetic task y = A(a,b) + B(c,d), router picks a subset of 4 experts with a compute penalty.

```bash
THREADS=2 python3 subst.py --mode sub --lam 0.02 --N 11 --d 64 --lr 3e-3 --steps 5000 --cost_warm 0.4 --hid 48 --seed 0 --tag subw02_h48_s0
python3 analyze_subst.py
```

Queues: `subst_sweep.sh`, `subst_sweep2.sh`, `subst_sweep3.sh`. **Finding:** no clean ownership emerged; knowledge was spread across experts. Stopped.

## Phase 10 — Gated hybrids at full size (11-23, 6,000 steps)

Queues: `hyb_long.sh`, `gate_sweep.sh`. Results: `runs/hyblong.jsonl`.

| | Loss |
|---|---|
| Matched per-token MoE (8 × 768) | 3.481 |
| Hybrid, gate from the general expert's output | 3.505 |
| Output-level bank, per-token control | 3.514 |
| Output-level bank, document clusters | 3.558 |

**Finding.** Gates never became selective. Known flaw: the gate cost was not wired into the hybrid.

## Phase 11 — Tiny model with true labels: branching and the professor (11-23)

Switched to the tiny model so tests are fast, and to true labels so a bad router cannot be blamed.

Baselines (10,000 steps): MoE 4.027 (seed 1: 4.126); MoE + label 4.023; dense 4.152. An earlier 3,000-step tiny round was thrown out because dense beat MoE there.

**Branching trees** (`--ffn branch`; `branch_tiny.sh`, `branch_early_gpu.sh`): experts split 1→2→4→8, children inherit weights. All variants 4.10–4.15, losing by 0.07–0.12. A version that splits only on measured gradient conflict (`--ffn abranch`) showed why: the best learned split resolves 20–30% of conflict, a subject split 0.1–0.3%.

**Professor** (`--prof --budget 0.2`): a second expert consulted on about 20% of tokens, after the base model.

```bash
python3 subj_moe.py --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --prof --budget 0.2 --subj_hid 128 --out_subj cluster --doc_route lab8 --seed 0 --tag GP_sub128_s0 --out runs/tiny10k_gpu.jsonl
```

Queues: `prof_q.sh`, `prof_seeds_q.sh`, `wide_q.sh`, `f10_q.sh`.

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Professor chosen by subject | 3.990 | 4.057 | 3.988 |
| Professor chosen per token, no label | 4.015 | 4.099 | 4.021 |
| Professor chosen per token, label as input | 3.991 | 4.003 | — |
| Flat MoE, 10 experts + label (more parameters) | 3.993 | 3.993 | — |

**Finding.** The subject professor beat the unlabelled per-token one on three seeds. Once the per-token version also got the label, the gap closed. The gain was the label, not the subject expert.

## Phase 12 — Cloning, either/or, niche, ceiling (11-23 to 11-24)

Queues: `plan_q.sh`, `slot_q.sh`, `niche_q.sh`. Results: `runs/plan.jsonl`, `runs/niche.jsonl`.

| Test | Subject design | Fair rival | Outcome |
|---|---|---|---|
| Late cloning: each expert cloned into 8 subject copies mid-training (`--ffn clone`) | 3.975 | Flat 64 + label: 3.911 | Lost |
| Either/or: one expert per token, general or subject (`--ffn slot --slot_k 1`) | 4.029 | Flat 16 + label: 3.971 | Lost |
| Niche: a specialist add-on trained on one subject, base fixed | law 4.270 → 4.124 | Generic add-on: 4.224 | Specialist better, but it saw 8× more of its subject |
| Ceiling: whole model fine-tuned on one subject | math 3.285, law 3.936 | Mixed fine-tune: 3.529, 4.213 | Large gains on the own subject |

## Phase 13 — Whole-model subject branches (11-24)

**Idea.** Take a trained model, make 8 copies, train each on its own subject for 375 steps. Compare with the same model trained 3,000 more mixed steps (same total steps, same data per subject).

Queues: `bt_q.sh`, `bt7_q.sh`, `fbt_q.sh`, `fbt2_q.sh`, `sat_q.sh`, `sat2_q.sh`, `sat3_q.sh`. Results: `runs/bt.jsonl`, `bt7.jsonl`, `fbt.jsonl`, `sat.jsonl`. A branch result is the mean over the 8 branch runs of each branch's loss on its own subject.

| Setting | Branches | Same model, mixed | Same-size flat MoE |
|---|---|---|---|
| Tiny, 8 experts | 3.904 | 3.975 | 3.907 (88 experts; branches step-matched: 4.066) |
| Full size, 8 experts | 3.221 (seed 1: 3.282) | 3.264 (3.329) | 3.187 (64 experts + label) |
| Tiny, 64-expert base, +3,000 steps, 3 seeds | 3.837 / 3.834 / 3.840 | 3.852 / 3.855 / 3.855 | 3.867 / 3.837 (512 experts) |
| Tiny, 64-expert base, +12,000 steps, 2 seeds | 3.723 / 3.725 | 3.737 / 3.746 | 3.739 / 3.711 |

**Finding.** Branches reliably beat continuing the same model on mixed data (all 24 subject comparisons in the saturated setting). Against a flat MoE with the same total parameters it is a loss or a wash.

## Phase 14 — Conflicting-subject data and subject-grouped experts (11-24 to 11-25)

**Idea.** If subject experts fail because subjects never disagree, make them disagree. `CONFLICT=n` gives each subject its own fixed shuffle of token ids 300…300+n, in training and validation alike, so the same context needs different answers by subject.

**Subject groups** (`--route group --n_clusters 8`): 88 experts in 8 groups of 11. The label picks the group, a per-token router picks within it. **Mixed** (`GSHARE=40`): 40 experts open to all subjects plus 6 private per subject. Both have exactly the flat model's parameters.

```bash
# flat
CONFLICT=2000 python3 subj_moe.py --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --seed 0 --tag X88L_s0 --out runs/conf.jsonl
# subject groups
CONFLICT=2000 python3 subj_moe.py --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --route group --n_clusters 8 --steps 10000 --seed 0 --tag XGRP88_s0 --out runs/conf.jsonl
# mixed
CONFLICT=2000 GSHARE=40 python3 subj_moe.py --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --route group --n_clusters 8 --steps 10000 --seed 0 --tag SH40_c2000 --out runs/conf.jsonl
# random-group control: label still fed, group picked by a random per-document id
CONFLICT=2000 GRPMOD=1 python3 subj_moe.py --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed labrnd --route group --n_clusters 8 --steps 10000 --seed 0 --tag XRG88_s0 --out runs/conf.jsonl
```

Queues: `conf_q.sh`, `confg_q.sh`, `confg2_q.sh`, `confg3_q.sh`, `dose_q.sh`, `share_q.sh`, `share2_q.sh`, `full_q.sh`. Results: `runs/conf.jsonl`.

**Heavy conflict (2,000 tokens shuffled), tiny model**

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Flat | 4.555 | 4.567 | 4.545 |
| Subject groups | 4.513 | 4.450 | 4.474 |
| Mixed | 4.505 | 4.483 | 4.478 |
| Random groups | 5.061 | 5.085 | — |

Subject groups beat flat on all 24 subject comparisons (mean 0.077); so does mixed (mean 0.067). Random groups are 0.5 worse than flat, so the gain is from subject, not from grouping. Run-to-run noise for identical settings was about 0.004.

**By amount of conflict (tiny model)**

| Tokens shuffled | Flat | Subject groups | Mixed |
|---|---|---|---|
| 0 (original data) | 3.907 | 4.071 | 3.946 |
| 100 | 4.096 / 4.073 / 4.089 | 4.150 | 4.074 / 4.081 / 4.086 |
| 500 | 4.334 | 4.297 | 4.299 |
| 1,000 | 4.441 | 4.384 | — |
| 2,000 | see above | | |

Single numbers are seed 0 only. At 100 tokens it is a tie over three seeds.

**Full size, heavy conflict** (`full_q.sh`: 4 layers, 32 experts, 35.8M parameters, 9,000 steps, seed 0): flat 3.735, mixed (16 shared + 2 per subject) 3.733. A tie.

**Finding.** Subject experts pay off in proportion to how much subjects disagree, and only while the model is small. A larger flat model learns the subject split well enough by itself.

Checked 12-01 from the saved results: the full-size pair is not simply under-trained (about 18 tokens per active weight, against about 23 for the tiny runs), and the flat full-size MoE's own experts split by subject without being told to: removing one costs its own subject 0.63 and the others 0.005 (specificity 208; mixed 975), expert-to-subject NMI 0.33 in layer 1. The size trend is the same on natural conflict (languages, Phase 15: +0.032 tiny, −0.066 full). Both full-size pairs are one seed.

Correction (12-01): "the bigger flat model learns the split by itself" is not the whole reason. The tiny flat model's experts split by subject just as strongly (removal specificity 159–284, NMI 0.42–0.48 over 3 seeds, against 208 and 0.33 at full size), and subject groups still beat it there. Both flat models find the split; only the tiny one pays for doing it with shared experts.

**Queued 12-01: why the win disappears at full size** (`fconf_q.sh`, `fconf_an.py`; full_q.sh settings, checkpoints saved). (A) Seed 1 at CONFLICT=2000, flat against mixed: is the tie real? (B) Maximum conflict, every id from 300 up (3,796 ids, 62% of tokens, against 2,000 ids and 51%), seed 0: if the walls win only when subject-specific content is large relative to the model's room, the win comes back here; if a bigger model absorbs conflict whatever its amount, it stays a tie. Per-token losses are split into conflicted and other targets. Written before running: (A) tie again, gap under 0.015. (B) a tie or a small win for mixed, at most 0.03: the extra ids are rarer tokens, so the extra conflict is mostly in what must be stored, not in how often it is used.

**Result** (`runs/fconf_an.log`; finished 12-01 17:49; per-token losses on 128 windows per subject, paired per window, ± s.e.).

- **(A) Seed 1, CONFLICT=2000:** flat 3.771, mixed 3.733 (`loss_nat`). Per token, mixed is better by **0.031 ± 0.002 on 8 of 8 subjects**, on conflicted targets (0.040) and on the others (0.020). Prediction (a tie, under 0.015) failed. Mixed scored the same on both seeds (3.733, 3.733); the flat model moved (3.735, 3.771). The training curves show the difference held from the start (seed 0: flat ahead by about 0.01 throughout; seed 1: mixed ahead by about 0.02 throughout), so it comes from the starting weights, not a late blip. Over two seeds mixed wins at full size by about 0.02, a quarter of the tiny model's 0.077.
- **(B) Maximum conflict (3,796 ids), seed 0:** flat 3.784, mixed 3.844. Mixed is **worse by 0.051 ± 0.003, on 0 of 8 subjects**, by the same amount on conflicted and other targets. Prediction (a tie or a win of at most 0.03) failed in the other direction. Going from 2,000 to 3,796 shuffled ids cost flat 0.049 and mixed 0.111. On the tiny model the gain grew with conflict (0.035, 0.057, 0.077 at 500, 1,000, 2,000 ids); at full size more conflict removes it. One seed; the seed swing at full size is about 0.03, smaller than this gap.
- **Specialisation is unchanged:** mixed's experts are still far more subject-specific (removal specificity 928, wrong-label cost 1.68, against flat 159 and 1.08). It does not buy accuracy here.
- **Possible reason (untested):** the walls give each subject 2 private experts out of 32, plus 16 shared ones that all 8 subjects contend for. When most tokens mean something different per subject, a flat model can hand each subject as many experts as it needs; the walls cannot. Test: all-private subject groups (4 per subject, no shared) at maximum conflict against the existing flat run.

**Queued 12-01 21:23: all-private subject groups at maximum conflict** (`grpmax_q.sh`, `grpmax_an.py`; full size, CONFLICT=3796, seed 0, `--route group --n_clusters 8` without GSHARE: 4 private experts per subject, none shared, same storage; pairs with the flat and mixed runs above). Written before running: if too few private experts is the reason, groups tie or beat flat and beat mixed by 0.05 or more; if the walls themselves cost accuracy at full size, groups lose to flat by 0.03 or more. Bet: groups beat mixed by at least 0.03 and land within 0.03 of flat.

Result (`runs/grpmax_an.log`; finished 12-01 about 22:20; 1,024 windows, paired, ± s.e.): groups 3.843 (`loss_nat`; flat 3.784, mixed 3.844). Groups are **worse than flat by 0.056 ± 0.003, on 0 of 8 subjects** (conflicted targets 0.048, other targets 0.068), and tie mixed (0.005 ± 0.002 worse, 2 of 8). The bet failed; the second outcome held. Doubling each subject's private room and removing the shared experts changed nothing: both wall designs lose to the flat model by about 0.05. At full size and maximum conflict the walls themselves cost accuracy; too few private experts is not the reason. The groups' experts are the most subject-bound of the three (layer-1 NMI 0.78, against 0.38 mixed and 0.26 flat). Why walls hurt here and helped on the tiny model is not explained by our data. One seed.

**Missed earlier, found 12-01.** A full-size pair at nearly maximum conflict had already been run on 11-27/28 (`next_q.sh`, tags `CEIL_flat` and `CEIL_grp`, CONFLICT=3700, seed 0) and was never written up: flat 3.790, all-private groups 3.930, so groups worse by 0.14. Same direction as tonight's run (0.056 worse at 3,796 ids); the size differs, and only tonight's run has per-token losses.

**Queued 12-01: depth at full width** (`bdepth_q.sh` part 2, `depth_an.py`; after the inference timing below). Full-size settings with 2 layers instead of 4, CONFLICT=3796, seed 0, flat 32-expert MoE against all-private groups (4 per subject). On the tiny model, 2 → 4 layers cut the groups' win from 0.08 to 0.026 while width 256 only cut it to 0.063 (`DEEP_*`, `WIDE_*` above); at full size (4 layers) groups lose by 0.056. No earlier run used full-size settings with 2 layers. Written before running: if depth is the main reason, groups beat flat here by 0.03 or more; if they tie or lose, depth is not the reason, and the other full-size changes (32 experts instead of 88, so 4 per group instead of 11; context 256; hidden 512) are the suspects. Bet: groups win by about 0.05.

Result (12-02 03:44, `runs/depth_an.log`): groups **worse than flat by 0.053 ± 0.003 on 0 of 8 subjects** (flat 3.872, groups 3.924), the same as with 4 layers (0.056 ± 0.003). The bet failed: depth is not why the walls stop paying at full size. Groups are worse even on the conflicted targets (0.048 with 2 layers, 0.048 with 4), the tokens the walls are meant to protect. The walls do specialise (L1 NMI 0.77 against flat 0.41; removal specificity 598 against 297). On the tiny model, width 256 kept most of the win (0.063), so of the full-size changes the likeliest cause is the expert count: 4 private experts per subject against 11 on tiny, while the flat model, told the subject, can give any subject as many of its 32 as it needs. Not tested; context 256 and hidden 512 are not ruled out.

**Queued 12-02: experts per subject** (`gcount_q.sh`, `gcount_an.py`). Tests the likeliest remaining cause by changing only the expert count, in both directions. (1) Full width, 2 layers, **88 experts (11 per subject)**, CONFLICT=3796, seed 0; otherwise identical to `FX32L2_*`. (2) Tiny model, **32 experts (4 per subject)**, CONFLICT=3700, seed 0; otherwise identical to `CEILT_*` (groups +0.11 at 88 experts). (3) Only if (1) has groups ahead, (1) again with seed 1. Written before running: if group size is the cause, (1) groups beat flat by 0.03 or more and (2) the tiny win falls below 0.03 or reverses; if (1) still loses and (2) still wins by 0.08 or more, group size is not the cause and context 256, hidden 512 and batch 24 are left. Bet: (1) groups win by about 0.04; (2) the tiny win halves to about 0.05. Memory: uncapped, the 88-expert full-size pair took 17 + 10 GB (over the 10 GB cap: the dispatch pads every expert to the busiest one), so the full-size runs go one at a time with the GPU allocator capped at 8 GB. Earlier full-size pairs ran two at a time and their memory was not measured. The 88-expert flat run then trained to the end and saved its checkpoint, but ran out of memory in the after-training swap test (32 sequences forced through one expert; padded to all 88 experts). Fixed without rerunning (`gcount2_q.sh`): `EVAL_BS=8` evaluates 8 sequences at a time (same losses), and missing RESULT lines are recomputed from the checkpoints.

Result, seed 0 (12-02 about 15:30, `runs/gcount_an.log`; paired per window, 1,024 windows, ± s.e.):

| | 4 private experts per subject | 11 private experts per subject |
|---|---|---|
| Tiny (2 layers, d128) | **+0.001 ± 0.003** (5/8 subjects) | +0.11 (3 seeds, `loss_nat`) |
| Full width, 2 layers | −0.053 ± 0.003 (0/8) | **+0.013 ± 0.002** (7/8) |

(+ = groups better than flat; new cells in bold.) Group size is the main cause: 11 → 4 per subject erases the tiny win, and 4 → 11 turns the full-size loss into a win, a swing of 0.066. Predictions: (2) the tiny win fell below 0.03 as the criterion for "group size is the cause" required, but my bet (halves to 0.05) failed; (1) the full-size groups won, but by 0.013, not the 0.03 or more predicted (failed). In both new cells walls help on conflicted targets (tiny +0.020, full +0.023) and cost on the rest (−0.030, −0.003). At full size, even with 11 per subject, the win is a fifth of the tiny one. Seed 1 (12-02 about 17:30): groups **+0.045 ± 0.002 on 8 of 8 subjects** (flat 3.891, groups 3.846; new targets +0.075, repeated +0.004). Mean of the two seeds +0.029. The walls barely move between seeds (3.831 / 3.846); the flat rival moves by 0.047, and its seed-1 copy is worse (repeated-target loss 2.888 against 2.806), so the seed spread is mostly the flat arm's.

**Why group size matters: walls add subject knowledge but break in-context copying (12-02, no new runs; found by a review of all results, checked by hand).** Split every paired per-token file by whether the target token already appeared earlier in the window (+ = groups better than flat, ± s.e. over windows):

| CONFLICT=3796, seed 0 | All | New targets (57%) | Repeated targets (43%) |
|---|---|---|---|
| Full 2L, 4 per subject | −0.053 | **+0.046 ± 0.003** | **−0.179 ± 0.005** |
| Full 2L, 11 per subject | +0.013 | +0.043 ± 0.003 | −0.029 ± 0.004 |
| Full 4L, 4 per subject | −0.056 | +0.032 ± 0.003 | −0.168 ± 0.005 |
| Full 4L, mixed (16 shared + 2 private) | −0.051 | +0.014 ± 0.002 | −0.135 ± 0.004 |
| Tiny, 4 per subject (CONFLICT=3700) | +0.001 | +0.004 ± 0.003 | −0.009 ± 0.005 |

Walls always help on targets the model must know (+0.03 to +0.05 at full width) and hurt where it can copy from context. Going from 32 to 88 experts, flat gains +0.043 on new targets and +0.007 on repeated ones; groups gain +0.041 and **+0.165**. So group size does not change the knowledge gain; it repairs the copying the walls break. Reading: copying is a skill all subjects share (under CONFLICT the copy map is the same in every subject); a flat model learns it once, walls make each subject relearn it in its own experts from an eighth of the data. Mixed walls (shared experts offered as top-1 alternatives) do not protect it. The same split on natural text (reported by the review, not yet rechecked): MoE-8 subject experts against MoE 88, +0.014 on new targets, −0.055 on repeated, i.e. the tie.

**Fairness problem found in the same review: the 88-expert flat rival is unbalanced.** Layer-1 experts below half their fair share: flat 88 tiny 37 / 39 / 33 (3 seeds), flat 88 full 32 (busiest expert 3–4.6× the mean); every flat 32, every walled model: 0–1. The balancing weight (`--aux`) was never tuned (0.01). Flat 88 is no better than flat 32 on the tiny model (4.637–4.660 vs 4.639); at full width it is better by 0.029 (seed 0), almost all on new targets. Seed noise is also larger than the full-size win: flat 88 seed 0 3.842, seed 1 3.889. The training dispatch pads every expert to the busiest one and `bench_time.py` loops over experts with a GPU sync per expert, so imbalance and our code inflate MoE 88's time; the "3× faster" and +0.10 equal-time claims need a fair benchmark before the report uses them.

**Never written up, found 12-02** (`runs/wiki.jsonl`, `next_q.sh`): languages, 24 experts, mixed (8 shared) against flat, seeds 2 and 3: 3.847 vs 3.874 and 3.867 vs 3.915, so mixed wins 3 of 4 seeds (mean +0.029; seed 0 −0.026). Languages at mid size (3 layers, d192, 88 experts): mixed 16 loses, 3.320 vs 3.300.

**Plan, 12-02 (ranked; from five independent reviews of all results: mechanism, literature, speed, skeptic, new designs).**
1. **Balanced flat rival** (settles the fairness problem; about 2.5 h). Tiny `CEILT` settings, flat 88 with `--aux 0.05` and `0.1`; then full width 2L flat 88 at the better value, against the existing groups files. Predictions disagree between reviews (skeptic: the full-size +0.013 becomes a tie; mechanism: flat improves under 0.01). Mine: flat gains under 0.015 at full width, since flat 88 already gains +0.043 on new targets over flat 32.
2. **Always-on shared expert under the walls** (aims at the copying damage; about 2.5 h, ~5 lines of code). Both arms get one dense FFN on every token (DeepSeekMoE's shared expert; FlexOlmo and BTX also keep a generalist); full width 2L, 32 experts (4 per subject), CONFLICT=3796. Prediction: the repeated-target deficit shrinks from −0.18 to −0.06 or less while new targets keep about +0.045, so groups win by 0.01 or more where they now lose by 0.053.
3. **Walls in some layers only** (`GLAYERS`; about 2.2 h). Same settings, walls in layer 0 only and layer 1 only. Task-level MoE for translation (Kudugunta et al. 2021) routes by task only on the output side; the mechanism review predicts the opposite (layer 0). The result decides where subject knowledge should sit.
4. **Fair speed and memory** (about 3 h of code, 1.5 h idle machine, 0.3 h evaluation). Per-token MoE dispatch without per-expert GPU syncs; time a walled model served per subject (11 experts) against flat 88 and 32 at batch 1–256; and the equal-memory rival: MoE 88 cut down to each subject's 8 most-used experts (no training), against MoE-8 subject experts at the same resident weights (2.3M against 18M).
5. **Seeds for whichever full-size result becomes the headline** (about 5 h for 2 more seeds).
6. **Natural text with the winning design from 2 or 3** (languages at mid size, where mixed lost 0.020; Stack Exchange tiny; about 3 h).
Not first: family-tree subject copies, weight-merging copies, drop-upcycled rival, subject word tables (they would invert the CONFLICT permutation outright), finer top-k experts, per-subject routers, subject-specific attention.

**Queued 12-02 16:20: plan steps 1–3** (`plan1_q.sh`, `plan1_an.py`; after `gcount2_q.sh`; replaces `gnext_q.sh`, whose 4-layer 88-expert run would have repeated the unbalanced-rival problem). New options in `subj_moe.py`: `SHEXP=n` (one shared FFN of hidden n on every token, added to the routed expert's output) and `GLAYERS=list` (walls only in the listed layers). The queue first checks, on the tiny model, that `UNPAD` and `GLAYERS=0,1` reproduce plain walls exactly at step 0 and within 0.02 after 300 steps, and stops if not. Predictions as in the plan, written in the script header: (1a) tiny flat 88 with `--aux` 0.05 / 0.1 improves by under 0.03, walls keep 0.07 or more; (1b) full-width flat 88 at the better value improves by under 0.015, walls' lead 0 to +0.01; (2) with a shared expert in both arms, groups beat flat by 0.01 or more, repeated-target deficit −0.06 or better; (3) walls in layer 0 only beat flat by 0.01 or more, walls in layer 1 only lose by 0.03 or more. Every comparison is reported split into new and repeated targets.

**Result 1a (12-02 about 20:45, `runs/plan1_an.log`): balancing does not help the flat rival; it hurts it.** Tiny, CONFLICT=3700, flat 88, seed 0. Stronger balancing makes the flat model fully balanced (layer-1 idle experts 37 → 0; busiest expert 3.7× → 1.6× and 1.2× the mean) but **worse**: 4.692 (`--aux 0.05`) and 4.701 (`--aux 0.1`) against 4.637–4.660 at 0.01 (3 seeds). Walls (4.530–4.546) now lead by about 0.15. My prediction (flat improves by under 0.03, walls keep at least 0.07) held in direction; flat did not improve at all. The fairness worry is answered on the tiny model: the idle experts were not what held the flat model back, and the walls' win is not a balancing trick. **Result 1b (12-02 about 21:30): the same at full width.** Flat 88, `--aux 0.05`, seed 0: fully balanced (layer-1 idle experts 32 → 0, busiest 3.1× → 1.8×) and **worse than the aux 0.01 flat by 0.024 ± 0.002 on 0 of 8 subjects**, almost all on repeated targets (new −0.004, repeated −0.049). Walls against the balanced flat: **+0.037 ± 0.002 on 8 of 8** (new +0.046, repeated +0.020). Predictions: mine (flat improves by under 0.015, walls' lead 0 to +0.01) right in direction, wrong in size; the skeptic review's (the +0.013 becomes a tie) failed; the mechanism review's (flat improves by under 0.01, the win survives) held. Reading: the flat model's uneven load is partly useful. Forcing it even mostly damages copying, which fits a flat model that serves copying through a few heavily used shared experts. Timing: the laptop slept repeatedly (lid closed) between 19:48 and 21:02, so these runs' times are not usable.

**Result 2 (12-02 about 22:30): an always-on shared expert makes the walls win at full size.** Full width, 2 layers, 32 experts (4 per subject), CONFLICT=3796, seed 0, one dense FFN of expert size on every token in both arms (`SHEXP=512`). Walls against flat: **+0.067 ± 0.002 on 8 of 8 subjects** (new targets +0.063, repeated **+0.070**), where without the shared expert they lost by 0.053 (repeated −0.179). The shared expert repairs the walls' copying (walls with it against walls without: +0.091; repeated +0.144). It *hurts* the flat model (−0.028; repeated −0.105), so against the best flat model (no shared expert, one expert's worth fewer weights) the walls with it still lead by +0.039. Predictions: plan (walls win by 0.01 or more, repeated deficit −0.06 or better) held; `theory.md` (repeated → 0, total about +0.027) right in direction, too small: walls end up *better* at copying than flat. First design where 4 private experts per subject win at full size; one seed.

**Result 3, first half (12-02 about 23:15): walls in layer 0 only are worse than walls everywhere.** Same settings as result 2 without the shared expert: walls only in the first layer lose by **0.083 ± 0.004 on 0 of 8** (new +0.021, repeated **−0.216**), against −0.053 with walls in both layers. The copying damage comes in through the early layer. My bet (layer-0 walls win by 0.01 or more) and the mechanism review's (same) failed; this favours `theory.md`'s H_in (early walls corrupt what attention matches on) over H_out. Walls in layer 1 only are running.

**Result 3, second half (12-03 about 00:05): walls in the last layer only win.** Walls only in layer 1 (layer 0 open to all): **+0.048 ± 0.002 on 8 of 8** (new +0.007, repeated **+0.100**). With walls in layer 0 only: −0.083. With walls in both layers: −0.053. Early walls break copying; walls on the output side do not, and even copy better than flat. My bet and the mechanism review's (layer 0 wins, layer 1 loses) were both wrong. The literature review's reading of task-level MoE for translation (route by task only on the output side) was right, and `theory.md`'s H_in is confirmed.

**Plan 2 (1), routing check (12-03 about 00:40, `runs/routes_an.log`): no copy experts; prediction failed.** In every model the 5 busiest experts handle repeated targets at the base rate: 0.40–0.47 against 0.43. Normalised MI between expert and repeated/new is 0.01–0.02, and no expert handles more than 70% repeated targets. Copying is not done by a few busy experts. So my reading of the balancing result ("flat serves copying through a few busy shared experts") is wrong and withdrawn. That balancing hurts flat's copying stands, but why is open.

**Plan 2 (3a), equal resident memory (12-03 about 01:00): subject experts win by a wide margin.** MoE 88 (tiny, real text, 90k steps, 3.413) cut to each subject's most-used experts per layer, with no retraining: 8 experts (the resident memory of one MoE-8 subject expert) **6.611**; 16 experts 5.517; 32 experts 4.306. MoE-8 subject experts at that memory score 3.423, better than the 8-expert cut by 3.19 on 8 of 8. Even 4× their memory (32 experts), the cut MoE 88 is 0.88 worse. Per-token routing spreads every subject over almost all experts (routing–subject NMI 0.01–0.06), so the experts a subject's tokens need cannot be kept in a small budget. Prediction (k = 8 costs 0.10 or more) held, far beyond; (k = 32 within 0.03) failed. Caveat: no fine-tuning after pruning. A pruned-then-retrained MoE 88 is the stronger rival a reviewer will ask for. (Run in plan 5: 3.450, still 0.027 behind on 8 of 8.)

**Plan 2 (4), real text with the shared expert (12-03, Stack Exchange tiny, 88 experts, 11 per subject, seed 0): walls still lose.** Walls + shared expert against flat + shared expert: **−0.099 ± 0.003 on 0 of 8** (new −0.113, repeated −0.072). On natural text the walls' loss is on knowledge (new targets), not copying: these subjects share most of what is to be known, and walls split it eight ways. Prediction (at least halves the 0.163 deficit; does not win): 0.099 is not half, failed; did not win, held. **Languages at mid size (12-03 17:51): walls lose −0.018 ± 0.003 on 1 of 8** (new −0.052, repeated **+0.040**). Prediction (wins by 0.01 to 0.03): failed; the shared expert changes nothing here (mixed walls lost 0.020 at the same size). On languages the split is the reverse of the conflict data: walls help copying and hurt knowledge.

**Plan 2 (2), 16 private experts per subject (12-05 11:20; full width 2L, 128 experts, CONFLICT=3796, seed 0; `subj/law3_an.py`): walls win by +0.043 ± 0.002 on 8 of 8** (new +0.083, repeated −0.012). Flat 3.864, walls 3.819. The copying law (`theory.md` section 8, fitted on 4 and 11 per subject) predicted repeated −0.014: observed −0.013, so the law predicted the copying damage out of sample. The total beat the prediction (+0.020) because the knowledge term rose to +0.085 instead of staying at +0.046. About half of that is the flat rival getting worse with 128 experts (new-target loss 4.614 → 4.637); walls improved by 0.017. Refit on three points: repeated-target damage −2.62 m^−1.90 (before: −2.42 m^−1.85). Walls by group size at full width: 4 per subject −0.053, 11 +0.013, 16 **+0.043**.

**Plan 2 (3b), fair inference timing (12-05 11:20, `runs/bench2*_*.jsonl`): the speed gap closes.** With fixed-capacity dispatch (no per-expert GPU sync), MoE 88 costs **1.07 / 1.00 / 0.83×** MoE 8 at batch 16 / 64 / 256 on the GPU (tiny), and 1.02 / 1.02 at full width; the old loop gave 7.06 / 3.73 / 1.90 in the same session. One subject's walled group served alone (MoE 11) costs the same as MoE 8. Prediction (≤ 1.2 at batch ≥ 16; MoE 11 ≈ MoE 8): held. Another GPU job (outside this project) was running, so an idle-machine re-run is queued (`bench3_q.sh`, after plan 4). Consequence: with a fair dispatch, equal inference time is equal steps, so subject experts must win on accuracy at equal steps.

**Where walls lose on real text (12-05, no new runs; `subj/spec_an.py`).** Target tokens split by subject-specificity (max over subjects of p(subject | token id), from training frequencies; 1/8 = used equally by all subjects, 1 = one subject only), walls + shared expert against flat + shared expert:

| Specificity of the target | Stack Exchange share | walls − flat | Languages share | walls − flat |
|---|---|---|---|---|
| 0.125–0.25 (generic) | 63.8% | −0.110 | 41.4% | −0.031 |
| 0.25–0.5 | 30.1% | −0.088 | 34.6% | −0.021 |
| 0.5–0.75 | 4.4% | −0.043 | 10.7% | +0.005 |
| 0.75–0.95 | 1.5% | −0.041 | 6.9% | +0.007 |
| 0.95–1 (one subject) | 0.2% | −0.048 | 6.5% | +0.017 |

- Stack Exchange: walls lose in every bin, most on generic tokens. Only 6% of targets are subject-specific, and walls lose even there (new targets −0.07).
- Languages: walls win only on subject-specific tokens (24% of targets), by +0.005 to +0.017, and lose on generic ones (new targets −0.07).
- **Ceiling for token-conditional walls:** applying walls only to the token classes where they win would add at most about +0.002 on languages and nothing on Stack Exchange (measured on models trained with walls everywhere, so this is indicative, not a bound). On these datasets a natural-text win cannot come from picking which tokens get walls; it would have to come from keeping the walls from splitting shared knowledge, which is what last-layer walls test.

**Plan 17 (12-11 14:55, `subj/plan17_an.py`, `runs/plan17_an.log`): against a plain per-token MoE and walls, GCSR adds a subject best per weight and deletes a subject selectively but weakly.** Same tiny models, 2 seeds, 128 windows per subject. Deleting a subject: plain MoE (6 most-used experts banned) selectivity 1.7× and 1.5×, other subjects +0.14 and +0.20; walls (private group) exactly 0 on others, own +0.115 and +0.109; GCSR 50× and 33×, own +0.003 and +0.004. Adding philosophy (1,500 steps, gain against each model's start): GCSR new module (11.6K weights) +0.440 and +0.379, no forgetting; walls new private group (1.19M) +0.440 and +0.348, no forgetting; plain MoE 6 new experts (1.19M) +0.312 and +0.264, old subjects +0.002 and +0.005; plain whole-model fine-tune +0.825 and +0.793 with old subjects +0.59 and +0.64; plain half replay +0.728 and +0.691 with +0.020 and +0.019. All forgetting and deletion predictions held; the two predictions that bigger additions would beat GCSR's module failed.

**Plan 16 (12-11 13:00, `subj/plan16_an.py`, `runs/plan16_an.log`): on a small GCSR model, a new subject goes best in a new module; a deleted module takes its subject's words with it.** Tiny MoE 88 continued 3,000 steps with the team's GCSR residual (subject label as the router prior, so one module per subject), 2 seeds, 128 windows per subject. Deletion: the own subject rises +0.0032 and +0.0037, others +0.0001, selectivity 50× and 33× (team 60×). By word type the deleted subject loses +0.040 and +0.048 on words it over-uses and gains 0.034 on words it under-uses, so a module both raises its subject's words and lowers other subjects' words. Adding philosophy (never trained), 1,500 steps, rest frozen: a new 11.6K-weight module gains +0.440 and +0.379 with zero change on the 8 old subjects; editing biology's module, same size, gains +0.410 and +0.351, and biology gets worse by +0.28 and +0.34; the 128-weight label row alone gains +0.375 and +0.308; half replay of the whole model gains +0.795 and +0.740, and every old subject gets worse by +0.03. All 16b predictions held; the own-rise band (+0.005 to +0.05) failed on the small side.

**Plan 15c (12-11 11:15, `subj/plan15c_an.py`, `runs/plan15c_an.log`): the equal-disk tie between MoE-8 copies and MoE 88 is a trade.** On words a subject over-uses the copies win +0.24 and +0.26 (Stack Exchange) and +0.12 and +0.14 (Wikipedia), 8 of 8 every time. They lose −0.02 on shared words and −0.54 to −0.60 on words the subject under-uses. The three cancel to the tie.

**Plan 14 on three seeds (12-11 14:00, `subj/conflict_rep_an.py`, `runs/plan14_an.log`): the conflict-data win is the second expert pass.** Walls + shared expert against a per-token MoE with 33 experts and top-2 routing (19,026,944 weights against 19,026,432; two expert passes each), CONFLICT=3796, full width, 2 layers, 9,000 steps, told the subject, same 1,024 windows. Seed 0: walls 3.8332, top-2 3.8497, +0.017 ± 0.002 (8 of 8; new +0.023, repeated +0.005). Seed 1: walls 3.8602, top-2 3.8589, −0.001 ± 0.002 (5 of 8; new +0.018, repeated −0.028). Registered 12-10 20:06: walls beat top-2 on every seed, mean +0.015 to +0.05; any seed below zero means the +0.046 came from the second pass. Seed 1 is below zero, so the verdict is set. Seed 2 (14:00): walls 3.8220, top-2 3.8328, +0.011 ± 0.002 (6 of 8). Three seeds: +0.009, p = 0.24, 19 of 24 subjects; against the plain per-token MoE walls win +0.046 (p = 0.020), so about four fifths of that win (+0.037) is the second expert pass. Top-2 beats the plain per-token MoE by +0.022 and +0.041 (predicted 0 to +0.03). The top-2 runs use `BUCKET=1` (fixed expert shapes) to stay under 10 GB; the arithmetic is unchanged (`subj/test_top2.py`).

**Plan 13 result (12-10 22:42, `subj/plan13_an.py`, `runs/plan13_an.log`): the equal-disk tie holds on Wikipedia; prediction failed.** MoE 88 on Wikipedia (30,000 + 60,000 steps, told the language) against the plan 9 and plan 12 language copies of MoE 8, 18.0M against 18.3M weights on disk, same 1,024 windows, paired. Seed 0: MoE 8 generalist 3.3407, MoE 88 3.0506, copies 3.0590; copies vs MoE 88 −0.008 ± 0.006 (2 of 8), MoE 88 vs MoE 8 +0.290. Seed 1: 3.3392, 3.0662, 3.0470; copies vs MoE 88 +0.019 ± 0.006 (7 of 8), MoE 88 vs MoE 8 +0.273. Predicted +0.02 to +0.10 per seed for the copies (bet +0.07; distinctiveness line +0.093) and +0.18 to +0.27 for MoE 88 over MoE 8; the first failed and MoE 88 came in above its band. Languages at +0.03 or more: 1 and 3 of 8. Swedish +0.041 and +0.051 on both seeds; without it −0.015 and +0.015; Spanish −0.049 and −0.018. MoE 88's second layer stayed unbalanced (22 and 17 of 88 experts under a tenth of their fair share at the end), so a better-balanced rival would only widen its side of the tie.

**The equal-disk tie is a pattern, not a wash (12-10 17:34, `subj/distinct_an.py`, `runs/distinct_an.log`; existing scores, not registered).** Distinctiveness of a subject = KL divergence of its word frequencies from the average over the 8 subjects (nats). Gap = MoE 88 loss − MoE-8 copy loss on that subject, both told the subject; seed 0, then seed 1.

| Subject | Distinctiveness | Copy vs MoE 88, windows | Copy vs MoE 88, documents |
|---|---|---|---|
| Cooking | 0.277 | +0.014, +0.015 | +0.021, +0.029 |
| Math | 0.256 | +0.027, +0.032 | −0.014, +0.003 |
| History | 0.235 | −0.005, +0.021 | −0.013, −0.003 |
| Law | 0.231 | −0.009, +0.000 | +0.015, +0.017 |
| Computer science | 0.164 | −0.026, +0.002 | −0.030, −0.019 |
| Physics | 0.151 | −0.032, −0.034 | −0.055, −0.034 |
| Chemistry | 0.147 | −0.029, −0.029 | −0.080, −0.066 |
| Biology | 0.136 | −0.023, −0.001 | −0.052, −0.045 |

- Distinctiveness predicts the gap: r = 0.87 on windows and 0.90 on documents (8 subjects, 2-seed means). The copies win above about 0.21–0.24 and lose below.
- The pattern is the same on both seeds: the per-subject gaps correlate at 0.85 (windows) and 0.99 (documents).
- Cooking wins on both protocols and both seeds. Physics, chemistry and biology lose on both. Those three share vocabulary with one another.
- Leave-one-out error of the line: 0.014 (windows) and 0.018 (documents), against a spread of 0.021 and 0.034.
- Wikipedia's languages sit at 0.41–0.65 (mean 0.49). The windows line gives +0.093 there, an equal-disk win. Plan 13 tests it; this number was written at 17:34, before plan 13 produced any result.

**Commit when confident (12-10 07:25, `subj/softdoc_adapt.py`, `runs/softdoc_adapt.log`): helps when compute is tight, not at 35%.** Each document commits at the first token where one model holds weight τ, or at n_max; settings picked on even documents under the fixed blend's compute at n 16 and n 32. Registered 12-10 07:16: ≥ 97% at the n 32 budget in all four tiny cases; ≥ 85% on Wikipedia at the n 16 budget; falsifier under 2 points better than the fixed blend everywhere.

| Data, seed | Budget | Fixed: kept | Confident: kept | Confident: compute | τ, n_max | Wrong picks, fixed / confident |
|---|---|---|---|---|---|---|
| Stack Exchange, 0 | n 16 | 71.7% | 78.9% | 18% | 0.995, 64 | 6.4% / 8.0% |
| Stack Exchange, 1 | n 16 | 78.3% | 91.3% | 18% | 0.95, 32 | 5.9% / 7.0% |
| Wikipedia, 0 | n 16 | 34.7% | 81.0% | 18% | 0.999, 32 | 3.7% / 2.3% |
| Wikipedia, 1 | n 16 | 58.2% | 70.4% | 17% | 0.999, 32 | 2.3% / 3.3% |
| Stack Exchange, 0 | n 32 | 96.6% | 94.4% | 34% | 0.9999, 64 | 5.5% / 5.1% |
| Stack Exchange, 1 | n 32 | 93.2% | 101.5% | 35% | 0.9999, 128 | 6.2% / 4.7% |
| Wikipedia, 0 | n 32 | 93.1% | 94.6% | 33% | 0.999, 64 | 0.2% / 1.0% |
| Wikipedia, 1 | n 32 | 94.1% | 94.9% | 26% | 0.995, 128 | 0.2% / 1.0% |

- At the n 32 budget: 94–102%, against ≥ 97% predicted in all four cases. Failed; three of four fall below 97%. Against the fixed blend: −2.2 to +8.3 points.
- At the n 16 budget on Wikipedia: 81% and 70%, against ≥ 85%. Failed. Against the fixed blend: +46 and +12 points.
- Not falsified: the confident commit beats the fixed blend by 7 to 46 points at the n 16 budget in all four cases.
- Confidence is miscalibrated. A model holding 99.9% of the weight is still wrong on 1–3% of articles. A likely cause: losses on nearby tokens move together, so the blend counts the same evidence several times.

**Wikipedia per document (12-10 06:45, `subj/wdoc_score.sh`, `subj/softdoc_an.py p9w | p12w`, `runs/wdoc_an.log`): told gains hold on whole articles; the blend needs 32 tokens, not 16.** The first 128 validation articles per language scored whole (`DATADIR=data_wiki mk_docs.py 128`), plans 9 and 12. Registered 12-10 06:32: told +0.24 to +0.30 (8/8, both seeds), blend 95–102% at n 32 and ≥ 90% at n 16, wrong picks < 1%; falsifiers told below +0.15, blend below 80% at n 32.

| n | Kept | Blend vs generalist told | Extra compute | Wrong picks |
|---|---|---|---|---|
| 8 | 5%, 15% | +0.015, +0.048 (6 of 8) | 9% | 2.5%, 2.0% |
| 16 | 35%, 58% | +0.104 (6 of 8), +0.186 (8 of 8) | 18% | 3.7%, 2.3% |
| 32 | 93%, 94% | +0.279, +0.300 (8 of 8) | 36% | 0.2%, 0.2% |
| 64 | 99%, 99% | +0.298, +0.314 (8 of 8) | 71% | 0, 0 |

- Told on all 1,024 articles: +0.288 and +0.310 (8 of 8 each), above the window gains (+0.282, +0.292). Seed 1 is 0.010 above the band.
- n 32: kept 93% and 94%, wrong picks 0.2%. Below the band, not falsified.
- n 16: kept 35% and 58%. Failed. A wrong language costs 3.4 nats per token, 11 to 12 times the gain, so 2–4% wrong picks undo most of it. Openings tell languages apart less: in an article's first 8 tokens a wrong language costs 2.7 nats, against 4.4 just after.
- The guessed language costs the generalist 0.010 per token (right on 98% of tokens).

**Plan 12 result (12-10 06:30, `subj/plan12_an.py`, `runs/plan12_an.log`): Wikipedia clears the bar on two seeds, +0.292.** Plan 9 repeated on seed 1 (`DATADIR=data_wiki`): a new 30,000-step MoE 8 base, the generalist +60,000 mixed steps, 8 language copies at 7,500 own-language steps, lr 1e-3. Same validation windows. Registered 12-10 02:15: +0.25 to +0.31 on 8 of 8 (falsifier below +0.10 or fewer than 7 of 8).

| Language | Generalist | Copy | Gain, seed 1 | Gain, seed 0 | Mean |
|---|---|---|---|---|---|
| English | 3.735 | 3.428 | +0.307 | +0.293 | +0.300 |
| French | 3.340 | 3.040 | +0.299 | +0.293 | +0.296 |
| Spanish | 3.338 | 3.086 | +0.252 | +0.236 | +0.244 |
| German | 3.616 | 3.260 | +0.356 | +0.329 | +0.342 |
| Italian | 3.594 | 3.302 | +0.292 | +0.276 | +0.284 |
| Portuguese | 3.546 | 3.291 | +0.256 | +0.254 | +0.255 |
| Dutch | 3.615 | 3.297 | +0.318 | +0.322 | +0.320 |
| Swedish | 1.929 | 1.672 | +0.257 | +0.251 | +0.254 |
| Mean | 3.339 | 3.047 | +0.292 ± 0.007 | +0.282 ± 0.008 | +0.287 |

- Held. Every language gains at least +0.25 on seed 1, and no language moves more than 0.027 between seeds.
- New targets +0.362, repeated +0.158 (seed 0: +0.357, +0.128).
- Every Claim A row now has two seeds.

**Blend once per document (12-10 02:00, `subj/mk_docs.py`, `subj/doc_score.sh`, `subj/softdoc_an.py`, `runs/softdoc_an.log`): the share kept holds; the label-free win over MoE 88 was a window artifact.** Earlier blend results restarted in every validation window but counted compute once per document. Here the first 128 validation documents of each subject are scored whole, cut into consecutive chunks of the model's context (`EVALX` in `subj_moe.py`). The blend runs over a document's first n tokens, then the most likely model serves the rest; extra compute is exact. Settings picked on even documents, reported on odd. Registered 12-10 01:25: keeps 80–100% at n 64 (tiny) and n 128 (full width), below 60% falsifies; tiny vs MoE 88 guessed at n 64 +0.02 to +0.05.
1,024 documents, mean length 657 tokens, 512 reported. Told gains on documents: tiny +0.124 and +0.137, full width +0.069 and +0.071, close to the window values.

| Model | Seed | n | Kept | Vs generalist told | Vs generalist guessed | Vs MoE 88 told | Vs MoE 88 guessed | Extra compute | Wrong picks |
|---|---|---|---|---|---|---|---|---|---|
| Tiny | 0 | 32 | 96.6% | +0.120 (8/8) | +0.133 (8/8) | −0.028 (0/8) | −0.011 (4/8) | 39% | 5.5% |
| Tiny | 1 | 32 | 93.2% | +0.127 (8/8) | +0.141 (8/8) | −0.020 (3/8) | −0.003 (4/8) | 39% | 6.2% |
| Tiny | 0 | 64 | 99.2% | +0.123 (8/8) | +0.136 (8/8) | −0.024 (1/8) | −0.007 (5/8) | 78% | 3.9% |
| Tiny | 1 | 64 | 101.0% | +0.138 (8/8) | +0.152 (8/8) | −0.010 (3/8) | +0.008 (5/8) | 78% | 5.1% |
| Full width | 0 | 32 | 82.6% | +0.057 (8/8) | +0.077 (8/8) | | | 39% | 8.2% |
| Full width | 1 | 32 | 80.8% | +0.057 (8/8) | +0.078 (8/8) | | | 39% | 7.6% |
| Full width | 0 | 128 | 99.1% | +0.069 (8/8) | +0.089 (8/8) | | | 156% | 3.8% |
| Full width | 1 | 128 | 94.2% | +0.066 (8/8) | +0.087 (8/8) | | | 156% | 3.0% |

- Kept at the registered n: 99.2% and 101.0% (tiny), 99.1% and 94.2% (full width). Three of four in the 80–100% band; tiny seed 1 is 1 point above it. Not falsified.
- At n 32 (39% more compute) the label-free blend beats the generalist told the subject, 8 of 8, both widths, both seeds.
- Vs MoE 88 with a guessed label at n 64: −0.007 and +0.008 (5 of 8). Registered +0.02 to +0.05: failed. The window-level win (+0.038, +0.050) came from the protocol. Restarting the guess every window cost MoE 88 0.050 and 0.047; on whole documents the guess costs it 0.017 and 0.018 (right on 84% of tokens, against 79% on windows).
- On documents MoE 88 told beats the told MoE-8 copies by 0.023 and 0.011 (windows: −0.008 and +0.007).
- On all 1,024 documents, told: MoE-8 copies beat MoE 8 by +0.119 and +0.129 (tiny) and +0.065 and +0.067 (full width), MoE-88 copies beat MoE 88 by +0.075 and +0.083 (windows +0.085 and +0.096), 8 of 8 each; MoE 88 beats the MoE-8 copies by 0.026 and 0.014 (copies win 2 and 3 of 8). Claim A holds per document; the equal-disk tie leans to MoE 88.

**Plan 11 result (12-10 01:19, `subj/plan11_an.py`, `subj/softlf_p11_an.py`, `runs/plan11_an.log`, `runs/softlf_p11_an.log`): full width clears the bar on two seeds.** Plan 10 repeated on seed 1: a new 45,000-step base, the generalist +16,000 mixed steps at lr 3e-4, full copies at 2,000 own-subject steps. Same validation windows. Registered 12-09 18:20: copies +0.05 to +0.09 on ≥ 7 of 8 (falsifier below +0.03); seed-1 blend keeps 75–100% (falsifier below 60%).

| Seed | Generalist | Full copies | Gain | Subjects | New targets | Repeated targets |
|---|---|---|---|---|---|---|
| 0 | 3.126 | 3.057 | +0.069 ± 0.004 | 8 of 8 | +0.094 | +0.038 |
| 1 | 3.114 | 3.043 | +0.071 ± 0.003 | 8 of 8 | +0.091 | +0.047 |

- Both held. The 2-seed mean is +0.070; the seeds differ by 0.002.
- The seed-1 blend keeps 91.4% at n 128 (8 of 8, wrong picks 2.5%) and 73% at n 64. It beats the generalist told the subject by +0.068 at n 128 (8 of 8) and +0.054 at n 64 (7 of 8). The full-width blend table below now carries both seeds.

**Full-width blend (12-09 18:02, `subj/softlf_p10_an.py`, `runs/softlf_p10_an.log`): keeps 97% at n 128, beats the told generalist by +0.071.** The blend of the soft label-free note below, on plan 10's 8 full copies (each fed its own label) and its lr 3e-4 generalist (fed the unigram-guessed label, right on 79% of positions). Windows of 256 tokens; settings picked on even windows, reported on odd ones. Told gain 0.0735 (generalist 3.144, copies 3.071); generalist with a guessed label 3.183. Registered 12-09 16:25: keeps 75–100% at the picked n, ≥ 7 of 8; below 60% falsifies.

| Tokens blended (n) | Hard chooser | Blend | Blend vs generalist told the subject | Blend vs generalist, guessed label | Extra compute per document |
|---|---|---|---|---|---|
| 32 | 8%, 10% | 40%, 39% | +0.029, +0.029 (8 of 8) | +0.068, +0.067 (8 of 8) | 40% |
| 64 | 11%, 16% | 70%, 73% | +0.051, +0.054 (8 and 7 of 8) | +0.090, +0.092 (8 of 8) | 80% |
| 128 | 2%, −4% | 97%, 91% | +0.071, +0.068 (8 of 8) | +0.110, +0.106 (8 of 8) | 161% |

- Held: the picked n is 128, keeping 97.2% (8 of 8) with 2.1% wrong picks. Blending to the end keeps 105%.
- Identifying the subject takes twice the tokens of the tiny model: 70% at n 64 (tiny 97%).
- Label-free copies beat the generalist told the subject at n 64 and above, on 8 of 8.
- Seed 0 only.

**Plan 10 result (12-09 17:56, `subj/plan10_an.py`, `runs/plan10_an.log`): Claim A holds at full width, +0.069 on 8 of 8.** Full width MoE 8 (width 256, context 256, batch 24, 5.91M weights), seed 0. The base trains 45,000 mixed steps (3.167). The generalist trains 16,000 more mixed steps: 3.148 at lr 1e-3, 3.126 at 3e-4. Each subject copy trains 2,000 own-subject steps at lr 1e-3; trunk copies train only the word table and attention (1.71M weights, `TRAINONLY=trunk`).

| Arm | Loss | Gain over generalist (3e-4) | Subjects | New targets | Repeated targets | Registered |
|---|---|---|---|---|---|---|
| Full copies | 3.057 | +0.069 ± 0.004 | 8 of 8 | +0.094 | +0.038 | +0.04 to +0.10 |
| Trunk copies | 3.091 | +0.035 ± 0.003 | 8 of 8 | +0.049 | +0.017 | 48–78% of full |

- Both predictions held. The trunk keeps 50% of the full copies' gain (63% on the tiny model).
- The gain is half the tiny model's (+0.139) on a generalist 0.43 nats stronger, the direction the gain law gives.
- The trunk is worth 1.7 times the full copy per private weight.
- Seed 0 only.

**Soft label-free choice (12-09 16:10, `subj/softlf_an.py`, `runs/softlf_an.log`): blending the copies keeps 97% of the told gain, not 27%.** Prompted by the team's full history (12-07): a router reading recent text kept 75% of its oracle gain, off-subject specialists helped when blended, a generic fallback helped. No training. From the saved per-token losses, each of the 8 MoE-8 copies (fed its own label) and the MoE 8 generalist (guessed label) gets weight ∝ prior × exp(−β × its loss on the window so far). The blend's loss is exact: −log Σ w·p(actual token). Same cost as the hard chooser: all 9 models on the first n tokens, then commit to the most likely one. β, the generalist's prior and n picked on even windows, reported on odd ones. Registered before running: same cost keeps 30–45% (falsifier below 30%); blending to the end 60–90%.

Each cell gives seed 0, then seed 1; percentages are the share of the told gain kept.

| Tokens blended (n) | Hard chooser | Blend | Blend vs MoE 8, guessed label | Blend vs MoE 88, guessed label | Extra compute per document |
|---|---|---|---|---|---|
| 32 | 27%, 27% | 74%, 65% | +0.142, +0.139 (8 of 8) | +0.006, +0.002 (3 of 8) | 40% |
| 64 | 17%, 19% | 97%, 97% | +0.175, +0.187 (8 of 8) | +0.038, +0.050 (7 of 8) | 80% |

- Above the band on both seeds; not falsified. Blending to the end keeps 112% and 109%: nine models beat the told copy.
- Picked setting: β 0.5, generalist prior 0.11 (uniform), n 64. Wrong commits 5.5% and 4.9%; the generalist is kept for 12% of windows.
- The chooser lost its gain in the first tokens, where it served the guessed-label generalist: the told copies lead that model by 0.25 in tokens 0–31 and by 0.15 from token 64 on. The blend gains +0.22 there.
- The Phase 22 shelves showed the same: Bayes averaging kept 95–98% of the oracle gain, commit rules 84–87%. I did not carry it over to the copies.
- Windows are 128 tokens, so a commit at token 64 is checked on the next 64 tokens only. Over a 638-token document the choice would hold for about 570 more.

**Plan 9 result (12-09 07:30, `subj/plan9w_an.py`, `runs/plan9_an.log`): language experts beat the generalist by +0.282 on Wikipedia, 8 of 8.** The MoE 8 recipe of plan 6 on Wikipedia in eight languages (`DATADIR=data_wiki`): a 30,000-step base, then the generalist +60,000 mixed steps against 8 copies of 7,500 own-language steps each. Both are told the language. Equal steps, time per token and loaded weights; seed 0. Registered before running: +0.10 to +0.30, bet +0.20, falsifier below +0.08.

| Language | Generalist | Expert | Gain |
|---|---|---|---|
| English | 3.722 | 3.429 | +0.293 |
| French | 3.344 | 3.051 | +0.293 |
| Spanish | 3.336 | 3.101 | +0.236 |
| German | 3.601 | 3.272 | +0.329 |
| Italian | 3.601 | 3.325 | +0.276 |
| Portuguese | 3.561 | 3.307 | +0.254 |
| Dutch | 3.619 | 3.297 | +0.322 |
| Swedish | 1.941 | 1.690 | +0.251 |
| Mean | 3.341 | 3.059 | +0.282 ± 0.008 |

- Held, near the top of the band. The gain is twice Stack Exchange's on the same base (+0.139), as expected when the groups share less.
- New targets +0.357, repeated +0.128: most of the gain is in words not yet seen in the window.
- Claim A now holds on two datasets. The equal-disk rival (MoE 88) was not run on Wikipedia.

**Plan 8 result and label-free seed 1 (12-09 00:05, `subj/plan8_an.py`, `runs/plan8_an.log`, `runs/lf_s1.log`): the word table carries the subject gain; plan 10 uses the trunk.** From each 90,000-step generalist, one part per subject trains 2,500 own-subject steps (lr 1e-3) with everything else frozen and shared. The rival is the generalist +20,000 mixed steps at its better learning rate (3e-4). Equal steps, time per token and loaded weights; seed 0.

| Part | Private weights per subject | MoE 8 gain | Share of full copy | Registered (MoE 8) | MoE 88 gain | Registered (MoE 88) |
|---|---|---|---|---|---|---|
| Attention | 0.13M | −0.008 (0/8) | −8% | 0 to +0.03 | −0.023 (0/8) | under +0.02 |
| Word table | 0.52M | +0.048 (8/8) | 47% | +0.04 to +0.09 | +0.011 (7/8) | +0.02 to +0.05 |
| Trunk | 0.71M | +0.065 (8/8) | 63% | +0.05 to +0.10 | +0.024 (8/8) | +0.02 to +0.06 |
| Experts | 1.57M | +0.059 (8/8) | 58% | +0.02 to +0.06 | | |
| Full copy | 2.28M | +0.102 (8/8) | 100% | +0.08 to +0.14 | | |

- Four of five MoE 8 bands held; attention fell below its band. The falsifier (MoE 8 trunk below +0.03) did not trigger.
- Per private weight the word table and the trunk are worth about 0.09 per million, the experts and the full copy 0.04. Phase 19 found the same ordering on a frozen base (word table 78% of the gain at 58% of the weights).
- Attention alone hurts on both models, but adds 0.017 on top of the word table.
- Phase 19's 0.4-power law gives the trunk's share exactly (63%) and overstates the experts' (86%).
- The plan 10 gate picked the trunk (`runs/plan10_gate.log`).

Label-free chooser, seed 1 (no training): the setting picked on even windows is 32 tokens, δ 0.05. On odd windows it keeps 27.3% of the told gain with 8.4% wrong picks; the prediction (≥ 50%, < 3%) fails again. Like for like it leads the MoE 8 generalist by +0.082 ± 0.009 (8/8); 2-seed mean +0.080. Against the told generalist +0.041 (6/8); against MoE 88 with a guessed label −0.054 (0/8).

**The team's final record (read 12-08, `~/Downloads/GCSR_SEM_K10_RESEARCH_PAPER_DOSSIER.md`): at equal total weights subject structure is worth about zero at 104M too. My wins sit in a regime the team did not test.** Their last design (GCSR-SEM-K10, finished 12-04) trains low-rank subject residuals jointly with a 104.8M top-4 MoE on five arXiv subjects. Each layer gets a generic correction plus subject deviations centred to sum to zero. Label-free clusters seed the roles and a router-only KL keeps them; deployment uses no label. 3 seeds, 245M tokens. It extends the frozen-base specialists compared in Phase 22.

| | Team (104M, arXiv) | Mine (tiny, Stack Exchange) |
|---|---|---|
| Best subject design vs strongest per-token rival, equal total weights | +0.0004 to +0.0015 (across-seed intervals include 0) | −0.005 (MoE-8 copies vs MoE 88, 2 seeds) |
| Subject structure vs a control without it | +0.0053 vs shuffled clusters (3 of 3 seeds) | wrong-subject expert costs 0.5–1.6 |
| Generic path plus subject parts | semantic gain 0.0053, centring cost 0.0049 | walls + shared expert −0.099 on real text, +0.073 on constructed conflict |
| Small private part on a large model | 1.1% of weights, about +0.005 | MoE 88 trunk (4%), +0.024 |
| Training tokens per stored weight | 2.3 | 81 (MoE 8), 10 (MoE 88) |
| Effect against seed spread | 0.005 against 0.004–0.009 | 0.09–0.14 against about 0.01 |

- Same conclusion at two scales and on two corpora: subject specialists are real, but per stored weight they are worth what token routing is worth. This backs dropping claim B.
- Every team arm stores and serves the same 104.8M weights. My wins hold time per token and loaded weights equal and let the disk grow eight-fold. Their design cannot show these wins, and the two results do not conflict.
- Their model has room to spare at 2.3 tokens per weight. My gain rose from 0.05 to 0.21 as the generalist ran out of room. Their null result is what that predicts.
- Their specialists differ by thousandths of a nat, so routing errors cost little; a paper-level oracle did worse than their learned router. Mine differ by 0.5–1.6, so the subject is easy to spot but a wrong pick is expensive: the chooser keeps 27%.
- Their specialisation is strongest at positions 0–31. My label-free shelves lose most at tokens 0–7, and the chooser needs 32 tokens.
- Their parameter-matched token baseline (a wider shared expert) lost to the plain model, and matched arithmetic still ran 12% slower. My bars stay the better-lr generalist and the carved rival, with measured time reported.

**Plan 9 gate (12-08 19:44, `subj/plan9_gate.py`, `runs/plan9_gate.log`): failed. A subject-level trunk on MoE 88 is real but small; claim B is dropped and plan 9 runs the Wikipedia branch.** From the 90,000-step MoE 88 generalist, one part per subject trains 2,500 own-subject steps with everything else frozen and shared; the rival is the generalist +20,000 mixed steps at its better learning rate (3e-4). Equal steps, time per token and loaded weights.

| MoE 88 part | Private weights per subject | Gain | Subjects | New | Repeated | Registered |
|---|---|---|---|---|---|---|
| Trunk (word table + attention) | 0.71M | +0.024 ± 0.004 | 8/8 | +0.025 | +0.027 | +0.02 to +0.06 |
| Word table | 0.52M | +0.011 ± 0.004 | 7/8 | +0.005 | +0.029 | +0.02 to +0.05 |

- The gate needed +0.03 on 7 of 8. The trunk sits at the low end of its band; the word table misses its band.
- Claim B (equal disk) needed the part to beat a grown per-token rival by 0.03; the part does not reach 0.03 even over the plain generalist, so the rival runs are skipped.
- A full private copy of MoE 88 gains +0.090 (plan 7). On the large per-token MoE the subject gain needs the private experts too.
- The queue crashed when the gate added the Wikipedia jobs (a new job had no entry in the running-process table); fixed and restarted at 19:46 with no work lost.

**Plan 7 result (12-08 15:52, `subj/plan7_an.py`, `runs/plan7_an.log`): the subject step stacks on MoE 88. Prediction held, at the gain law's value.** Each subject's copy of the 30,000-step MoE 88 trains 7,500 own-subject steps; the generalist trains 60,000 more mixed steps. Equal time per token, loaded weights and total steps (90,000).

| MoE-88 subject copies vs | Seed 0 | Seed 1 | 2-seed mean | Registered |
|---|---|---|---|---|
| MoE 88 generalist | +0.085 ± 0.005 (8/8) | +0.096 ± 0.006 (8/8) | +0.090 | +0.03 to +0.12, bet +0.07; falsifier below +0.02 |
| new targets | +0.113 | +0.116 | | |
| repeated targets | +0.031 | +0.059 | | |
| MoE-8 subject experts (8× less loaded) | +0.095 (8/8) | +0.095 (8/8) | +0.095 | none |

Losses: MoE-88 copies 3.328 / 3.321, MoE 88 3.413 / 3.417, MoE-8 copies 3.423 / 3.416.

- Claim A clears the bar on the strongest per-token MoE I can train.
- The gain law fitted to the dense (+0.208) and MoE 8 (+0.139) results gave +0.087; the outcome is +0.090. The subject step shrinks as the base grows but does not vanish.
- Most of the gain is on new targets (+0.115): it is knowledge, not copying.
- The price is disk: 8 copies of MoE 88 (144M stored). The equal-disk rival, MoE 704, was dropped (over 20 hours).

**Plan 6 result (12-08 09:21, `subj/seed1_an.py`, `runs/seed1_an.log`): all three real-text claims repeat on seed 1, each inside its registered band.**

| MoE-8 subject experts vs | Held equal | Seed 0 | Seed 1 | Registered for seed 1 | 2-seed mean |
|---|---|---|---|---|---|
| (c) MoE 8 generalist | memory, time, steps | +0.136 (8/8) | +0.141 (8/8) | +0.10 to +0.17 | +0.139 |
| (b) MoE 88 carved + retrained | memory, time, steps | +0.027 (8/8) | +0.027 (8/8) | +0.01 to +0.05 | +0.027 |
| (a) MoE 88 generalist | disk, time, steps | −0.010 (2/8) | +0.001 (5/8) | within ±0.03 (bet −0.01) | −0.005 |

Seed-1 losses: subject experts 3.416, MoE 88 3.417, carved 3.443, MoE 8 3.558 (seed 0: 3.423, 3.413, 3.450, 3.559).

- Claim A clears the `plan.md` bar (+0.03, 7 of 8, 2 seeds) against the MoE 8 generalist.
- Against MoE 88 carved per subject and retrained, the subject experts win all 16 subject–seed pairs (about ten standard errors each seed), by 0.027, just under the 0.03 margin.
- Equal disk stays a tie. Plans 7 and 8 target it.
- Plan 6 finished 5 h after the 04:30 estimate: the machine slept for parts of the night (lid closed), which cut the overnight step rate to about half.

**Queue change (12-07 16:27): `subj/runq.py` replaces `plan6c_q.sh` to `plan10_q.sh`**, same commands, recipes and registered predictions. Five runs at once used about 19 GB (cap 10 GB: the MoE-88 base alone 5.6 GB) and the machine was compressing 8.5 GB; aggregate speed was no better than two runs at once (12-07 14:00–15:20: MoE 8 3.9 + MoE 88 4.5 steps/s with two; 3.8 + 2.8 with four). The queue runs two at a time (`runs/slots`), plan 6 → 7 → 8 → 9 → 10 by priority, skips finished work, waits for runs already going, retries a run that leaves no output with more GPU memory, decides the gates when their inputs exist. Log `runs/queue.log`. Plan 8's MoE-8 generalist (4,000 of 20,000 steps) was stopped and will rerun. First named `queue.py`, which shadowed Python's standard `queue` module inside the runs it launched (one scoring run hung running a second copy of the queue); renamed 17:02, and the hung run was stopped and redone. From 19:01 it also runs on battery (it had paused runs on battery from 17:05 to 19:01; `runs/battery` = `pause` restores that).

**Label-free choice, seed 0 (12-07 16:25, `subj/lf_an.py`, `runs/lf_s0.log`): prediction failed; the experts still win with nobody told the subject.** Settings picked on even windows (try all 8 experts on 32 tokens, commit if the best beats the generalist at all), reported on the 512 odd windows: 3.545. It keeps 27% of the told-the-subject gain (predicted ≥ 50%), with 9.8% wrong picks (predicted < 3%). Like for like: ahead of the MoE 8 generalist fed a guessed label (3.622) by **+0.078 ± 0.008 on 8 of 8**, and of the generalist told the subject (3.583) by +0.038 (6/8); behind MoE 88 fed a guessed label (3.486) by 0.059 (1/8), which has 8 times the loaded weights. A wrong expert costs far more than a wrong label (0.5–1.6 against 0.04), so committing after 8 tokens is worse than the generalist at every threshold. Cost: all 8 experts on the first 32 tokens of each document.

**Claim C from existing runs (12-07 16:30, `subj/claimC.py`, `runs/claimC.log`; Phase 15 data, no new runs): a new subject is best served by keeping the old model and adding a copy.** A ninth subject (music) arrives after 10,000 steps on eight. Keep-and-add (the old 88-expert model untouched for old subjects, a copy trained 1,500 steps on music for music) against the best single model that keeps the old subjects (half replay, same 1,500 steps): old subjects +0.036 / +0.040, music +0.109 / +0.094 (seeds 0 / 1); the same for mixed walls (+0.036 / +0.039, +0.104 / +0.099). Training only the new experts keeps old subjects within 0.007 but loses 0.74 on music. Price: twice the disk; time per token and loaded weights unchanged. 32 windows per subject, not paired per window.

**Queued 12-07 16:30: stages 2 and 3 of `plan.md`.** `plan9_q.sh` (after plans 6 and 8): label-free chooser on seed 1, then a gate from plan 8 (MoE 88 trunk or word table ≥ +0.03 on ≥ 7 of 8). Gate passes: the part on seed 1, against per-token MoEs with the same stored weights (MoE 113 for trunks, 107 for word tables), grown from the 90,000-step MoE 88 and trained 20,000 steps (both seeds), and from scratch for 110,000 steps (seed 0). Written before running: each rival beats the generalist given the same steps by under 0.015; claim B lands if the part leads every rival by ≥ 0.03 on ≥ 7 of 8. Gate fails: the MoE-8 recipe on Wikipedia in 8 languages; written before running: language experts ahead by +0.10 to +0.30, falsifier below +0.08. `plan10_q.sh` (after plans 6 and 7): full width (2 layers, d 256, context 256), MoE 8, 45,000-step base, then 16,000 steps for the generalist (lr 1e-3 and 3e-4), full copies (2,000 own-subject steps each) and plan 8's best MoE-8 part. Written before running: full copies +0.04 to +0.10, falsifier below +0.03; the part keeps the same share of the copies' gain as on the tiny model, within 15 points. Label-free chooser (`lf_score.sh`, `lf_an.py`): nobody is told the subject; each expert is fed its own label, the generalists a label guessed from the text so far; try all 8 experts on the first n tokens, commit to the best if it beats the generalist by more than δ, n and δ picked on even windows, reported on odd ones. Written before running: keeps ≥ 50% of the told-the-subject gain with < 3% wrong picks. The idle timing re-run (`bench3_q.sh`) was stopped (dropped in `plan.md`).

**Queued 12-07 15:50: plan 8, which part should be subject-level** (`plan8_q.sh`, `plan8_an.py`; stage 1 of `plan.md`; the MoE-8 chain runs now, the MoE-88 chain after plan 7). Phase 19 found that the first subject-specific weights are worth the most (0.5% of the weights kept 12% of the full copy's gain, the word table 78%), but it froze the shared weights 3,000 steps behind the rival, which cost every small part 0.06. Phase 13 found that per-token experts stop paying (512 experts no better than 64). Together they leave one equal-disk design untested: a small subject-level part on a large per-token MoE. Here each part is trained per subject for 2,500 own-subject steps from the 90,000-step generalists (seed 0), all else frozen and shared, against the same generalist given 20,000 more mixed steps (lr 1e-3 and 3e-4, its better one). Equal: steps, arithmetic per token, loaded weights. Parts and stored weights added per subject: attention 0.13M, word table 0.52M, trunk (everything outside the experts; new preset `TRAINONLY=trunk`) 0.71M, experts 1.57M and full copy 2.28M (MoE 8 only). Written before running: MoE 8 full +0.08 to +0.14, trunk +0.05 to +0.10, word table +0.04 to +0.09, experts +0.02 to +0.06, attention 0 to +0.03; MoE 88 trunk +0.02 to +0.06, word table +0.02 to +0.05, attention under +0.02. Falsifier: MoE 8 trunk below +0.03, i.e. the gain needs private experts. Gate for the equal-disk test (stage 2): MoE 88 trunk or word table at +0.03 or more on at least 7 of 8 subjects.

**Queued 12-07 15:30: plan 7, the subject step on top of MoE 88** (`plan7_q.sh`, `plan7_an.py`; runs alongside plan 6, seed 0 now, seed 1 from plan 6's MoE-88 base). The one real-text win so far is (c): at equal steps, arithmetic per token and resident memory, MoE-8 subject experts beat the MoE 8 generalist by 0.136. The obvious objection is that MoE 8 is a weak rival: MoE 88 does the same arithmetic per token and runs at 1.00–1.07× the time, and it ties the MoE-8 experts. Rechecked split of that tie (seed 0): new targets +0.014, repeated −0.055 (MoE 88 copies better; the MoE 8 generalist copies 0.10 worse than MoE 88). This plan applies the subject step to MoE 88 itself: 8 MoE-88 subject experts, 7,500 own-subject steps each from the 30,000-step MoE 88, against the MoE 88 generalist given the same 60,000 steps. Equal: steps, arithmetic per token, resident memory, information. Not equal: stored weights (8×, on disk). Written before running: subject experts ahead by +0.03 to +0.12 (bet +0.07), on at least 6 of 8 subjects on both seeds. Basis: the subject gain shrinks as the base grows (dense +0.208, MoE 8 +0.136); scaling by the same sub-additivity (0.141 / 0.213) gives about +0.09, and overfitting one subject with 18M weights may cut it. Falsifier: 2-seed mean below +0.02, i.e. the subject step does not stack on a large per-token MoE and the MoE-8 win is a small-model effect. *Added 12-07 15:50, before any plan 7 result: the band was written without the short-training evidence of Phases 13 and 23 (64-expert base, copies ahead by 0.015–0.02; "MoE 88: 0.01"). Scaled by the two- to four-fold rise seen when the generalist runs out of room, that evidence gives +0.03 to +0.08, the low half of the band. The band and falsifier stay as registered.*

**Queued 12-06 17:50: plan 6, seed 1 of the main real-text claims** (`plan6_q.sh`, `seed1_an.py`; starts on mains power, never during the timing benchmark; about 3.5 h, two runs at a time). Three claims rest on seed 0 alone: (a) MoE-8 subject experts tie the per-token MoE 88 at equal storage and steps (−0.010); (b) they beat MoE 88 carved per subject and retrained at equal memory (+0.027, 8/8); (c) they beat the MoE 8 generalist at equal steps and inference cost (+0.136, 8/8). Every run is redone with seed 1: new 30,000-step bases, the same fine-tunes and the same carving. Written before running: (a) within ±0.03 (bet −0.01); (b) +0.01 to +0.05; (c) +0.10 to +0.17. Falsifiers: (a) subject experts behind by more than 0.03 withdraws "level with MoE 88"; (b) carved ahead; (c) below +0.08. *Fix 12-07 13:58: `plan6_q.sh` had set `UNPAD=3` for every run, which sends tiny MoE-88 training down the per-expert loop (same results, about 7× slower). The seed-0 references were trained without it. `plan6b_q.sh` restarts the MoE-88 base without it (`UNPAD` kept only for the pruned scoring) and continues; the MoE-8 base was unaffected and kept running. 12-07 15:25: `plan6c_q.sh` replaces `plan6b_q.sh` with the same commands re-ordered, so the MoE-8 chain starts as soon as its base exists (15:22) instead of waiting for the MoE-88 base.*

**Plan 4 B, seed 2, shared-expert walls (12-06 17:32, `runs/plan4_an.log`): +0.087 ± 0.002 on 8 of 8. Over 3 seeds: +0.073 (seed s.d. 0.012), positive on every seed and subject. Prediction (+0.05 ± 0.02, positive on every seed) held in sign and robustness; the size is just above the band.**

| Seed | Walls + shared expert vs flat + shared expert | vs plain flat | Last-layer walls vs plain flat |
|---|---|---|---|
| 0 | +0.067 (8/8) | +0.039 (8/8) | +0.048 (8/8) |
| 1 | +0.066 (8/8) | +0.040 (8/8) | +0.018 (8/8) |
| 2 | +0.087 (8/8) | +0.059 (8/8) | −0.103 (0/8) |
| Mean (seed s.d.) | **+0.073 (0.012)** | **+0.046 (0.011)** | −0.012 (0.080) |
| Registered | +0.05 ± 0.02; withdraw below +0.01 | | +0.04 ± 0.02; withdraw below +0.01 |

- Shared-expert walls are the one design that wins at 4 per subject on every seed. They win on new targets every time (+0.062 to +0.084 against flat + shared expert) and on repeated targets every time (+0.040 to +0.116).
- Against the plain flat, the gain is all on new targets (mean +0.101). Repeated targets are mixed (−0.035, −0.054, +0.007): the shared expert's damage to copying (flat + shared expert −0.105, −0.094, −0.110) is mostly but not fully made up.
- Plan 4 is finished. The languages run was skipped (12-06, user's choice); the idle-machine timing re-run (`bench3_q.sh`) waits for mains power and a quiet machine.

**Plan 4 B, seed 2, last-layer walls (12-06 16:45, `plan4_an.py`): −0.103 ± 0.003 on 0 of 8. The 3-seed mean is −0.013 (+0.048, +0.018, −0.103), below the registered bar of +0.01: last-layer walls are withdrawn.**

- The loss is on copying: repeated targets −0.182 (seed 0 +0.100, seed 1 +0.068), new targets −0.040. That is as bad as walls in every layer (−0.187 at 4 per subject).
- Last-layer walls do not reliably protect copying; whether copying survives depends on the seed. On seed 0, walls in layer 0 only lost 0.083 while walls in layer 1 won 0.048. That contrast was one seed, and the "copying damage enters through early walls" reading (`theory.md` section 8, H_in) is withdrawn with it.
- The plain flat and flat + shared expert repeat on seed 2 (flat + shared expert vs plain flat −0.028, 0/8; seeds 0–1 −0.028, −0.026). The variance is in the walled model, not the reference.
- The single-seed results that leaned on last-layer walls should be read in this light: Stack Exchange (−0.025) and the combination run (+0.020).
- Shared-expert walls, seed 2: running. The languages run of last-layer walls (plan 4 C, about 12 h) is dropped by the user's choice (`skipC.sh`), so the idle-machine timing re-run (`bench3_q.sh`) comes next.

**Plan 4 B, seed 1 (12-06 10:55, `runs/plan4_an.log`): both designs win again on 8 of 8 subjects. The shared-expert walls repeat exactly; last-layer walls shrink.** Full width, 2 layers, 4 per subject, CONFLICT=3796.

| Seed | Walls + shared expert vs flat + shared expert | Last-layer walls vs plain flat | Walls + shared expert vs plain flat | Flat + shared expert vs plain flat |
|---|---|---|---|---|
| 0 | +0.067 (8/8) | +0.048 (8/8) | +0.039 (8/8) | −0.028 (0/8) |
| 1 | +0.066 (8/8) | +0.018 (8/8) | +0.040 (8/8) | −0.026 (1/8) |
| Prediction (3-seed mean) | +0.05 ± 0.02 | +0.04 ± 0.02 | | |

- So far, every design beats its rival on every seed and subject, as predicted. Both 2-seed means (+0.066, +0.033) lie inside the predicted bands. Seed 2 decides the 3-seed means.
- Last-layer walls are the seed-sensitive design. Their seed-1 model is 0.059 worse than seed 0's, while the plain flat is only 0.023 worse. On seed 1 their new targets turn negative (−0.021); the copying gain (repeated +0.068) carries them.
- The shared expert's effect on the flat model repeats too (−0.026, repeated −0.094), so the shared expert damaging copying is not a seed-0 accident.

**Plan 4 B0, last-layer walls + shared expert (12-06 04:20, `runs/plan4_an.log`): +0.020 ± 0.002 against the plain flat (7 of 8). The additive model's prediction (+0.02) held exactly; no compounding.** Full width, 2 layers, 4 per subject, CONFLICT=3796, seed 0.

| Against | All | New targets | Repeated targets |
|---|---|---|---|
| Plain flat (additive model: +0.02, new ≈ +0.04, repeated ≈ 0) | **+0.020** (7/8) | +0.024 | +0.015 |
| Flat + shared expert | +0.048 (8/8) | −0.008 | +0.121 |
| Last-layer walls alone | −0.027 (1/8) | +0.017 | −0.084 |

- Adding the shared expert to last-layer walls costs 0.084 on repeated targets, close to what it costs the flat model (−0.105). The shared expert damages copying in any model at full width.
- Its earlier "fix" (+0.067 against flat + shared expert) was mostly measured against a rival it had damaged too. Against the plain flat, last-layer walls alone (+0.048) beat both shared-expert designs (+0.039 walls everywhere, +0.020 last layer).
- On seed 0 the best design at maximum conflict was walls in the last layer only, with no shared expert. Seed 1 changes that: last-layer walls drop to +0.018, while the shared-expert walls repeat to within 0.002. Over two seeds the two are level against the plain flat (+0.033 against +0.039), and the shared-expert design is far steadier.

**Plan 4 A, last-layer walls on Stack Exchange (12-05 23:00, `runs/plan4_an.log`): −0.025 ± 0.002, 0 of 8 subjects. Prediction held (−0.03 to +0.01; bet −0.01), at its low end.** Walls (11 per subject) in layer 1 only, against the plain flat 88 (`A_flat_s0`), tiny model, seed 0, same 1,024 windows.

| Stack Exchange tiny, against flat 88 | All | New targets | Repeated targets |
|---|---|---|---|
| Walls in both layers | −0.163 | | |
| Walls in both layers + shared expert (against flat + shared expert) | −0.099 | −0.113 | −0.072 |
| **Walls in the last layer only** | **−0.025** | **−0.039** | **−0.001** |

- Moving the walls to the last layer removes the copying damage on real text too (repeated −0.072 → −0.001), the same placement effect as on conflict data.
- The knowledge loss shrinks by two thirds (new −0.113 → −0.039) but does not turn into a gain. Real Stack Exchange text has no subject knowledge that 11 private experts hold better than 88 shared ones.
- By specificity (`spec_an.py`), walls win only on targets with specificity ≥ 0.75 (+0.024 and +0.058), which are 1.7% of tokens. They lose 0.028 on generic targets (64%) and 0.023 on the 30% between.
- (Languages run dropped 12-06: last-layer walls were withdrawn on seeds, and one more single-seed run of them could not tell an effect from seed luck.) Prediction for the languages run stays as registered (+0.01 to +0.03). Languages have four times as many subject-specific targets (24% against 6%), the only place walls have won on real text.

**Plan 5 result (12-06 08:15, `runs/carve_an.log`): the memory win survives retraining. Carved + retrained MoE 88 3.450, worse than the MoE-8 subject experts (3.423) by 0.027 ± 0.003 on 0 of 8 subjects. Prediction (3.44, range 3.40–3.48, within 0.03 and slightly worse) held.**

| Equal resident memory (8 experts per layer), tiny, real Stack Exchange text | Loss | Total steps |
|---|---|---|
| MoE-8 subject experts (MoE 8 at 30k + 7,500 own-subject steps) | **3.423** | 90,000 |
| MoE 88 at 30k, carved to each subject's 8 most-used experts + 7,500 own-subject steps | 3.450 | 90,000 |
| MoE 88 at 30k, carved, no retraining | 6.261 | 30,000 |
| MoE 8 generalist (for scale) | 3.559 | 90,000 |
| MoE 88 generalist, all 88 experts resident (for scale) | 3.413 | 90,000 |

- Retraining recovers almost all of the cut's damage (6.26 → 3.45), but the carved model stays behind. The small MoE's experts each saw a whole share of the traffic, while the carved experts specialised in slices of it.
- Code-drift check: the subject-0 MoE-8 expert retrained today scores 2.941 against 2.939 on 11-30 (+0.002; check within 0.01 held). The references from 11-30 are comparable.
- The strongest memory-limited rival we can build from a per-token MoE loses on every subject. The memory claim no longer needs the "no retraining" caveat.

**Queued 12-05 23:50: plan 5, the memory win against a pruned-then-retrained MoE 88** (`plan5_q.sh`, `carve.py`, `carve_an.py`; runs alongside plan 4, about 1 h). Plan 2 (3a) cut MoE 88 per subject with no retraining, which a reviewer will call a straw man. Here each subject's 8 most-used experts per layer are carved out of the 30,000-step MoE 88 (attention, embeddings and label table kept) into an ordinary MoE-8 model, which then trains 7,500 steps on its subject at lr 1e-3. That is the exact recipe of the MoE-8 subject experts, which started from the 30,000-step MoE 8 instead. Equal resident memory, equal inference cost (same shape), equal total steps (90,000); only the start differs. Written before running: carved + retrained 3.44 (3.40–3.48), within 0.03 of the MoE-8 subject experts (3.423), slightly worse. Each carved expert saw about a tenth of a MoE-8 expert's tokens, and a subject's top 8 serve only part of its tokens. If carved beats the MoE-8 subject experts by more than 0.03, the best memory-limited model is a big per-token MoE cut per subject and retrained: still one model per subject, but our small-MoE recipe is not why it wins. A code-drift check retrains the subject-0 MoE-8 expert with today's code (expected within 0.01 of the 11-30 run).

**Queued 12-03 11:00: last-layer walls on real text** (`plan3_q.sh`; after `plan2_q.sh`). Walls (11 private experts per subject) only in the last layer, early layers open to all, against the plain flat 88-expert MoE. Stack Exchange tiny (`GLAYERS=1`; flat is the existing `A_flat_s0`, same flags and seed, scored here) and languages at mid size (`GLAYERS=2`, flat trained here), seed 0. Written before running: Stack Exchange between −0.03 and +0.01 (bet −0.01); languages +0.01 to +0.03 (bet +0.02). A languages win would be the first equal-step win of walls on natural text at mid size.

**Queued 12-05 01:30: plan 4** (`plan4_q.sh`, `plan4_an.py`; replaces `plan3_q.sh`, same runs and predictions, after `plan2_q.sh`). Order: last-layer walls on Stack Exchange (about 1 h), then **seeds 1 and 2 of both designs that won at maximum conflict** (full width, 2 layers, 4 experts per subject; 8 runs, about 6 h; so far each rests on seed 0 alone), then last-layer walls on languages (about 12 h). Each seed trains four arms: plain flat, flat + shared expert, walls + shared expert, last-layer walls. Written before running: both designs beat their flat rival on every seed; 3-seed means +0.05 ± 0.02 (shared expert; seed 0 +0.067) and +0.04 ± 0.02 (last layer; seed 0 +0.048). A 3-seed mean below +0.01 would withdraw the design. Also one combination run (seed 0, before the seeds): last-layer walls + shared expert. The two designs win in different places (against the plain flat, shared-expert walls gain +0.095 on new targets but lose 0.035 on repeated; last-layer walls gain +0.100 on repeated, +0.007 on new). Written before running: if the effects add up, the combination gives +0.02 against the plain flat, worse than last-layer walls alone; above +0.06 would mean they compound.

**Queued 12-02 22:55: plan 2** (`plan2_q.sh`, `routes_an.py`, `plan2_an.py`; after `plan1_q.sh`; predictions in the script header and `theory.md` section 9). (1) Save each token's expert in the full-width checkpoints and test whether flat models serve copying through a few busy experts (5 busiest experts' tokens ≥ 60% repeated targets against a 43% base rate). (3a) Equal-memory rival, no training: MoE 88 cut to each subject's 8 / 16 / 32 most-used experts against the MoE-8 subject experts (k = 8 is equal memory; predicted to cost MoE 88 0.10 or more). (4) The design that won tonight (chosen automatically: now the shared expert unless walls in one layer beat +0.067) on real text: Stack Exchange tiny and languages at mid size, 11 per subject. (2) 16 private experts per subject (128 experts), full width: predicted +0.020. (3b) Fair inference timing with fixed-capacity dispatch (no GPU sync), padded and loop dispatch, MoE 8 / 11 / 88, tiny and full width: predicted GPU MoE88/MoE8 ≤ 1.2 at batch ≥ 16. New options: `PRUNE=k`, `ROUTES_OUT=file` (evaluation), `BE`, `BMODES` (benchmark).

**Training curves, no new runs (12-02).** Flat minus groups on training loss (+ = groups better), averaged over bands of steps. Tiny, 88 experts, CONFLICT=3700 (3 seeds): about +0.01 to +0.04 over steps 0–1,500, then a steady +0.09 to +0.13 from step 4,000 to 10,000; the walls' lead does not fade with training. Full width, 32 experts, CONFLICT=3796: 2 layers −0.04/−0.07 (steps 1,500–5,000) to −0.04 (7,500–9,000); 4 layers −0.08 to −0.04. The walls' deficit at full size roughly halves over training. Full width, 2 layers, 88 experts (running): +0.01 to +0.06 from step 2,000 on, i.e. groups ahead on training loss where with 32 experts they were behind.

**Queued 12-02: one follow-up, chosen by the experts-per-subject result** (`gnext_q.sh`, `gnext_an.py`; after `gcount2_q.sh`). (A) If the 2-layer 88-expert groups are ahead (paired gap averaged over the seeds run): the same at 4 layers, the standard full size. With 32 experts depth changed nothing, so, written before running, the 4-layer gap is within 0.02 of the 2-layer gap; if groups lose at 4 layers, depth matters once groups are big enough. (B) Otherwise: 2 layers, 32 experts, 3× the training (27,000 steps). Written before running: if training length holds walls back at full size, groups tie or win; if the deficit stays at 0.03 or more, it is not training length. Bet: shrinks to about 0.02. New `UNPAD=3` option: when padding would exceed 3× the tokens, each expert runs on its own tokens (same outputs and gradients, checked exactly on CPU; checked end to end on the tiny model at the start of the queue), which bounds memory.

**Correction made along the way.** The first random-group control was invalid: `--cl_embed lab8` silently overrides `--doc_route`, so it used true subject groups. Fixed with the `labrnd` label file and `GRPMOD=1`.

---

## Scoreboard

| Design | Fair rival | Outcome |
|---|---|---|
| Chunk routing | Per-token MoE | Lost (0.3) |
| True-label routing | Per-token MoE | Lost (0.28) |
| Cluster routing (tf-idf, hidden, MiniLM) | Per-token MoE | Lost |
| EDL | Per-token MoE | Lost (0.03–0.06) |
| Hybrid general + subject | Two per-token banks | Lost or switched off |
| Slot / delta / film | Per-token MoE | Tie at best |
| Document-memory delta, 9,000 steps | Per-token MoE + same id | Lost (0.036–0.046) |
| Branching trees | Per-token MoE | Lost (0.07–0.12) |
| Professor by subject | Per-token professor + label | Tie |
| Late cloning | Flat 64 + label | Lost (0.064) |
| Either/or | Flat 16 + label | Lost (0.058) |
| Whole-model subject branches | Same model, mixed training | **Won** (0.015–0.07) |
| Whole-model subject branches | Same-size flat MoE | Lost or tie |
| Subject groups, heavy conflict, tiny | Flat 88 + label | **Won** (0.077, 3 seeds) |
| Mixed, heavy conflict, tiny | Flat 88 + label | **Won** (0.067, 3 seeds) |
| Mixed, mild conflict, tiny | Flat 88 + label | Tie |
| Mixed, heavy conflict, full size | Flat 32 + label | Tie / **Won** (0.002 / 0.031, 2 seeds) |
| Mixed, maximum conflict, full size | Flat 32 + label | Lost (0.051, 1 seed) |
| Subject groups, maximum conflict, full size | Flat 32 + label | Lost (0.056, 1 seed) |
| Subject groups, maximum conflict, full size with 2 layers | Flat 32 + label | Lost (0.053, 1 seed) |
| Subject groups, 11 per subject, maximum conflict, full size with 2 layers | Flat 88 + label | **Won** (0.013 / 0.045, 2 seeds) |
| Subject groups, 4 per subject, maximum conflict, tiny | Flat 32 + label | Tie (0.001) |
| Subject groups / mixed, original data | Flat 88 + label | Lost (0.164 / 0.039) |

## Caveats

- Most early rows are one or two seeds. The per-token baseline itself varies 3.932–4.000 across seeds at full size, and seed 1 is consistently worse on the tiny model.
- Routers that use hidden states or MiniLM run a second model, and document/label routing uses information the model would not have while generating. They are references, not fair rivals.
- The conflict data is constructed. Nothing in Phase 14 is a claim about natural text.
- The niche test gave the specialist 8× more exposure to its subject.
- Some early numbers on specialisation (NMI, removal ratios) and the speed benchmarks were taken from the session record and not re-checked against result files.

## Phase 15 — Longer training, languages, fine subjects, adding a subject (11-25 to 11-27)

All pairs: tiny model unless stated, same parameters and steps, label fed to both arms (`--cl_embed`). "Mixed n" = n experts shared, the rest split into private per-subject groups (`GSHARE=n --route group`).

**Longer training** (`long_q.sh`, 30,000 steps, original data): flat 3.564 vs mixed 3.597; flat wins 8/8 subjects. The gap is not the private experts being short of data.

**Original data, seeds** (`add_q.sh`): flat 3.908, 3.915, 3.913 vs mixed-40 3.944, 3.949, 3.924. Flat wins.

**Wikipedia in eight languages** (`prep_wiki.py`, `wiki_q.sh`, `wk2_q.sh`, `wk3_q.sh`, `wk4_q.sh`, `wk5_q.sh`, `DATADIR=data_wiki`; en, fr, es, de, it, pt, nl, sv; source `wikimedia/wikipedia` snapshot 20231101, one parquet per language in `subj/wiki_dl/`). 88 experts.

| Seed | Flat | Mixed 64 | Mixed 40 | Mixed 16 | Soft walls (`GSOFT=3`, 40) | Soft + learned bias (`GBIAS=1`) |
|---|---|---|---|---|---|---|
| 0 | 3.810 | 3.785 | 3.759 | 3.748 | 3.759 | 3.775 |
| 1 | 3.794 | 3.818 | 3.797 | 3.785 | 3.820 | 3.809 |
| 2 | 3.788 | 3.774 | 3.769 | 3.754 | 3.789 | 3.780 |
| 3 | 3.794 | | | 3.775 | | |
| 4 | 3.812 | | | 3.776 | | |

Seed 0 also: all-private groups 3.813, flat without label 3.808. Mixed 16 beats flat on 5/5 seeds (mean gap 0.032; seeds 3 and 4 were run after the layout was fixed). About half the gap is Swedish; without Swedish the gap is 0.036, -0.004, 0.017, 0.006, 0.006.

Full size (`wkfull_q.sh`, 4 layers, d256, 32 experts, 9,000 steps, seed 0): flat 2.909 vs mixed-8 (8 shared + 3 private) 2.975. Flat wins 8/8 languages.

24 experts (`wksmall_q.sh`): flat 3.862, 3.905 vs mixed-8 3.888, 3.838. Seeds disagree.

**32 fine-grained subjects** (`prep_fine.py`, `fine_q.sh`, `DATADIR=data_fine`, labels `lab32`; the 10 original sites plus academia, travel, judaism, workplace, money, ux, crypto, photo, christianity, graphicdesign, datascience, aviation, dsp, movies, puzzling, politics, space, mechanics, english, scifi, diy, worldbuilding from `flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl`; same tokenizer; 4M train tokens each). 96 experts: flat 4.057, 4.076 vs mixed-32 (2 private each) 4.085, 4.090. Seed 0: mixed-64 4.059, flat without label 4.100.

**Adding a subject** (`add_q.sh`; `GROW` init, `NEWP`, `FREEZE_OLD`). 10,000 steps on 8 subjects with 88 experts, then music arrives: grow to 94 experts, 1,500 steps at lr 3e-4.

| Arm | Seed 0 old 8 / music | Seed 1 old 8 / music |
|---|---|---|
| Flat, music only | 4.559 / 4.019 | 4.572 / 4.020 |
| Mixed, music only | 4.628 / 4.039 | 4.605 / 4.044 |
| Flat, half replay | 3.944 / 4.128 | 3.955 / 4.114 |
| Mixed, half replay | 3.980 / 4.143 | 3.988 / 4.143 |
| Flat, only new experts trained | 3.915 / 4.757 | 3.921 / 4.781 |
| Mixed, only new experts trained | 3.944 / 4.681 | 3.949 / 4.705 |

Private experts do not reduce forgetting or improve overall loss.

**Finding.** Private subject experts help only when subjects conflict and the model is small. On languages the tiny-model win is replicated but small and mostly Swedish, and it reverses at full size.

Scoreboard additions: mixed 16 on languages, tiny — **Won** (0.032, 5 seeds); mixed on languages, full size — Lost (0.066, 1 seed); soft walls on languages — Tie; 32 fine subjects — Lost (0.02–0.03); adding a subject — Lost or tie; longer training on original data — Lost (0.033).

Environment note: runs need the Anaconda Python (`/opt/anaconda3/bin/python3`, torch 2.12).

## Phase 16 — Loss versus inference time (11-28)

**Goal as restated.** Better accuracy at the same inference time, or the same accuracy at lower inference time. Inside one flat MoE the per-token arithmetic does not depend on expert count, so walled subject groups cannot win on time; the only way subject-level routing changes inference time is by running a plain dense model chosen once per document.

**Depth versus width under conflict** (`more_q.sh`, `runs/conf.jsonl`, `CONFLICT=2000`, 88 experts, seed 0). Tiny gap (groups over flat) 0.08; 4 layers: 4.528 vs 4.503 (0.026); width 256: 4.226 vs 4.163 (0.063). Tiny maximum-conflict replication: flat 4.660 / 4.637 / 4.658 vs groups 4.546 / 4.537 / 4.530. Depth removes the walled-group advantage faster than width.

**Comparison** (`time_q.sh`, `time2_q.sh`, `runs/time.jsonl`; timing `bench_time.py`, `runs/bench_time_*.jsonl`). Tiny model, label fed, 13,000 total steps per arm (10,000 + 3,000 at lr 3e-4). Subject copies: 8 copies of the 10,000-step dense model, 375 own-subject steps each; loss is the mean of each copy on its own subject. Time is microseconds per token, whole model, measured while training was running (rough).

| Model | Loss (seeds) | CPU ×1 | CPU ×16 | GPU ×1 | GPU ×16 |
|---|---|---|---|---|---|
| Dense 384 | 4.088 / 4.108 | 9.4 | 8.2 | 22 | 5.0 |
| Dense 384, subject copies | 4.035 / 4.047 | same | same | same | same |
| Dense 768 | 4.028 | 9.9 | 9.7 | 23 | 4.8 |
| Dense 768, subject copies | 3.982 | same | same | same | same |
| Dense 3072 | 3.918 | 26 | 19 | 34 | 6.8 |
| Dense 3072, subject copies | 3.886 | same | same | same | same |
| MoE 8 | 3.969 / 3.975 | 16 | 9.5 | 129 | 22 |
| MoE 88 | 3.846 / 3.860 | 49 | 15 | 133 | 95 |

**Finding.** Subject copies improved every dense base on every subject (32 of 32), by 0.057, 0.046 and 0.031 as the base widens, at unchanged inference time. They do not reach MoE loss from the same base width (4.041 vs 3.972 for MoE 8). At this size a wider dense model is nearly free in measured time, so dense 3072 with subject copies (3.886) beats MoE 8 on loss and on time, and is within 0.03–0.04 of MoE 88 at 1/2 to 1/14 of its time. Costs: 8× stored weights and the subject must be known at inference. Wider dense models and 3072 copies are one seed.

**Timing correction (idle machine; replaces the timing columns above).** `runs/bench_idle_{tiny,mid}_{cpu,mps}.jsonl`, microseconds per token, MoE = faster of two implementations.

| Model | Tiny CPU ×1 | CPU ×16 | GPU ×1 | GPU ×16 | Mid CPU ×1 | CPU ×16 | GPU ×1 | GPU ×16 |
|---|---|---|---|---|---|---|---|---|
| Dense 384 | 6.6 | 4.3 | 12 | 2.0 | 9.9 | 7.1 | 9.7 | 3.3 |
| Dense 768 | 7.7 | 5.3 | 14 | 2.7 | 12 | 8.5 | 9.1 | 3.8 |
| Dense 3072 | 14 | 11 | 20 | 4.7 | 24 | 18 | 25 | 6.9 |
| MoE 8 | 9.6 | 4.9 | 56 | 5.4 | 17 | 8.0 | 56 | 7.1 |
| MoE 88 | 31 | 8.5 | 62 | 30 | 44 | 14 | 131 | 32 |

Batched on CPU, MoE 8 runs near dense-384 speed, so "dense 3072 copies beat MoE 8 on time" holds on the GPU only.

**Mid size** (`timemid_q.sh`, `runs/timemid.jsonl`; d 192, 3 layers, T 192, seed 0, same design).

| Model | Loss | With subject copies | Gain |
|---|---|---|---|
| Dense 384 | 3.694 | 3.653 | 0.041 |
| Dense 768 | 3.645 | 3.611 | 0.035 |
| Dense 3072 | 3.516 | 3.498 | 0.018 |
| MoE 8 | 3.599 | | |
| MoE 88 | 3.467 | | |

Copies beat their base on 24 of 24 subjects. The gain shrinks with width and with model size (tiny: 0.057 / 0.046 / 0.031). Dense 3072 with copies is 0.10 better than MoE 8 (GPU: equal or faster; CPU: 1.4–2.3× slower) and 0.03 worse than MoE 88 (GPU: 5× faster; CPU batched: slower).

**Mid size, seed 1** (`timemid1_q.sh`, tags `TM1_*`). Dense 384 3.717 → copies 3.681 (0.037); dense 768 3.653 → 3.623 (0.030); dense 3072 3.514 → 3.496 (0.018); MoE 8 3.574; MoE 88 3.466. Copies beat their base on 24 of 24 subjects again; same ordering as seed 0.

**Full size** (`timefull_q.sh`, `runs/timefull.jsonl`; d 256, 4 layers, T 256, bs 24, seed 0; 9,000 + 3,000 steps; timing `runs/bench_idle_full_*.jsonl`, microseconds per token).

| Model | Loss | With subject copies | Gain | CPU ×1 | CPU ×16 | GPU ×1 | GPU ×16 |
|---|---|---|---|---|---|---|---|
| Dense 512 | 3.382 | 3.349 | 0.033 | 16 | 13 | 12 | 6.2 |
| Dense 2048 | 3.280 | 3.259 | 0.021 | 32 | 23 | 20 | 9.1 |
| MoE 8 (hid 512) | 3.251 | | | 26 | 17 | 57 | 10 |

Copies beat their base on 16 of 16 subjects; the gain is about the same as at mid size, so it does not vanish with model size, but it still shrinks with width. MoE 8 is 0.008 better than dense 2048 with copies and as fast or faster except for single sequences on the GPU. At full size the subject-copy route does not beat per-token MoE on loss at equal time.

**Subject copies of the MoE itself** (`moecopy_q.sh`; 8 × 375 own-subject steps from the 10,000/9,000-step MoE, compared with the same MoE after 3,000 more mixed steps).

| Base | MoE | With subject copies | Gain | Subjects improved |
|---|---|---|---|---|
| Full size, 8 experts | 3.251 | 3.233 | 0.018 | 7 of 8 |
| Mid, 8 experts (seeds 0 / 1) | 3.599 / 3.574 | 3.580 / 3.553 | 0.019 / 0.021 | 8 / 8 |
| Mid, 88 experts (seeds 0 / 1) | 3.467 / 3.466 | 3.456 / 3.460 | 0.011 / 0.006 | 8 / 6 |

The gain stacks on per-token MoE at unchanged inference time, but it is smaller the more capacity the base already has (dense 384: 0.04; MoE 8: 0.02; MoE 88: 0.01). MoE 8 with copies (3.233) is the best full-size result at its inference time.

**Full size, seed 1, MoE 8** (`timefull1_q.sh`): 3.282 → copies 3.268 (0.014, 7 of 8 subjects). Seed 0 was 0.018.

## Phase 17 — Patterns in the subject-copy runs (11-29)

No new training; `python3 analyze_copies.py` reads `runs/time.jsonl`, `timemid.jsonl`, `timefull.jsonl`. Language check from `runs/wiki.jsonl`.

- **Count.** Copies beat their base on 140 of 144 subject comparisons (18 base models across three sizes, dense and MoE).
- **Gain follows base quality, not architecture.** Mid size, five bases (dense 384 / 768 / 3072, MoE 8 / 88, two seeds each): gain = 0.121 × (base loss − 3.393), r = 0.98. Dense and MoE bases lie on the same line. Slopes at tiny and full size are similar (0.14 and 0.14, three bases each).
- **Per-token versus per-subject choice, 8 experts, equal per-token work.** MoE 8 over dense: 0.126 (tiny), 0.119 (mid), 0.131 (full). Subject copies over dense: 0.057, 0.039, 0.033.
- **Cost of specialising.** A copy gets about 0.107 worse on each other subject for 0.035 better on its own (dense average). Break-even subject-identification accuracy: 0.75.
- **Subject families.** Damage between math, physics, chemistry, cs is 0.06–0.09 and between law and history 0.07–0.08; from law, history or cooking to math, physics, chemistry, cs it is 0.13–0.19.
- **Who gains.** Mean gain by subject: cooking 0.036, law 0.034, history 0.034, chemistry 0.031, physics 0.026, math 0.025, biology 0.021, cs 0.021. Correlation with vocabulary distinctness (unigram KL to all subjects) 0.75 (8 points).
- **Languages.** Flat loss by language (5 seeds): en 4.10, fr 3.71, es 3.42, de 4.08, it 4.03, pt 4.04, nl 4.33, sv 2.69. Mixed-16 minus flat: sv 0.172, nl 0.033, de 0.027, it 0.016, en 0.011, es 0.011, fr 0.003, pt −0.018. 84% of Swedish validation articles are templated stubs (lakes, species), so the language win is mostly a win on formulaic text.
- **Routing.** Subject NMI of flat MoE routing on Stack Exchange is 0.01–0.06 (tiny to full, 8 and 88 experts); on languages 0.21–0.27 (mixed-16: 0.48–0.52).

**Full size, seed 1, complete** (`timefull1_q.sh`). MoE 8: 3.282 → copies 3.268 (0.014, 7 of 8 subjects). Dense 2048: 3.273 → copies 3.256 (0.017, 8 of 8). Two-seed means: MoE 8 3.267; MoE 8 with copies 3.251; dense 2048 3.277; dense 2048 with copies 3.258. The seed-0 reading "MoE 8 beats dense 2048 with copies" does not hold over two seeds: they are within seed noise (the two MoE 8 seeds differ by 0.031). Copies now beat their base on 148 of 152 subject comparisons.

## Phase 18 — Which data should a specialist learn from? (11-29)

**Idea.** Split the data the way schooling does: general material for the general model, specialised material for the specialist. `SPECSEL=top:f | bot:f` restricts training windows to the fraction f of 512-token blocks that are most or least subject-specific. Block score = mean over its tokens of log p(token | this subject) − log p(token | all subjects), from unigram counts.

**Setup** (`spec_q.sh`, `runs/spec.jsonl`). Tiny dense 384, label fed, seeds 0 and 1. Each specialist is a copy of the general model trained 375 steps on its own subject; loss is the mean of each specialist on its own subject. General reference = the same general model after 3,000 more mixed steps (13,000 total in every arm).

| Arm | Specialist's data | General model saw it? | Seed 0 | Seed 1 | Gain over general | Subjects improved |
|---|---|---|---|---|---|---|
| General model only | | | 4.088 | 4.108 | | |
| All (current method) | any block of its subject | yes | 4.035 | 4.048 | 0.057 | 16 of 16 |
| Ordering | most specific quarter | yes | 4.063 | 4.077 | 0.028 | 14 of 16 |
| Control | least specific quarter | yes | 4.069 | 4.081 | 0.023 | 14 of 16 |
| Reserving | most specific quarter | no | 4.057 | 4.070 | 0.034 | 14 of 16 |

General model trained without the reserved quarter (13,000 steps): 4.102 / 4.113, i.e. 0.014 / 0.005 worse than the general model that saw everything. The cost falls on math (0.03), chemistry (0.04–0.05) and history (0.05) on both seeds; the other five subjects are unchanged or slightly better.

**Finding.** A specialist learns best from a representative sample of its subject. Restricting it to either end of the specificity range roughly halves the gain; most-specific beats least-specific by only 0.004–0.005. Text the general model has not seen is worth slightly more to the specialist (reserving beats ordering by 0.006–0.007 despite the weaker general model), and holding a quarter back costs the general model little, but the split as a whole is 0.022 worse than the current method. The "all" arm reproduces the earlier full-copy numbers (4.035 / 4.047), so the block sampler itself changes nothing.

## Phase 19 — How small can a subject expert be? (11-29)

**Idea.** A specialist attached to a general model: train only part of the model per subject and keep the rest shared. `TRAINONLY=<preset>` (obias | bitfit | attn | emb | ffn), `FFSLICE=k` (last k hidden units of each dense layer), `OUTBIAS=1` (a bias on the output logits).

**Setup** (`slice_cmds.py`, `slice_q.sh`, `analyze_slice.py`, `runs/slice.jsonl`). Tiny dense 384, label fed. Each run starts from the 10,000-step general model and trains 375 steps on one subject with only the named part trainable. All learning rates on seed 0; best rate per arm confirmed once on seed 1. Loss = mean of each specialist on its own subject. "Share" = part of the full copy's improvement over the 10,000-step model (full copy at lr 1e-3: 0.131 / 0.137).

| Part trained | Weights | Best lr | Seed 0 | Seed 1 | Share |
|---|---|---|---|---|---|
| General model, 10,000 steps (start) | | | 4.133 | 4.150 | 0% |
| General model, 13,000 steps, lr 3e-4 | | | 4.088 | 4.108 | |
| General model, 13,000 steps, lr 1e-3 (fair reference) | | | 4.073 | 4.101 | 46% / 36% |
| Biases and layer norms | 0.4% | 1e-3 | 4.141 | 4.160 | −6% |
| Output bias (word-frequency shift) | 0.5% | 3e-2 | 4.118 | 4.133 | 12% |
| Dense-layer slice, 12.5% of units | 2.7% | 3e-3 | 4.107 | 4.122 | 20% |
| Dense-layer slice, 25% | 5.5% | 1e-3 | 4.103 | 4.119 | 23% |
| Dense-layer slice, 50% | 10.9% | 1e-3 | 4.089 | 4.105 | 34% |
| Attention only | 14.6% | 1e-3 | 4.095 | 4.113 | 29% |
| All dense-layer units | 21.8% | 1e-3 | 4.072 | 4.088 | 47% |
| Word table (shared input/output embeddings) | 58.0% | 1e-3 | 4.032 | 4.041 | 78% |
| Full copy | 100% | 1e-3 | 4.003 | 4.013 | 100% |
| Full copy | 100% | 3e-4 | 4.035 | 4.047 | 75% |

**Finding.** There is no small subset that carries the gain. The improvement grows smoothly with how many weights are subject-specific (roughly as the 0.4 power), wherever they are; a word-frequency shift alone gives 12%. Only the word table and the full copy clearly beat the fairly trained general model; all dense units tie it; smaller attached experts lose, because the shared weights miss 3,000 steps of general training. Seed 1 reproduces seed 0 to within 1–2 points of share.

**Learning rate.** Copies were under-tuned at 3e-4. With both sides at their better rate (1e-3), the tiny copy gain over the general model is 0.071 / 0.088 (was 0.053 / 0.061). Mid and full-size copy gains in Phase 16 used 3e-4 on both sides and were not re-tuned.

## Phase 20 — Subject lookup library: a no-training probe (11-29)

**Idea.** Subjects share computation and differ in content, so put the subject expert in a memory instead of in weights: a general model plus, per subject, a lookup table over that subject's training text ("shelf"). For the longest previous-n-token context (n ≤ 8) found on the shelf, the shelf's prediction is the observed distribution of the next token. Final prediction = (1 − w) × model + w × shelf.

**Setup** (`libhash.py`, `lib_probe.py`, `lib_probe2.py`, `lib_probe3.py`, `ngram_local.py`). No training. Per-token validation losses of three existing models saved with `subj_moe.py --load <ckpt> --tokloss_out tokloss/lib_<name>.npz --eval_seqs 128` (1,024 windows): tiny dense 384 (`TQ_d384_s0.pt`), tiny MoE 88 (`TQ_m88_s0.pt`), full-size MoE 8 (`TF_m8.pt`, 9,000 steps). The weight w is one number per (match length, context count 1 / 2–4 / 5+) bucket, fitted on half of the windows and scored on the other half, both directions.

| Model | Alone | + own-subject shelf | + mixed shelf, same size | + every shelf (8×) | + a wrong subject's shelf |
|---|---|---|---|---|---|
| Tiny dense 384 | 4.157 | 3.746 | 3.930 | 3.775 | 4.075 |
| Tiny MoE 88 | 3.919 | 3.636 | 3.783 | 3.655 | 3.877 |
| Full-size MoE 8 | 3.306 | 3.197 | 3.268 | 3.206 | 3.300 |

Mixed shelf = the first eighth of every subject's training text pooled (same number of tokens as one subject's shelf).

- **Gain from the subject's shelf:** 0.411 / 0.284 / 0.108. At full size this is about five times the subject-copy gain.
- **Subject as the index:** at equal size the subject's shelf beats a mixed shelf by 0.184 / 0.148 / 0.071, and it also beats searching every shelf (0.028 / 0.020 / 0.009) at one eighth of the memory. A wrong subject's shelf gives 0.082 / 0.042 / 0.005.
- **Size:** gain from a shelf built on 1/8, 1/4, 1/2, all of the subject's text: tiny dense 0.230, 0.286, 0.347, 0.411; tiny MoE 88 0.134, 0.178, 0.229, 0.284; full-size 0.036, 0.055, 0.078, 0.108. Not saturating.
- **Memory:** one shelf is 39.1M entries; dropping contexts seen once leaves 12.5M entries (about 150 MB at 12 bytes) with no loss (0.436 / 0.298 / 0.108).
- **Locality without a model** (`ngram_local.py`): an exact 8-token context is found on the subject's own shelf for 3.9% of validation tokens, on a wrong shelf for 0.5%; the own shelf holds 88% of all correct 8-token look-ups.

**Caveats.** A probe on existing models, not a built system. Lookup time not measured. Blending count tables with neural models is a known technique. The comparison with a larger MoE at equal memory in use has not been run. The gain shrinks as the model gets stronger (0.41 → 0.11). A first version of the probe dropped the most recent token from every context because of a hashing flaw; all numbers here are from the corrected `libhash.py` (self-check included).

**Phase 20, continued — replication across existing checkpoints, cost, and head-to-head** (`lib_h2h.py`, `lib_time.py`; still no training). Fifteen saved general models (10,000-step tiny and mid, 9,000-step full size; label fed), 1,024 validation windows each. Shelf = pruned (contexts seen once dropped), match lengths 2, 4, 8: 6.6M entries, about 80 MB per subject.

| Model | Alone | With own-subject shelf | Gain (± s.e.) |
|---|---|---|---|
| Tiny dense 384 (seeds 0 / 1) | 4.157 / 4.171 | 3.719 / 3.722 | 0.438 / 0.449 (± 0.008) |
| Tiny MoE 64 | 3.932 | 3.632 | 0.300 |
| Tiny MoE 88 (seeds 0 / 1) | 3.919 / 3.935 | 3.625 / 3.635 | 0.294 / 0.299 (± 0.007) |
| Tiny MoE 512 | 3.939 | 3.639 | 0.300 |
| Mid dense 384 | 3.765 | 3.499 | 0.266 (± 0.005) |
| Mid MoE 8 (seeds 0 / 1) | 3.683 / 3.647 | 3.470 / 3.442 | 0.214 / 0.205 |
| Mid MoE 88 (seeds 0 / 1) | 3.548 / 3.549 | 3.390 / 3.391 | 0.157 / 0.158 (± 0.004) |
| Full dense 2048 | 3.338 | 3.228 | 0.110 (± 0.003) |
| Full MoE 8 (seeds 0 / 1) | 3.306 / 3.344 | 3.205 / 3.233 | 0.101 / 0.111 |
| Full MoE 64 | 3.253 | 3.171 | 0.082 (± 0.002) |

Head-to-head on identical windows (paired difference per window; memory = weights + one shelf):

| Small model + shelf | Memory | Larger MoE alone | Memory | Shelf side better by | Subjects |
|---|---|---|---|---|---|
| Tiny dense 384 (seeds 0 / 1) | 83 MB | Tiny MoE 88 | 72 MB | 0.201 / 0.213 (± 0.007) | 8 of 8 |
| Tiny dense 384 | 83 MB | Tiny MoE 512 | 406 MB | 0.220 (± 0.007) | 8 of 8 |
| Mid dense 384 | 87 MB | Mid MoE 88 | 161 MB | 0.048 (± 0.004) | 7 of 8 |
| Mid MoE 8 (seeds 0 / 1) | 99 MB | Mid MoE 88 | 161 MB | 0.078 / 0.108 (± 0.004) | 8 of 8 |
| Full dense 2048 | 105 MB | Full MoE 64 | 278 MB | 0.025 (± 0.003) | 7 of 8 |
| Full MoE 8 | 122 MB | Full MoE 64 | 278 MB | 0.048 (± 0.003) | 8 of 8 |

**Cost of the lookup** (CPU, numpy binary search, one thread, batch 16 × 128; a hash table would be faster): all six lengths 4.3 µs per token; lengths 2, 4, 8: 3.1; lengths 4, 8: 1.4; length 8: 0.2. The model's own CPU time per token, batched: tiny dense 4.3, tiny MoE 88 8.5; mid dense 7.1, mid MoE 8 8.0, mid MoE 88 13.8; full MoE 8 17.2, full MoE 88 22.5. The lookup depends only on the input tokens, so it can run alongside the network.

**Which match lengths matter** (pruned shelf; gain tiny dense / tiny MoE 88 / full MoE 8 / full MoE 64): lengths 1–8 (150 MB): 0.436 / 0.298 / 0.108 / 0.089; lengths 2, 4, 8 (80 MB): 0.438 / 0.294 / 0.101 / 0.082; lengths 4, 8 (43 MB): 0.187 / 0.131 / 0.053 / 0.044; length 8 only (6 MB): 0.024 / 0.019 / 0.008 / 0.007. Most of the benefit is subject-specific short-range phrase statistics, not long verbatim recall.

**Finding.** On every checkpoint we have, at equal or lower memory in use and equal or lower CPU time, a small model with its subject's shelf beats a larger per-token MoE, with no extra training. The shelf's gain does not shrink with more experts at a fixed model size (tiny 64 / 88 / 512 experts: 0.30 each) but does shrink as the model itself gets stronger (0.44 → 0.27 → 0.11 → 0.08).

**Still open.** Rival MoEs trained for the same number of steps may be under-trained; the shelf has indexed all the text while a 10,000-step tiny model has seen about a quarter of it (checked next). GPU lookups are not implemented and full MoE 64's time is interpolated, not measured. The blend is fitted offline (18 or fewer weights, cross-fitted on validation halves), not built into the model.

**Phase 20, continued — does the shelf survive longer training?** (`longtrain_q.sh`, `runs/longtrain.jsonl`, `runs/longtrain_h2h.log`; 11-29). Tiny size, seed 0, label fed, same recipe as the 10,000-step runs, trained 3× longer (30,000 steps, 0.71 of one pass over the 86M training tokens) and, for the plain model, 9× longer (90,000 steps, 2.1 passes). Same 1,024 validation windows, same pruned shelf (lengths 2, 4, 8; about 80 MB per subject), same cross-fitted blend.

| Tiny model | Steps | Alone | With own-subject shelf | Gain (± s.e.) | Training time |
|---|---|---|---|---|---|
| Dense 384 | 10,000 | 4.157 | 3.719 | 0.438 (± 0.008) | |
| MoE 8 | 10,000 | 4.038 | 3.673 | 0.366 (± 0.007) | |
| MoE 88 | 10,000 | 3.919 | 3.625 | 0.294 (± 0.007) | |
| Dense 384 | 30,000 | 3.880 | 3.575 | 0.305 (± 0.006) | 25 min |
| MoE 8 | 30,000 | 3.706 | 3.494 | 0.212 (± 0.005) | 56 min |
| MoE 88 | 30,000 | 3.581 | 3.426 | 0.154 (± 0.004) | 77 min |
| Dense 384 | 90,000 | 3.780 | 3.517 | 0.263 (± 0.006) | 36 min |

Training times are wall-clock with two runs sharing the machine, so they are rough (the MoE 8 run was slowed for a stretch).

Head-to-head at equal training length (30,000 steps), paired per window:

| Small model + shelf | Memory | Rival alone | Memory | Shelf side better by | Subjects |
|---|---|---|---|---|---|
| Dense 384 | 83 MB | MoE 8 | 9 MB | 0.131 (± 0.006) | 8 of 8 |
| Dense 384 | 83 MB | MoE 88 | 72 MB | 0.006 (± 0.005), a tie | 4 of 8 |
| MoE 8 | 89 MB | MoE 88 | 72 MB | 0.087 (± 0.005) | 8 of 8 |
| Dense 384, 90,000 steps | 83 MB | MoE 88, 30,000 steps | 72 MB | 0.063 (± 0.005), unequal steps | 8 of 8 |

Time per token on an idle machine (µs; CPU one stream / CPU batch 16 / GPU batch 16), with 3.1 added for the lookup on the shelf side: dense 384 + shelf 9.7 / 7.4 / 5.1; MoE 8 + shelf 12.7 / 8.0 / 8.5; MoE 88 alone 31 / 8.5 / 30.

- **The shelf survives, smaller.** Its gain falls with training (plain model 0.44 → 0.30 → 0.26 at 1×, 3×, 9×) and is levelling off: after more than two full passes over the text the plain model still gains 0.26. The 10,000-step gains were inflated by under-training, as suspected.
- **The 10,000-step headline did not survive.** Plain model + shelf beat the 88-expert MoE by 0.20 at 10,000 steps; at 30,000 steps they tie (3.575 vs 3.581). The tie is at about a third of the per-token time on a single CPU stream (9.7 vs 31 µs), a small margin batched on CPU (7.4 vs 8.5), and similar memory.
- **What does hold at equal training:** an 8-expert MoE with a shelf beats the 88-expert MoE by 0.087 on all eight subjects, at no more time in any of the three settings and similar memory in use. The best model of all is the 88-expert MoE with a shelf (3.426): the shelf adds to every model.
- **One line fits all seven tiny models:** gain = 0.475 × (loss alone − 3.254), r = 0.992, whether the model got better through experts or through training. The three mid-size models fall on nearly the same line (about 0.50 × (loss − 3.23)). So the shelf supplies a little under half of whatever stands between the model and a loss of about 3.25, and, with a shelf in place, any improvement to the model is worth roughly half as much. The full-size models sit above this line (gain 0.08–0.11 at loss 3.25–3.34), so the benefit keeps shrinking but does not vanish there.
- **Consequence.** With the shelf, differences between models halve (spread across the three 30,000-step models: 0.30 alone, 0.15 with shelves). The shelf is a substitute for model capacity, which is why its clearest use is a smaller, faster model at the same accuracy rather than a higher ceiling.

**Caveats.** One seed for the 30,000- and 90,000-step runs (seed-to-seed spread at 10,000 steps was about 0.015 for the MoE, 0.003 for plain + shelf, so the 0.087 result is safe and the tie is a tie). Tiny size only; mid and full sizes were not retrained. Lookup time is a separate numpy measurement, not an end-to-end system. The model is still trained without knowing a shelf exists.

## Phase 21 — Training the model with its shelf (11-29 to 11-30): negative

**Question.** So far the shelf is bolted on after training. If the model is trained on the blended prediction it will actually be used with, does it stop spending capacity on what the shelf already knows and do better on the rest? The line in Phase 20 says a little under half of every improvement to the model is something the shelf would have supplied anyway, so there is room for this.

**Design** (`shelf.py`, `shelf_check.py`, `shelfmix_q.sh`, `shelfmix_an.py`; `SHELFMIX=1` in `subj_moe.py`, previous version kept as `subj_moe_v30.py`). Tiny dense 384, label fed, same recipe, seeds and batches as the ordinary runs (`TQ_d384_s0`, `TQ_d384_s1` at 10,000 steps; `LT_d384_30k` at 30,000 steps). The only change is the training loss: −log((1 − w) × model + w × shelf) on the target, with w one number per (match length, count level) bucket, set from each batch by a smoothed EM step. Both arms are then scored identically: the model alone, and with the pruned shelf blended in by the same cross-fitted weights, on the same 1,024 validation windows. The inference procedure and cost are the same in both arms.

**Keeping it honest.** A shelf built from the training text has already seen every training window, so during training its counts leave out everything within 2,048 tokens of the window. Checked before launch (`shelf_check.py`):
- plain lookups reproduce the Phase 20 numbers exactly (4.1570 alone, 3.7189 with shelf);
- the leave-out counts agree with a brute-force recount on 450 of 450 targets;
- share of the stored context's occurrences that were followed by the true next token, averaged over targets: validation text 0.207; training text with nothing left out 0.350 (a leak); leaving out the window only 0.223; ±256 tokens 0.212; ±2,048 tokens 0.207; ±16,384 tokens 0.206. Bucket shares match validation as well. So with ±2,048 the shelf looks to the model as it does on unseen text.

**Cost.** The lookups roughly double the training step on this machine (19 ms to 36 ms; numpy, one thread). Inference cost is unchanged.

**What each outcome would mean.** Clearly better with the shelf than the ordinary model with the shelf (more than the 0.01–0.02 seed spread): the model and the shelf can divide the work, and "general model trained alongside subject shelves" is the method. No difference: the shelf is a plug-in and nothing is gained by retraining. Worse: down-weighting what the shelf covers starves the model, and the plug-in form is the right one.

**Result** (`runs/shelfmix.jsonl`, `runs/shelfmix_h2h.log`; 1,024 validation windows, paired; ran 11-30 00:15–00:45 once the laptop was on mains power).

| Tiny dense 384 | Ordinary: alone | Ordinary: with shelf | Trained with shelf: alone | Trained with shelf: with shelf | Trained-with-shelf arm is worse by |
|---|---|---|---|---|---|
| 10,000 steps, seed 0 | 4.157 | 3.719 | 4.868 | 3.821 | 0.103 (± 0.003), 8 of 8 subjects |
| 10,000 steps, seed 1 | 4.171 | 3.722 | 4.855 | 3.815 | 0.093 (± 0.002), 8 of 8 |
| 30,000 steps, seed 0 | 3.880 | 3.575 | 4.479 | 3.670 | 0.095 (± 0.003), 8 of 8 |

- **Training with the shelf hurts.** The pair is about 0.10 worse than the ordinary model with the shelf added afterwards, on every seed and subject, and three times more training does not close it. Against the 88-expert MoE at 30,000 steps the trained-with-shelf pair now loses by 0.090 where the plain add-on ties.
- **The model did not redirect its effort; it learned less.** It is worse even on the 6% of targets where the shelf has nothing and the loss was the ordinary one (4.700 vs 4.275 at 10,000 steps; 4.260 vs 4.045 at 30,000), and 0.6–0.7 worse on its own overall.
- **Why.** The gradient on each target is scaled by the model's share of the blended prediction. Wherever the shelf already gives the target a fair probability the model gets little signal, so it is trained mostly on what the shelf gets wrong and never builds the ordinary skills those common targets teach. Optimising the deployed objective directly gave a worse value of that same objective on unseen text.
- **Same failure as in the team's history.** Their alternating scheme failed through "base starvation" and through choosing who learns a token from the token being predicted; this is both in one loss.
- **Consequence.** The add-on form is the right one: train the model as usual, attach shelves afterwards. Nothing about the model has to change, which is also what makes the shelf a post-hoc specialist in the team's sense.

Cost of the attempt: the lookups took 36–46 ms per training step with two runs sharing the machine, roughly doubling training time (569–667 s against 297–486 s for 10,000 steps).

**Not tried:** keeping the ordinary loss and adding the blended loss on top, or combining in log space. Either would have to beat a clean 0.10 deficit, and the plain add-on needs no training at all.

## Phase 22 — The team's results, and a shelf chosen without the subject label (11-30)

**Context read on 11-30** (files in `~/Downloads`): the group's full experiment history (`MOE_RESEARCH_COMPLETE_EXPERIMENT_HISTORY.md`, 27 experiments on a 29M / 104M-parameter MoE over arXiv text), the code archive with two later reports (`moe-research.zip`: `docs/SEMANTIC_PAIR_BANK_UNRESTRICTED_ROUTER_V1_REPORT.md`, `docs/RESIDUAL_EVIDENCE_CHANGE_ROUTER_V1_REPORT.md`), the independent reproduction (`Post-hoc Subject Specialists Reproduction Report.md`), and the final presentation. What they establish:

- Restricting routing by chunk or subject costs 0.02–0.14 nats and never ran faster. Pressure on routing (EDL family) changes which expert gets which tokens, not how useful an expert is per use.
- Small residual specialists added to a frozen 104M MoE, one per label-free topic cluster, are real and topic-specific (+0.0053 over the base; +0.0041 over shuffled clusters; swap-matrix specificity 0.0054 vs 0.0002). But a generic token-routed bank of the same size (G) ties them (+0.0051), and one dense MLP with the same parameters gets +0.0050. The gain is capacity.
- Deployment is the bottleneck: a causal router recognises topics (NMI 0.38) yet loses to G by 0.0044 on every seed and bank, worst at window starts (+0.032). Realised loss cannot choose between specialists either: they differ by 0.001–0.01 nats per token against per-token noise of 0.07–0.1.
- All effects are 0.0005–0.005 nats per token on a base at 2.88.

**How our results line up.** Same conclusion on a second corpus with true labels: per-subject network specialists (walled experts, subject copies) are real and subject-specific but worth less than the same capacity spent generically (copies 0.02–0.06; a per-token MoE of similar compute 0.10–0.14). The shelf (Phase 20) is the part with no counterpart in the team's history: no lookup or retrieval method appears in any of its 85 documents.

**The team's two questions, asked of the shelf** (`shelf_causal.py`, `runs/shelf_causal_a.log`; no training; 1,024 validation windows; every window starts cold, which is the case their router loses). Predictors: no shelf, and each of the 8 shelves blended with the model using the weights fitted for a window's own shelf. "Bayes" = running average over those 9 predictors weighted by how well each has predicted the window so far; no label is used to choose.

| | Tiny dense, 30,000 steps | Full-size MoE 8 |
|---|---|---|
| Model alone | 3.8796 | 3.3055 |
| Own shelf, subject given (oracle) | 3.5749 | 3.2050 |
| Bayes over 9, no label | 3.5820 (keeps 97.7% of the oracle's gain) | 3.2093 (95.7%) |
| Bayes until one shelf passes 0.95, then that shelf alone | 3.6146 (87.0%) | 3.2212 (83.9%) |
| Hard choice of the best so far | 3.6063 (89.7%) | 3.2176 (87.4%) |
| Word-frequency classifier picks one shelf | 3.6351 (80.2%) | 3.2253 (79.7%) |
| Plain average of the 8 shelves | 3.6790 (65.8%) | 3.2571 (48.2%) |
| Kept by Bayes at tokens 0–7 / 8–15 / 16–31 / later | 83% / 94% / 99% / 97–100% | 67% / 78% / 92% / 94–100% |
| True subject named by shelf evidence, overall / late in the window | 78% / 88% | 79% / 88% |
| Swap matrix: own shelf best | 8 of 8 subjects | 8 of 8 |
| Specificity (team's measure) | 0.30 | 0.12 |
| A wrong shelf forced, against no shelf | +0.039 (worse) | +0.038 (worse) |

- **Label-free use keeps 96–98% of the oracle shelf's gain**, and most of it within the first 16 tokens. The team's router kept about 0% of its oracle's gain.
- **Why it works here and not there:** shelves differ from one another by tenths of a nat per token on their own subject, residual specialists by thousandths, so a few tokens of text are enough evidence. Averaging with "no shelf" as an option means nothing is lost while unsure.
- **Naming the subject is not what matters.** Shelf evidence names the labelled subject for only 78–79% of windows, yet the average keeps 96–98%: when it prefers another subject's shelf, that shelf predicts the window about as well.
- **Predictions written before running:** subject named for ≥ 80% of windows by token 16 and ≥ 95% by token 64: wrong (55% and 88%). Bayes keeps ≥ 85%: right. A wrong shelf is worse than none: right.

**Caveats.** The model itself is still fed the true subject label; only the shelf is chosen without it. The Bayes average looks up all 8 shelves per token and needs all of them in memory until it settles; the commit rule gets back to one shelf after a median of 20–40 tokens at a cost of about 10 points. A pooled shelf of all subjects (Phase 20) already keeps 93% of the own-shelf gain with no subject logic at 8× the memory, so most of the shelf's gain is memory, as most of the residual specialists' gain is capacity; the subject split buys the last 7% and an 8× cut in memory in use. One seed; blend weights fitted on validation halves.

**Same check on four more models** (`runs/shelf_causal_b.log`): share of the oracle shelf's gain kept by the label-free Bayes average, and by the commit rule: tiny dense 10,000 steps 98.5% / 86.4%; tiny MoE 88 at 30,000 steps 95.5% / 87.3%; mid MoE 8 97.7% / 85.9%; full MoE 64 94.6% / 85.7%. Across all six models: Bayes 95–98%, commit 84–87%, plain average of the 8 shelves 48–73%. The own shelf is the best one for 8 of 8 subjects in every model; specificity 0.10–0.38, falling as the model gets stronger. A wrong shelf forced with own-shelf weights is 0.00–0.04 worse than no shelf.

**Phase 22, continued — nobody is told the subject** (`mk_evallab.py`, `ulab_q.sh`, `EVALLAB=` in `subj_moe.py` (previous version `subj_moe_v31.py`), `runs/shelf_causal_ulab.log`, `runs/shelf_causal_pairs.log`; forward passes only). Until here only the shelf was chosen without the label; the models were trained with the label as an input and were still given it. Now the model gets a subject guessed causally from the tokens so far by a word-frequency classifier (right for 74% of positions in 128-token windows, 79% in 256-token ones), or a deliberately wrong subject as a worst case.

| Model alone | True subject | Guessed subject | Wrong subject |
|---|---|---|---|
| Tiny dense, 30,000 steps | 3.880 | 3.918 | 4.080 |
| Tiny MoE 8, 30,000 steps | 3.706 | 3.754 | 3.939 |
| Tiny MoE 88, 30,000 steps | 3.581 | 3.642 | |
| Full MoE 8 | 3.306 | 3.355 | 3.502 |
| Full MoE 64 | 3.253 | 3.309 | |

The label is worth a lot to these models: a wrong one costs 0.20–0.23, a guessed one 0.04–0.06. The shelf helps more when the model is not told the subject (gain 0.324 / 0.237 / 0.183 / 0.117 / 0.100 in the table's order, against 0.305 / 0.212 / 0.154 / 0.101 / 0.082 with the true label).

Small MoE with no label anywhere (guessed subject to the model, shelf chosen from the text) against the larger MoE alone; paired per window, ± s.e., subjects won:

| Small model + shelf, no label | Loss | vs larger MoE told the subject | vs larger MoE not told |
|---|---|---|---|
| Tiny MoE 8, Bayes over shelves | 3.526 | +0.055 ± 0.005 (7/8) vs 3.581 | +0.116 ± 0.005 (8/8) vs 3.642 |
| Tiny MoE 8, commit rule | 3.549 | +0.032 ± 0.006 (7/8) | +0.094 ± 0.006 (8/8) |
| Tiny MoE 8, classifier picks one shelf | 3.588 | −0.008 ± 0.006 (4/8), a tie | +0.054 ± 0.005 (7/8) |
| Full MoE 8, Bayes over shelves | 3.243 | +0.010 ± 0.003 (4/8) vs 3.253 | +0.066 ± 0.003 (8/8) vs 3.309 |
| Full MoE 8, commit rule | 3.256 | −0.003 ± 0.003, a tie | +0.054 ± 0.003 (8/8) |
| Full MoE 8, classifier picks one shelf | 3.274 | −0.021 ± 0.004 | +0.035 ± 0.003 (8/8) |
| Tiny dense, Bayes over shelves | 3.602 | −0.022 ± 0.005 (2/8) | +0.040 ± 0.006 (7/8) |
| Tiny dense, commit rule | 3.634 | −0.053 ± 0.006 | +0.008 ± 0.006, a tie |
| Tiny dense, classifier picks one shelf | 3.671 | −0.091 ± 0.006 | −0.029 ± 0.005 |

Positive = the small model with a shelf is better. Tiny rival = MoE 88 (30,000 steps both sides); full-size rival = MoE 64 (9,000 steps both sides).

- **Like for like (nobody is told the subject), a small MoE with a shelf beats the larger MoE in every variant:** +0.054 to +0.116 at tiny size, +0.035 to +0.066 at full size, on 7 or 8 of 8 subjects.
- **Even when only the rival is told the subject, the Bayes version stays ahead** (+0.055 tiny, +0.010 full); the cheaper choosers tie or fall slightly behind.
- **The equal-time version is the classifier one** (one lookup per token, one shelf in memory): +0.054 tiny, +0.035 full, like for like. The Bayes version costs eight lookups per token (about 25 µs with the current numpy lookup, which is more than a tiny model's own time) and all eight shelves in memory; the commit rule sits in between.
- **The plain model with a shelf no longer matches the 88-expert MoE** once it loses the label: between −0.09 and +0.04 depending on the chooser and on whether the rival is told. The "same accuracy at a third of the time" result of Phase 20 holds only when the subject is given.
- **Open, and queued (`nolab_q.sh`):** models trained without the label. The models here were trained with the label and then denied it, which is harsher than never having had it, so a model trained without the label should land between the "told" and "not told" columns. For the Bayes chooser both columns favour the shelf. For the equal-time chooser (the classifier) the two columns bracket zero (−0.008 to +0.054 tiny, −0.021 to +0.035 full), so that claim needs the real thing: tiny MoE 8 and MoE 88 trained for 30,000 steps with no label, then the same comparison. Written before running: I expect the shelf side to stay ahead by about 0.03.

**Stopped (11-30, about 01:10).** `nolab_q.sh` was killed at steps 7,500 (MoE 88) and 11,500 (MoE 8) of 30,000 and left no results. The user's judgement of Phases 20–22: a lookup table is not the goal. The project is to build a subject-level MoE whose experts are networks specialised in a subject, like real-world experts; the lookup shelf is a reference book, not an expert. Phases 20–22 stay as a side finding. The on-goal line is the subject copies of Phase 16: better than the general model at unchanged inference time on 148 of 152 subject comparisons (0.02–0.06), stacking on a per-token MoE, and ahead of the 8-expert MoE on accuracy and time on the GPU at tiny and mid size. Open problem: making that gain larger.

## Phase 23 — Back on the goal: subject experts where the general model is out of room (11-30)

**Fairness check on the subject-copy result** (`runs/fair.jsonl`). The copies were trained on whole windows of one subject, while the "same model, mixed training" rival spent half its windows on spliced text. Rerun with the rival on whole windows only (tiny dense 384, seed 0, 3,000 steps from the 10,000-step model): 4.084 at lr 3e-4 (was 4.088) and 4.062 at lr 1e-3 (was 4.073). The copies are 4.035 and 4.003, so their gain is 0.049 and 0.059 rather than 0.053 and 0.070. The confound was real but small; subject-copy gains quoted in Phases 13 and 16–19 are overstated by roughly 0.004–0.011.

**What earlier results say about more subject study** (from `runs/*.jsonl`; mean own-subject loss over 8 subjects, tiny MoE 64 base): 375 / 750 / 1,500 own-subject steps per copy give 3.837 / 3.787 / 3.723, while the same model given the same total extra training on all subjects reaches 3.852 (for 375) and 3.737–3.746 (for 1,500). So with equal total training the copies stay 0.015–0.02 ahead; more study does not widen the lead on a large, briefly trained base. Subject-copy gains are largest on the smallest model (dense 384: 0.05–0.06; MoE 88: 0.01).

**Idea.** Experts exist in the real world because one head cannot hold everything, not because subjects contradict each other. Every subject-expert test so far used briefly trained models (a quarter to a third of one pass over the text), where a generalist is still improving on everything and has no reason to specialise. The regime that matches the real-world reason is a small general model that has been trained until it is running out of room. There, the generalist can no longer absorb more, while eight copies have eight times the room at the same inference time. This is the same argument by which a per-token MoE beats a dense model.

**Test** (`cap_q.sh`, `cap_an.py`, `runs/cap.jsonl`; running). Tiny dense 384, label fed, seed 0. Everything starts from the 30,000-step general model and receives 60,000 more steps of training in total: the generalist on all subjects (whole windows only), or 8 copies with 7,500 own-subject steps each. Same inference time, same total training, same amount of each subject's text. Two learning rates per arm (3e-4, 1e-3), each arm judged at its better one. Scored on the same 1,024 validation windows, each copy on its own subject.

**Written before running.** If room is what limits the generalist, the copies' lead should at least double, to 0.08 or more. If it stays near 0.05, room is not the lever and subject experts are a small, reliable gain and nothing more.

**Result** (`runs/cap.jsonl`, `runs/cap_an.log`; finished 11-30 about 03:30). Start: 30,000-step general model, 3.880.

| Arm (same inference time, same total training, same text per subject) | lr 3e-4 | lr 1e-3 |
|---|---|---|
| Generalist, +60,000 mixed steps | 3.786 | 3.772 |
| 8 subject experts, 7,500 own-subject steps each | 3.599 | 3.564 |

Best against best: **subject experts better by 0.209 ± 0.006 (1,024 windows), on 8 of 8 subjects** (math 3.280 → 3.065, physics 3.578 → 3.410, biology 3.987 → 3.790, chemistry 3.600 → 3.396, cs 3.631 → 3.453, law 3.999 → 3.790, history 4.240 → 3.991). The generalist is not handicapped: a model trained 90,000 steps from scratch reached 3.780 (Phase 20), the same as this generalist.

- **Prediction (≥ 0.08 if room is the lever) held, and the gain is four times the short-training gain (0.05).** Subject experts pay off when the general model is out of room, which is the real-world reason experts exist.
- **The experts are now strongly specialised:** on other subjects they are 0.5–1.6 worse than the generalist. Choosing the expert matters more than before (here it is given by the subject label, once per document).
- **Not yet compared with a per-token MoE given the same extra training.** The 30,000-step MoE 88 (3.581) is behind these experts, but it had 60,000 fewer steps. Queued next (`cap2_q.sh`).

**Rival check** (`cap2_q.sh`, `cap2_an.py`, `runs/cap2.jsonl`; queued 11-30 04:15). From the 30,000-step MoE 8 and MoE 88 checkpoints, the same extra training: MoE 8 +60,000 mixed steps (lr 1e-3 and 3e-4), MoE 88 +60,000 mixed steps (lr 1e-3), and 8 subject experts of the MoE 8 (7,500 own-subject steps each, lr 1e-3 only, a handicap on our side). Inference time per token (CPU ×1 / ×16, GPU ×1 / ×16, µs): dense 384 6.6 / 4.3 / 12 / 2.0; MoE 8 9.6 / 4.9 / 56 / 5.4; MoE 88 31 / 8.5 / 62 / 30. Questions: do dense subject experts beat MoE 8 (the closest equal-time rival)? Do MoE 8 subject experts beat MoE 88 (three times the time)? Written before running: dense experts beat MoE 8 by about 0.05 and lose to MoE 88; MoE-8 experts beat MoE 88.

**Rival check result** (`runs/cap2_an.log`; finished 11-30 13:10; 1,024 windows, told the subject, paired per window).

| Model (all +60,000 steps of extra training from their 30,000-step start) | Loss | Stored weights | CPU ×1 / GPU ×16 µs/token |
|---|---|---|---|
| Dense 384 generalist | 3.772 | 0.9M | 6.6 / 2.0 |
| Dense 384, 8 subject experts | 3.564 | 7.2M | 6.6 / 2.0 |
| MoE 8 generalist (lr 1e-3; 3e-4 gave 3.580) | 3.559 | 2.3M | 9.6 / 5.4 |
| MoE 8, 8 subject experts | 3.423 | 18.2M | 9.6 / 5.4 |
| MoE 88 generalist | 3.413 | 18.0M | 31 / 30 |

- **Subject experts on top of a per-token MoE add a large gain at no extra time:** MoE 8 subject experts beat the MoE 8 generalist by 0.136 ± 0.006, on 8 of 8 subjects. Splitting by subject and splitting by token stack.
- **At equal stored weights, subject experts nearly match the bigger per-token MoE while running much faster:** MoE 8 subject experts (18.2M stored) against MoE 88 (18.0M stored): 0.010 ± 0.005 worse (2 of 8 subjects), at a third of the CPU time and a sixth of the batched GPU time.
- **Dense subject experts tie the MoE 8 generalist** (0.005 ± 0.006 worse, 4 of 8 subjects) while running faster (2.0 against 5.4 µs/token batched on GPU). Same accuracy, faster.
- **Both predictions missed:** dense experts did not beat MoE 8 by 0.05 (a tie), and MoE-8 experts did not beat MoE 88 (0.01 short). All of this assumes the subject is given; without it, the cost of a wrong pick (above) applies.

**Without the label** (`cap_lab.py`, `runs/cap_lab.log`; no training; each expert scored on all 1,024 windows). The experts are narrow: on another subject's text an expert scores 5.22 against the generalist's 3.77, so a wrong pick costs 1.45 and a pick must be right about 87% of the time just to break even. One model runs per token in every policy below.

| Choose the expert from the text | Loss (generalist 3.772, told the subject 3.564) | Share of the 0.21 kept | Right subject |
|---|---|---|---|
| Word-frequency classifier, commit after 16 / 32 / 64 tokens (generalist before) | 3.984 / 3.840 / 3.761 | −101% / −32% / +6% | 61% / 71% / 78% |
| Try all 8 experts on the first 16 / 32 / 64 tokens, keep the best | 3.718 / 3.669 / 3.682 | 26% / 49% / 43% | 85% / 92% / 97% |

The "try all 8" rule costs 8 × n extra tokens once per document. So: told the subject, +0.21; not told, between nothing and +0.10. This is the same deployment bottleneck the team hit on the 104M model, made worse because whole-model experts forget the other subjects.

**Queued** (`cap3_q.sh`, after `cap2_q.sh`; `REPLAY=p` in `subj_moe.py`, previous version `subj_moe_v32.py`): (1) the same experts trained with half of their 7,500 steps drawn from all subjects, to cut the wrong-pick cost; written before running: told-the-subject gain about 0.15, wrong-pick cost under 0.3, and "try all 8 on 32 tokens" keeping 70% or more. (2) A seed-1 repeat of the 0.21 result (base, generalist and experts all retrained, lr 1e-3).

**Machine note.** `cap2_q.sh` ran at about a fifth of its normal speed from 04:15 to 09:30 because the laptop lid was closed; a closed lid sleeps regardless of `caffeinate`.

**Queued: mid-size version** (`capmid_q.sh`, `capmid_an.py`; runs after `cap3_q.sh`; approved by the user 11-30). Mid dense 384 (d 192, 3 layers, T 192; 1.76M weights, twice the tiny model), trained to the same tokens per weight as the tiny test: base 39,000 steps, then 78,000 more, either as a generalist (lr 1e-3 and 3e-4) or as 8 subject experts × 9,750 own-subject steps (lr 1e-3 only, a handicap on our side). Three kinds of expert: full copy, feed-forward layers only, word table only. Label-free choice reported as before. Written before running: full-copy lead 0.10–0.20 (smaller than tiny's 0.21 if a bigger model needs more than equal training per weight to run out of room); feed-forward-only keeps a larger share of the full copy's lead than it did on the briefly trained tiny model (where it was about zero). Started 11-30 15:30 (base 39,000 steps: 3.487).

Result (12-01 00:05), `runs/capmid_an.log`: generalist 3.421 (lr 1e-3; 3.424 at 3e-4). Full-copy subject experts **3.235, better by 0.186 ± 0.005 on 8 of 8 subjects** (prediction 0.10–0.20: held; tiny gave 0.209). Feed-forward only 3.367 (+0.054, 8/8); word table only 3.365 (+0.056, 8/8): each part alone keeps under a third of the full copy's lead, so the gain needs the whole model copied, not one part. Feed-forward only does keep more than on the briefly trained tiny model (about zero there; prediction held). Wrong expert costs 1.56 (full), 0.44 (feed-forward), 1.03 (word table). Not told the subject: best of 8 on the first 32 tokens 3.314 (keeps 58% of the lead); the word-frequency classifier at 64 tokens 3.449 (worse than the generalist).

**Seed-1 repeat and replay experts** (`cap3_q.sh`; `runs/cap3_seed1.log`, `runs/cap3_replay.log`; finished 11-30 14:31).

- **The 0.21 result repeats.** Seed 1 (base, generalist and experts all retrained): generalist 3.778, experts told the subject 3.574, gain 0.205 (seed 0: 0.209). Wrong-pick cost 1.42 (seed 0: 1.45); "try all 8 on the first 32 tokens" keeps 48% (seed 0: 49%).
- **Replay makes a wrong pick cheap but shrinks the gain, and the label-free result does not improve.** Experts trained with half their windows from all subjects: told the subject 3.637 (gain 0.136, predicted about 0.15); on other subjects 3.977 against the generalist's 3.772, so a wrong pick costs 0.21 instead of 1.45 (predicted under 0.3: held). Without the label: "try all 8 on 32 tokens" 3.705, keeping 50% of its smaller gain (predicted 70% or more: failed); the word-frequency classifier at 32 tokens is now safe (3.727, was 3.840). The best label-free loss, about 3.67–3.70, is the same with or without replay. What limits label-free use is how often the choice is right early in a document, not only what a wrong choice costs.

**Upcycling rival** (`upc_q.sh`, `upc_an.py`, `UPCYCLE=1` in `subj_moe.py`, previous version `subj_moe_v33.py`; started 11-30 16:05, about 3 hours per learning rate). The fairest per-token MoE rival: start from the same 30,000-step dense general model the subject experts came from, copy its feed-forward layer into 8 experts with a fresh per-token router ("sparse upcycling"), and train +60,000 mixed steps, lr 1e-3 then 3e-4. The expert output is multiplied by 1 + p − p (value 1, router gradient as usual) so the copied model is unchanged at the start: it scores 3.8605 / 3.880, exactly the dense model. Same start, same training, same text; the only difference from the subject experts is how the copy is chosen (per token by a learned router on mixed text, against per document by subject) and what is copied (feed-forward only, against the whole model). Inference time as MoE 8 (9.6 / 5.4 µs, CPU ×1 / GPU ×16); stored 2.3M. Written before running: the upcycled MoE lands near the from-scratch MoE 8, 3.56–3.63, so dense subject experts (3.564) tie it or win by up to 0.07.

Result (11-30 23:00), `runs/upc_an.log`: upcycled MoE 8 **3.672** at lr 1e-3 (3.683 at lr 3e-4, so the learning rate is not the cause), worse than predicted (prediction failed). It beats the dense generalist by 0.101 ± 0.002 (8 of 8 subjects) but loses to MoE 8 from scratch (90,000 MoE steps) by 0.113 ± 0.003 (0 of 8). Dense subject experts beat it by **0.108 ± 0.006 on 8 of 8 subjects** and are faster (6.6 / 2.0 against 9.6 / 5.4 µs/token, CPU ×1 / GPU ×16), but store 7.2M against its 2.3M. MoE-8 subject experts beat it by 0.249 ± 0.006 (18.2M stored). From the same start with the same steps, copying the general model and training the copies as a per-token MoE gets about half the gain of copying it per subject (0.10 against 0.21). Possible reason it trails the from-scratch MoE 8 (untested): the 8 copies start identical, and top-1 with output ×1 gives them little push to separate; standard upcycling uses top-2 with weighted outputs.

**Techniques to keep (noted at the user's request, 11-30).** Two ways subject experts can beat a per-token MoE without more room, i.e. at equal stored weights, where the per-token MoE can in principle imitate subject routing and so can never lose on loss per training step:

1. **Equal training time, not equal steps.** Subject experts are cheaper per step (one dense or small-MoE model per document, no routing shuffle) and train on separate machines with no communication. At equal storage, MoE-8 subject experts tie MoE 88 step for step (3.423 against 3.413) but run about 3× faster on CPU (9.6 against 31 µs/token), so in the same wall-clock budget they get about 3× more training. Untested: compare at equal wall-clock training time, not equal steps.
2. **Modular updates.** A subject can be added, retrained or removed by touching one expert; the others cannot be disturbed. A per-token MoE trained further on new text shares every expert across subjects, so it can forget old subjects. Untested here: add a 9th subject, or update one subject's data, and measure the change on the other eight for both designs.

**Queued: equal training time** (`eqt_q.sh`, `eqt_budget.py`, `eqt_an.py`; queued 11-30 17:00, runs after `capmid_q.sh` and `upc_q.sh` so the speed measurement is on an idle machine). The equal-storage comparison so far gave both sides the same steps: MoE-8 subject experts 3.423 against MoE 88 3.413. Here both get the same training time from scratch instead. (1) Seconds per training step, measured alone from 2,000-step runs: MoE 88, MoE 8 and one MoE-8 subject expert. (2) MoE 88's time = 90,000 × its step time; the subject route spends 30,000 MoE-8 steps on its base and the rest on 8 experts, n = (90,000 t88 − 30,000 t8) / (8 t_sub) own-subject steps each. (3) Train them (lr 1e-3, same flags as the 7,500-step experts) and compare with MoE 88 on the same 1,024 windows. Arithmetic per word is equal (top-1, same expert width), so any time advantage is overhead: weights touched per batch, group sizes, padding in our dispatch code. Training logs run two at a time suggest a ratio of about 1.4 (MoE 88 0.13–0.19 s/step against MoE 8 0.09–0.13), far below the 3–6× at inference, which would give about 12,000 steps per expert (2.0–2.8 passes over each subject's text, against 1.3–1.7 at 7,500). Written before running: with a ratio near 1.4, the experts move from 0.010 behind to between level and 0.03 ahead; a ratio above 2 would give a clearer lead. Caveat for the write-up: the time ratio depends on our implementation, and the real training advantage at scale (experts train on separate machines with no communication) cannot be measured on one laptop.

Measured 12-01 00:46 (`runs/eqt_budget.log`, each run alone, on AC): s/step MoE 88 0.1087, MoE 8 0.0328, MoE-8 subject expert 0.0340, ratio **3.31** (the 1.4 from shared-machine logs was wrong; alone, the ratio matches inference). Budget: MoE 88 9,787 s; subject route 985 s base + 8 × **32,402 steps** (8,802 s). That is 66M tokens per expert, 5.5–7.5 passes over each subject's text (MoE 88: 2.1 passes over all text), so repeating text may limit the gain. Started 00:46, two at a time, about 33 min per pair; done about 03:00.

Result (12-01; `runs/eqt_an.log`, rerun by hand after a file-name bug in `eqt_an.py`): MoE-8 subject experts given MoE 88's training time **3.311, better than MoE 88 (3.413) by 0.102 ± 0.006 on 8 of 8 subjects** (at batch 16; about +0.04 at batch 64 and +0.015 at 256, see the batch-size speed test below), at the same stored weights (18.2M against 18.0M) and 3× faster inference (9.6 against 31 µs/token, CPU ×1). Prediction (ratio above 2 gives a clearer lead) held, by more than expected. Against the same experts at 7,500 steps: better by 0.112 ± 0.003 (8/8), so 5.5–7.5 passes over each subject's text did not stop the gain (history, the smallest subject, gained 0.122). How to state it: at equal steps the two tie (3.423 against 3.413); the whole lead comes from each subject-expert step being 3.3× cheaper in our code, which buys 4.3× more steps per expert. That ratio depends on our implementation; arithmetic per word is equal, and the cost gap is MoE 88 touching 11× more expert weights per batch in 88 small groups.

**Queued 12-01: batch-size speed test** (`spd_q.sh`, `spd_an.py`; started 20:13 after `fconf_q.sh` on an idle machine, on battery, power state in `runs/spd_power.log`). The equal-time lead rests on a MoE 88 training step costing 3.31× a MoE-8 step at batch 16; at equal steps the two tie. This measures the same three step times (MoE 88, MoE 8, one MoE-8 subject expert; flags as in `eqt_q.sh`) at batch 16, 64 and 256, over steps 500–999 of 1,000. `spd_an.py` turns each ratio into steps per expert and a rough lead, interpolating in log steps between the two measured expert results (7,500 steps 3.423; 32,402 steps 3.311); the batch-16 reference gives back +0.102. Written before running: ratio about 2–2.5 at batch 64 and 1.3–1.8 at batch 256, i.e. a lead of roughly +0.06–0.08 and +0.02–0.05. If the ratio stays above 2 at batch 256, the equal-time lead holds across batch sizes in our code; if it falls near 1, the lead is a small-batch effect and the report should lead with the equal-compute result (a tie).

**First try not usable** (`runs/spd_an.log`, 20:13–20:47, on battery). Its own batch-16 control did not reproduce the reference: MoE 8 took 0.067 s/step against 0.033 (MoE 88 0.118 against 0.109), and MoE 8 slowed within the run (0.045 s/step over steps 0–500, 0.067 over 500–999), so something other than the model set the pace. Its ratios (1.78, 1.62, 1.14 at batch 16, 64, 256) are not evidence either way. **Repeated** (`spd2_q.sh`, `spd2_an.py`; runs after `grpmax_q.sh`, waits for AC power like the reference): each configuration twice in reversed order, fastest kept, batch-16 ratio checked against 3.31. Predictions unchanged.

Result (12-01 23:29, `runs/spd2_an.log`). Validity check passed: at batch 16 the ratio came back **3.20** (reference 3.31; MoE 88 0.108 s/step, MoE 8 0.034), repeats within 1%. Ratio MoE 88 / MoE 8 and rough equal-time lead over MoE 88:

| Batch | MoE 88 / MoE 8 | Steps per expert | Rough lead |
|---|---|---|---|
| 16 | 3.20 | 30,900 | +0.098 |
| 64 | 1.56 | 13,800 | +0.037 |
| 256 | 1.36 | 10,400 | +0.015 |

Batch 64 prediction (2–2.5) failed; batch 256 (1.3–1.8) held. The time advantage is mostly per-step overhead that larger batches spread out, so the equal-time lead is a small-batch result in our code: about a third of it is left at batch 64 and a sixth at 256. Batch-256 caveat: the charger came off after its first MoE 8 run, and MoE 88's two repeats differ by 27% (0.60 on AC, 0.47 on battery); the faster is kept, so if anything the 256 ratio is understated. The report should lead with the equal-compute tie and give the equal-time lead with its batch size.

**Queued 12-01: inference time at bigger batches** (`bdepth_q.sh` part 1, `bench_time.py` with `BB=1,16,64,256`, `bench_bs_an.py`; GPU and CPU, idle machine on AC, after `spd2_q.sh`). The "about 3× faster than MoE 88" inference claim was measured at batch 1 and 16. Arithmetic per word is the same for dense, MoE 8 and MoE 88 (top-1, same expert width), so any gap is overhead and may shrink with batch as the training gap does. The gather implementation is skipped above batch 16 (it copies two weight matrices per token, several GB at batch 64 and up).

Result (12-02, `runs/bench_bs_an.log`; µs per token, faster implementation of each MoE; MoE 88 / MoE 8 in brackets):

| Batch | GPU dense 384 | GPU MoE 8 | GPU MoE 88 | CPU dense 384 | CPU MoE 8 | CPU MoE 88 |
|---|---|---|---|---|---|---|
| 1 | 13.5 | 67.2 | 61.2 (0.91) | 6.5 | 9.9 | 30.7 (3.10) |
| 16 | 2.1 | 5.1 | 29.4 (5.73) | 4.5 | 5.0 | 8.8 (1.76) |
| 64 | 2.0 | 2.9 | 9.0 (3.07) | 4.6 | 5.0 | 6.9 (1.36) |
| 256 | 1.8 | 2.1 | 3.8 (1.79) | 4.6 | 4.8 | 5.6 (1.17) |

The "about 3× faster" inference claim holds only for single sequences on CPU and batch 16–64 on GPU. As with training, the gap is overhead and shrinks with batch: 1.8× on GPU and 1.2× on CPU at batch 256. On GPU at batch 1 both MoEs cost the same (per-call overhead dominates). At batch 256 MoE 8 costs 1.05–1.2× dense 384 per token. The report should quote speed with its batch size and device.

**Does subject routing lead early in training? (12-01, no new runs.)** Hypothesis from the user: with few steps, a model that is handed subject routing should beat one that must learn its routing. Checked on the training curves of runs we already had, same size, same steps, same data stream, label fed to both (train loss on mixed batches, averaged over step bands; gap = subject design minus flat 88-expert MoE). Mixed (40 shared + 6 private per subject, `LONG_mixed` against `LONG_flat`): +0.006 (steps 500–1,500), +0.015, +0.019, +0.021, +0.017, +0.028 (20,000–30,000). All-subject groups (`OGRP88_s0`, its own 10,000-step schedule): +0.056, +0.098, +0.087, +0.075. Never ahead at any point; Phase 2 (full size, 3,000 steps) lost by 0.28. Refuted on our data. Reason: early training learns what all subjects share (common words, grammar), and splitting by subject gives each expert an eighth of the data for it; a per-token router finds useful splits (by kind of word) within a few hundred steps. Subject experts pay off late, once a model is out of room, and a larger model is out of room later, so short training of a large model is the worst case for them, not the best.
