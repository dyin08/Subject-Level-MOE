# Replication: subject experts beat a per-token MoE by +0.046 nats when subjects disagree (3 of 3 seeds), and a top-2 per-token MoE by +0.009

Davin Yin, 2026-12-10. Repo `dyin08/Subject-Level-MOE`, verified at commit `3f2f994`. All paths below are inside `subj/`.

## The result: +0.046 against the best per-token MoE, +0.073 against the size-matched one

Validation loss in nats per token, lower is better. Gaps are rival minus subject-level model, so + means the subject-level model is better.

| Seed | Per-token MoE | Per-token MoE + shared expert | Walls + shared expert | Gap to per-token MoE | Gap to per-token MoE + shared expert | Subjects won |
|---|---|---|---|---|---|---|
| 0 | 3.872 | 3.900 | 3.833 | +0.039 | +0.067 | 8 of 8 |
| 1 | 3.900 | 3.926 | 3.860 | +0.040 | +0.066 | 8 of 8 |
| 2 | 3.881 | 3.909 | 3.822 | +0.059 | +0.087 | 8 of 8 |
| Mean | 3.884 | 3.911 | 3.838 | +0.046 | +0.073 | 24 of 24 |

| Comparison | Mean | Seed s.d. | t (2 df) | p | 95% interval |
|---|---|---|---|---|---|
| Walls + shared expert vs per-token MoE | +0.046 | 0.011 | 6.99 | 0.020 | +0.018 to +0.074 |
| Walls + shared expert vs per-token MoE + shared expert | +0.073 | 0.012 | 10.63 | 0.009 | +0.043 to +0.102 |

Within a seed the standard error of a gap is 0.002 to 0.003 (1,024 paired windows).

Prediction, written in `plan4_q.sh` before seeds 1 and 2 ran: the walled model beats the per-token MoE + shared expert on every seed, mean +0.05 ± 0.02. It did on every seed, and the mean landed 0.003 above the band.

## Top-2 rival: +0.009, four fifths of the gain is the second expert pass

Plan 14 (registered 12-10 20:06, `conflict_rep_an.py`, `runs/plan14_an.log`) adds a per-token MoE with 33 experts and top-2 routing: 19,026,432 weights against the walls' 19,026,944, two expert passes per token each. Same data, batches and windows. These runs use `BUCKET=1` (fixed expert shapes, same arithmetic; `test_top2.py`).

| Seed | Top-2 per-token MoE | Walls + shared expert | Gap | Subjects won | New targets | Repeated targets |
|---|---|---|---|---|---|---|
| 0 | 3.850 | 3.833 | +0.017 | 8 of 8 | +0.023 | +0.005 |
| 1 | 3.859 | 3.860 | −0.001 | 5 of 8 | +0.018 | −0.028 |
| 2 | 3.833 | 3.822 | +0.011 | 6 of 8 | −0.007 | +0.030 |
| Mean | 3.847 | 3.838 | +0.009 | 19 of 24 | +0.011 | +0.002 |

Seed s.d. 0.009, t = 1.64 on 2 df, p = 0.24, 95% interval −0.014 to +0.031. Registered: walls beat top-2 on every seed by +0.015 to +0.05. Failed. Top-2 beats the plain per-token MoE by +0.037.

## Three arms, one model, one label

Every arm is the same 2-layer transformer with a 32-expert MoE in place of each feed-forward layer. Every arm is told the subject: a learned subject embedding is added to the input (`--cl_embed lab8`).

| Arm | Who picks the expert | Shared expert | Weights | Expert passes per token per layer | Switches |
|---|---|---|---|---|---|
| Per-token MoE | Router, 1 of 32 | No | 18,502,144 | 1 | none |
| Per-token MoE + shared expert | Router, 1 of 32 | Yes | 19,026,432 | 2 | `SHEXP=512` |
| Walls + shared expert | Label picks the subject's 4 experts, router picks 1 of the 4 | Yes | 19,026,432 | 2 | `SHEXP=512 --route group --n_clusters 8` |

The second and third arms are identical in weights and compute. They differ only in the walls.

| Setting | Value |
|---|---|
| Layers / width / heads | 2 / 256 / 4 |
| Context / batch | 256 / 24 |
| Experts | 32, hidden 512, top-1 |
| Shared expert | One feed-forward layer, hidden 512, on every token, added to the routed expert's output |
| Steps | 9,000 |
| Optimiser | AdamW, lr 1e-3, weight decay 0.1, betas 0.9 and 0.95, gradient clip 1.0 |
| Schedule | 200 warm-up steps, then cosine to 10% of the peak |
| Router balance loss | Weight 0.01 |
| Training batches | Half single-subject windows, half spliced from several subjects (segments of 96 tokens on average, 16 at least) |
| Seeds | 0, 1, 2 |

## Data: Stack Exchange, 8 subjects, with a per-subject token shuffle

**Source.** Hugging Face dataset `flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl`, commit `5ce5373dcaed72457e1b61860d7368dca0f10179`. Each line is a question (title and body) and its best-voted answer. Ten sites, 293 MB. `prep.py` needs all ten: it trains the tokenizer on a sample from each.

| Subject | Site file | Training tokens | Validation tokens |
|---|---|---|---|
| math | `mathoverflow.net.jsonl.gz` | 12,000,000 | 367,437 |
| physics | `physics.stackexchange.com.jsonl.gz` | 12,000,000 | 299,832 |
| biology | `biology.stackexchange.com.jsonl.gz` | 10,337,914 | 284,929 |
| chemistry | `chemistry.stackexchange.com.jsonl.gz` | 12,000,000 | 306,696 |
| cs | `cs.stackexchange.com.jsonl.gz` | 12,000,000 | 302,542 |
| law | `law.stackexchange.com.jsonl.gz` | 9,994,018 | 324,844 |
| history | `history.stackexchange.com.jsonl.gz` | 8,781,691 | 454,971 |
| cooking | `cooking.stackexchange.com.jsonl.gz` | 9,148,416 | 211,580 |
| (tokenizer only) | `music.stackexchange.com.jsonl.gz`, `philosophy.stackexchange.com.jsonl.gz` | | |

**Tokenised text.** `prep.py` shuffles each site's documents (seed 0), holds out 500 documents for validation and 500 for test, trains one byte-level BPE tokenizer with 4,096 tokens, and writes `data/{subject}_{train,val,test}.npy` as token streams with documents separated by id 0.

**Subject labels.** `mk_lab8.py` writes `clusters/lab8_{subject}_{split}_tok.npy`: one id per token, the subject's index (0 math to 7 cooking).

**The shuffle.** `CONFLICT=3796` gives each subject its own fixed permutation of token ids 300 to 4,095. That is 3,796 ids and 61.9% of training tokens. It is applied when the data is loaded, to training and validation alike, so no extra files are needed. The same context then calls for a different next token in each subject.

```python
# subj_moe.py, lines 140-145
_CONF = int(os.environ.get("CONFLICT", "0"))
def load(s, split):
    a = _load0(s, split)
    if _CONF:
        m = np.arange(V); m[300:300 + _CONF] = 300 + np.random.default_rng(1000 + SUBJ.index(s)).permutation(_CONF); a = m[a]
    return a
```

**Fingerprints of my files** (first 16 hex digits of the SHA-256):

| File | Training | Validation |
|---|---|---|
| math | `aad2cb2a402170ad` | `ac39b8e4d32d9f9e` |
| physics | `df18b72f8f969dfe` | `20c4c62c38a1eb3f` |
| biology | `8493d0a81b0956c4` | `ec0ce4320ef68229` |
| chemistry | `87caa6998bbd4d85` | `374626ea3a66465c` |
| cs | `6af12f16a32aed87` | `d0a8d27a203b2f5e` |
| law | `ae1e315f7a93bf65` | `bfa5962cb0398821` |
| history | `ffee2f72f70d5348` | `1877699180aade06` |
| cooking | `51f1faaa848e735d` | `f22ba82f5758d4e7` |
| `data/tokenizer.json` | `1411b76aad6bdf8c` | |

Raw files: `cooking.stackexchange.com.jsonl.gz` is `c257fa52…0084762` and `mathoverflow.net.jsonl.gz` is `5a910bbf…a2b9bfe5`, the same hashes the dataset page lists.

## Code: five files

| File | Role |
|---|---|
| `prep.py` | Tokenizer and token streams from the raw files |
| `mk_lab8.py` | Subject-label files |
| `subj_moe.py` | Model, training, evaluation, per-token loss export |
| `conflict_rep.sh` | The 9 runs and their scoring, in one command |
| `conflict_rep_an.py` | The two tables above from per-token losses |

The walls and the shared expert are a few lines of `subj_moe.py`. Shown here without the other options on those lines:

```python
# MoE.forward, lines 264-273: walls. labels = each token's subject; experts 0-3 belong to subject 0, 4-7 to subject 1, ...
gs = args.experts // NCL                                   # 32 experts / 8 subjects = 4
_e = torch.arange(args.experts, device=h.device)
logits = logits.masked_fill((_e // gs) != s.rid[..., None], float("-inf"))   # the router sees only its subject's experts
idx = logits.softmax(-1).argmax(-1)                        # top-1 within the group

# MoE.__init__ and forward, lines 240-241 and 309: always-on shared expert (SHEXP=512)
s.shw1 = nn.Parameter(torch.randn(d, 512) / math.sqrt(d)); s.shw2 = nn.Parameter(torch.randn(512, d) / math.sqrt(512))
return out * gate + F.gelu(h @ s.shw1) @ s.shw2, aux, idx   # routed expert plus shared expert

# LM, lines 820 and 857: the subject label as an input embedding, in every arm
s.clemb = nn.Embedding(256, args.d); nn.init.zeros_(s.clemb.weight)
h = s.emb(x) + s.pos(...) + s.clemb(labels)
```

## Run it: four commands, about 7 hours on an M3 laptop

Python 3.12.4, torch 2.12.0, numpy 1.26.4, scipy 1.13.1, tokenizers 0.23.3. I ran on the Apple GPU (MPS). `DEV=cuda` or `DEV=cpu` selects another device.

Get the code:

```bash
git clone git@github.com:dyin08/Subject-Level-MOE.git
```

```bash
cd Subject-Level-MOE/subj
```

Download the ten raw files (293 MB):

```bash
mkdir -p raw && for s in mathoverflow.net physics.stackexchange.com biology.stackexchange.com chemistry.stackexchange.com cs.stackexchange.com law.stackexchange.com history.stackexchange.com cooking.stackexchange.com music.stackexchange.com philosophy.stackexchange.com; do curl -L -o raw/$s.jsonl.gz https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl/resolve/5ce5373dcaed72457e1b61860d7368dca0f10179/$s.jsonl.gz; done
```

Build the tokenizer, the token streams and the labels:

```bash
python3 prep.py
```

```bash
python3 mk_lab8.py
```

Check the build against the fingerprints above:

```bash
shasum -a 256 data/tokenizer.json data/*_val.npy data/*_train.npy
```

Train and score all nine runs. Outputs go to `rep/`. Finished runs are skipped, so the script can be restarted.

```bash
bash conflict_rep.sh
```

The seed 0 runs took 31 to 54 minutes each on an M3 MacBook under an 8 GB GPU memory cap. One seed alone: `SEEDS="0" bash conflict_rep.sh`.

The script runs these three commands per seed `$s`, then scores each checkpoint:

```bash
export CONFLICT=3796 UNPAD=3 EVAL_BS=8
M="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 32 --cl_embed lab8"
# per-token MoE
python3 subj_moe.py $M --steps 9000 --seed $s --save rep/ckpt/fx32l2_flat_c3796_s$s.pt
# per-token MoE + shared expert
SHEXP=512 python3 subj_moe.py $M --steps 9000 --seed $s --save rep/ckpt/fx32l2sh_flat_c3796_s$s.pt
# walls + shared expert
SHEXP=512 python3 subj_moe.py $M --route group --n_clusters 8 --steps 9000 --seed $s --save rep/ckpt/fx32l2sh_groups_c3796_s$s.pt
# scoring, same flags as the run that made the checkpoint
python3 subj_moe.py $M [arm flags] --eval_seqs 128 --load rep/ckpt/NAME.pt --tokloss_out rep/tokloss/NAME.npz
```

`UNPAD` and `EVAL_BS` lower memory and leave the losses unchanged.

## Two checks that cost minutes

**The table from my saved losses, in seconds.** The per-token validation losses of all nine runs are in the repo (`tokloss/fx32l2*_c3796_s*.npz`). No data or training is needed. This checks the analysis:

```bash
python3 conflict_rep_an.py
```

**One training step per arm, 8 minutes per seed on CPU.** This checks the setup: if the data, labels, code and seeds match mine, the first line of each log in `rep_smoke/logs/` shows these losses:

```bash
STEPS=1 EVAL=2 DEV=cpu OUT=rep_smoke SEEDS="0 1 2" bash conflict_rep.sh
```

| Loss at step 0 | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Per-token MoE | 8.3721 | 8.3709 | 8.3641 |
| Per-token MoE + shared expert | 8.3627 | 8.3545 | 8.3765 |
| Walls + shared expert | 8.3637 | 8.3551 | 8.3737 |

I ran this check for seed 1 on CPU against the original GPU runs: all three match to the fourth decimal, and the weight counts match.

## Scoring: 1,024 paired windows, then a t interval over seeds

- **Windows.** 128 evenly spaced, non-overlapping windows of 257 tokens from each subject's validation stream, shuffled ids included. 1,024 windows, 262,144 targets. Every arm and seed is scored on the same windows.
- **Gap within a seed.** Per-window mean loss of the rival minus that of the walled model, averaged over windows. The standard error is over windows.
- **Subjects won.** The mean gap over a subject's 128 windows is above zero.
- **New and repeated targets.** A target is repeated if the same token already appeared earlier in its window.
- **Across seeds.** Mean of the three per-seed gaps, t on 2 degrees of freedom, two-sided p, 95% interval.

`conflict_rep_an.py` prints this on my saved losses:

```
seed 0: 1024 windows x 256 targets | loss: plain 3.8716, per-token + shared 3.8997, walls + shared 3.8332
  walls + shared expert vs plain per-token MoE           +0.0385 ± 0.0026 (8/8 subjects) | new +0.0950 ± 0.0026 | repeated -0.0351 ± 0.0039
  walls + shared expert vs per-token MoE + shared expert +0.0665 ± 0.0020 (8/8 subjects) | new +0.0627 ± 0.0024 | repeated +0.0701 ± 0.0030
seed 1: 1024 windows x 256 targets | loss: plain 3.9001, per-token + shared 3.9258, walls + shared 3.8602
  walls + shared expert vs plain per-token MoE           +0.0399 ± 0.0025 (8/8 subjects) | new +0.1113 ± 0.0028 | repeated -0.0537 ± 0.0039
  walls + shared expert vs per-token MoE + shared expert +0.0656 ± 0.0020 (8/8 subjects) | new +0.0843 ± 0.0024 | repeated +0.0404 ± 0.0029
seed 2: 1024 windows x 256 targets | loss: plain 3.8807, per-token + shared 3.9086, walls + shared 3.8220
  walls + shared expert vs plain per-token MoE           +0.0588 ± 0.0022 (8/8 subjects) | new +0.0961 ± 0.0026 | repeated +0.0067 ± 0.0034
  walls + shared expert vs per-token MoE + shared expert +0.0866 ± 0.0022 (8/8 subjects) | new +0.0621 ± 0.0024 | repeated +0.1162 ± 0.0036

3 seeds, walls + shared expert vs plain per-token MoE: mean +0.0457 | new +0.1008 | repeated -0.0274 | subjects won 24/24
    seed s.d. 0.0113, t = 6.99 on 2 df, p = 0.020, 95% interval +0.0176 to +0.0738
    by subject (mean over seeds): math +0.044, physics +0.050, biology +0.023, chemistry +0.041, cs +0.039, law +0.054, history +0.045, cooking +0.069
3 seeds, walls + shared expert vs per-token MoE + shared expert: mean +0.0729 | new +0.0697 | repeated +0.0756 | subjects won 24/24
    seed s.d. 0.0119, t = 10.63 on 2 df, p = 0.009, 95% interval +0.0434 to +0.1024
    by subject (mean over seeds): math +0.073, physics +0.075, biology +0.079, chemistry +0.079, cs +0.074, law +0.067, history +0.064, cooking +0.072
```

**Reproduction and replication.** Seeds 0–2 reproduce my runs. Seeds 3–5 are an independent replication: `SEEDS="3 4 5" bash conflict_rep.sh`, then `python3 conflict_rep_an.py rep/tokloss`. Either passes if the walled model beats both rivals on every seed and the 3-seed 95% interval against the plain per-token MoE lies above zero. Training on a GPU is not bit-exact, so the digits will move. Identical settings rerun on the tiny model moved by about 0.004.

## Two supporting results on the same data

**Without the shared expert the walls lose by 0.053 (seed 0).** They gain +0.046 on new targets and lose 0.179 on repeated ones: each subject relearns copying from an eighth of the data. The run is the walled arm with `SHEXP` unset. Saved losses: `tokloss/fx32l2_groups_c3796_s0.npz` against `tokloss/fx32l2_flat_c3796_s0.npz`.

**The gain grows with the number of ids shuffled.** Tiny model (2 layers, width 128, context 128, 88 experts, 11 per subject), walls without a shared expert against the per-token MoE, 10,000 steps, losses on 32 windows per subject:

| Ids shuffled | Per-token MoE | Walls | Gap | Seeds |
|---|---|---|---|---|
| 0 | 3.907 | 4.071 | −0.164 | 1 |
| 100 | 4.096 | 4.150 | −0.054 | 1 |
| 500 | 4.334 | 4.297 | +0.037 | 1 |
| 1,000 | 4.441 | 4.384 | +0.057 | 1 |
| 2,000 | 4.555, 4.567, 4.545 | 4.513, 4.450, 4.474 | +0.077 | 3 |

```bash
T="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --seed 0 --out rep/dose.jsonl"
for n in 0 100 500 1000 2000; do
  CONFLICT=$n python3 subj_moe.py $T --tag flat_$n
  CONFLICT=$n python3 subj_moe.py $T --route group --n_clusters 8 --tag walls_$n
done
```

Each run appends one JSON row to `rep/dose.jsonl`; the loss is its `loss_nat` field. My rows are in `runs/conf.jsonl` (tags `D100_*`, `D500_*`, `D1000_*`, `X88L_s*`, `XGRP88_s*`, `OGRP88_s0`) and `runs/bt7.jsonl` (`F88L_s0`).
