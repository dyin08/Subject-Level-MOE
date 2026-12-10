# Subject-level experts: +0.07 to +0.28 nats at equal time and loaded memory, a tie at equal disk

Davin Yin, CS2420 Group 9. Report section, updated 12-10. Evidence: `summary.md`. Theory and registered predictions: `theory.md`. Plan and bar: `plan.md`.

## The question

A per-token Mixture-of-Experts picks experts for every token. A subject-level MoE picks one set of weights per document, by its subject. I asked when the subject-level design is clearly better: more accurate at the same inference time, or as accurate and faster.

## Setup

| Item | Setting |
|---|---|
| Data | Stack Exchange, 8 subjects; Wikipedia, 8 languages |
| Vocabulary | 4,096 tokens |
| Tiny model | 2 layers, width 128, context 128, batch 16 |
| Full-width model | 2 layers, width 256, context 256, batch 24 |
| Per-token rivals | MoE 8 (2.28M weights), MoE 88 (18.0M weights) |
| Subject label | Fed to every arm as an embedding |
| Metric | Validation cross-entropy (nats per token) |

The subject recipe follows Branch-Train-Merge. A per-token MoE trains 30,000 mixed steps. The generalist then trains 60,000 more mixed steps. Each subject instead gets a copy of the 30,000-step model, trained 7,500 steps on its own text. Both arms take 90,000 steps in total.

Three costs are held equal: time per token, weights loaded to serve one document, and training steps. Disk is not: eight copies take eight times the storage. With fixed-capacity dispatch MoE 88 runs at 1.00–1.07× the time per token of MoE 8 at batch 16 and above.

I count a result as clearly better at +0.03 nats on at least 7 of 8 subjects, on two seeds, with the prediction written before the run. Seed noise is about 0.01. Every comparison is paired per validation window; a positive gain means the subject-level design is better.

## Claim A: subject copies win by +0.07 to +0.28 at equal time and loaded memory

| Base | Data | Generalist | Subject copies | Gain | Subjects | Seeds | Registered |
|---|---|---|---|---|---|---|---|
| MoE 8 | Stack Exchange | 3.558 | 3.420 | +0.139 | 8 of 8 | 2 | +0.10 to +0.17 |
| MoE 88 | Stack Exchange | 3.415 | 3.324 | +0.090 | 8 of 8 | 2 | +0.03 to +0.12 |
| MoE 8 | Wikipedia | 3.341 | 3.059 | +0.282 | 8 of 8 | 1 | +0.10 to +0.30 |
| MoE 8, full width | Stack Exchange | 3.120 | 3.050 | +0.070 | 8 of 8 | 2 | +0.04 to +0.10 |

Each prediction held inside its band.

The strongest rival at equal loaded memory is MoE 88 cut down per subject. I keep each subject's 8 most-used experts per layer and retrain the cut with the same recipe and steps. The MoE-8 copies beat it by +0.027, on all 16 subject–seed pairs.

**The gain shrinks as the base gets stronger.** Dense copies gain +0.209, MoE-8 copies +0.139, MoE-88 copies +0.090. The fitted gain law gives +0.087 for MoE 88.

**It grows when the groups share less.** Languages share less than subjects: routing agrees with the language far more than with the subject (NMI 0.21–0.27 against 0.01–0.06). The language gain is twice the subject gain on the same base.

**It grows when the generalist is out of room.** The subject gain rose from 0.05 to 0.21 as the generalist trained past its capacity. MoE 8 sees 81 training tokens per weight here.

**Most of the gain is on new words.** On MoE 88, targets not yet seen in the window gain +0.114 and +0.116; repeated targets gain +0.031 and +0.059. On Wikipedia the split is +0.357 against +0.128.

### The word table carries most of the gain

Which part of a copy matters? From the 90,000-step MoE 8 generalist, I train one part per subject for 2,500 own-subject steps and freeze the rest. The rival is the generalist with 20,000 more mixed steps.

| Part | Private weights per subject | Gain | Share of full copy | Registered |
|---|---|---|---|---|
| Full copy | 2.28M | +0.102 | 100% | +0.08 to +0.14 |
| Trunk (word table + attention) | 0.71M | +0.065 | 63% | +0.05 to +0.10 |
| Experts | 1.57M | +0.059 | 58% | +0.02 to +0.06 |
| Word table | 0.52M | +0.048 | 47% | +0.04 to +0.09 |
| Attention | 0.13M | −0.008 | | 0 to +0.03 |

Four of five predictions held. Per private weight, the word table is worth twice the experts. The trunk at full width is in the full-width table below.

### Without the label a blend keeps 97% of the gain at both widths

Nobody is told the subject. Each copy is fed its own label; the generalist is fed a label guessed from the text so far. All 8 copies and the generalist run on the first n tokens. Each gets weight in proportion to how well it predicted those tokens, and the blend serves them. At token n the most likely model takes over alone. The settings are picked on even windows and reported on odd ones.

| Tokens blended (n) | Hard chooser | Blend | Blend vs MoE 8, guessed label | Blend vs MoE 88, guessed label | Extra compute per document |
|---|---|---|---|---|---|
| 32 | 27%, 27% | 74%, 65% | +0.142, +0.139 (8 of 8) | +0.006, +0.002 (3 of 8) | 40% |
| 64 | 17%, 19% | 97%, 97% | +0.175, +0.187 (8 of 8) | +0.038, +0.050 (7 of 8) | 80% |

Each cell gives seed 0, then seed 1; percentages are the share of the told gain kept. A hard chooser that serves the generalist until it commits keeps only 27%. It loses the first tokens, where a wrong guess at the subject costs most, and a wrong copy costs 0.5–1.6 nats. The blend never pays that price in full.

At n 64 label-free subject copies beat MoE 88 by +0.04 to +0.05 on 7 of 8 subjects, on both seeds. The price is 80% more compute per document (documents average 638 tokens) and all 9 models for the first 64 tokens. After that one copy serves the document.

At full width the blend needs twice the tokens. My registered prediction was 75–100% kept at the n picked on even windows. It picked 128 on both seeds and kept 97% and 91%.

| Tokens blended (n) | Hard chooser | Blend | Blend vs generalist told the subject | Blend vs generalist, guessed label | Extra compute per document |
|---|---|---|---|---|---|
| 32 | 8%, 10% | 40%, 39% | +0.029, +0.029 (8 of 8) | +0.068, +0.067 (8 of 8) | 40% |
| 64 | 11%, 16% | 70%, 73% | +0.051, +0.054 (8 and 7 of 8) | +0.090, +0.092 (8 of 8) | 80% |
| 128 | 2%, −4% | 97%, 91% | +0.071, +0.068 (8 of 8) | +0.110, +0.106 (8 of 8) | 161% |

Each cell gives seed 0, then seed 1. At n 128 the label-free copies beat even the generalist told the true subject, by +0.071 and +0.068 on 8 of 8.

### At full width the copies gain +0.070 on two seeds and the trunk keeps half

| Arm | Private weights per subject | Gain | Subjects | Seeds | Registered |
|---|---|---|---|---|---|
| Full copy, seed 0 | 5.91M | +0.069 | 8 of 8 | 1 | +0.04 to +0.10 |
| Full copy, seed 1 | 5.91M | +0.071 | 8 of 8 | 1 | +0.05 to +0.09 |
| Trunk | 1.71M | +0.035 | 8 of 8 | 1 | 48–78% of the full copy |

All three predictions held. Full width clears the bar on two seeds. The full-width base trains 45,000 mixed steps. The generalist then trains 16,000 more mixed steps at lr 3e-4, the better of two rates on seed 0. Each copy trains 2,000 steps on its own subject, 16,000 in all.

The trunk keeps 50% of the full copy's gain, against 63% on the tiny model. Per private weight it is worth 1.7 times the full copy. Most of the gain is again on new words: +0.093 against +0.042 on repeated ones, averaged over the two seeds.

The gain is half the tiny model's, on a generalist 0.44 nats stronger. That is the direction the gain law gives.

## At equal disk subject structure is worth zero: −0.005

| Comparison | Disk | Gain | Subjects | Seeds |
|---|---|---|---|---|
| MoE-8 copies vs MoE 88 | 18.3M vs 18.0M | −0.005 | 2 and 5 of 8 | 2 |
| Walls from scratch vs per-token MoE | equal | −0.163 to −0.025 | 0 of 8 | 1 to 3 |
| MoE 88 with a subject trunk vs MoE 88 | 23.0M vs 18.0M | +0.024 | 8 of 8 | 1 |
| Team, 104M, best subject design vs per-token rival | equal | +0.0004 to +0.0015 | | 3 |

Per stored weight, a subject split and a token split are worth the same. Walls that make experts private from the first step split shared knowledge eight ways and lose in all four designs I tried. A private trunk on MoE 88 gains +0.024, under the bar before any equal-disk rival is trained, so I dropped the equal-disk claim.

The reason is structural. A per-token MoE told the subject can already represent anything a subject router can (`theory.md`, Proposition 1). On real text the subjects share most of what is learnable: 0.1–0.3% of gradient conflict is between subjects, and about 11% of tokens are subject-specific. Subject-level experts only win once the subject has been learned and the remaining weights are scarce.

![Loss against disk at equal time per token](report_fig_disk.png)

## Claim C: keeping the old model and adding a copy wins by +0.04 on old subjects and +0.10 on the new one

A ninth subject (music) arrives after 10,000 steps on eight subjects with an 88-expert per-token MoE. Every arm gets 1,500 update steps.

| Seed | Keep-and-add, old / music | Best single model, old / music | Lead, old | Lead, music |
|---|---|---|---|---|
| 0 | 3.908 / 4.019 | 3.944 / 4.128 | +0.036 | +0.109 |
| 1 | 3.915 / 4.020 | 3.955 / 4.114 | +0.040 | +0.094 |

Keep-and-add serves the old subjects with the untouched model and music with a copy trained on music only. The best single model that keeps the old subjects is half replay. Training on music alone forgets the old subjects (+0.65). Training only new experts keeps them but loses music by 0.74. The price is twice the disk.

## The team's 104M result is the same tie at equal weights

The team's final design (GCSR-SEM-K10) adds low-rank subject residuals to a 104.8M top-4 MoE on arXiv. At equal total weights it beats the per-token rival by +0.0004 to +0.0015. My equal-disk result is −0.005. Two scales and two corpora give the same answer.

The win in Claim A comes from trading disk for loaded memory. It is largest when the generalist is out of room. My MoE 8 sees 81 training tokens per weight; the team's model sees 2.3. Their null result is what the room effect predicts.

## Related work

- DEMix layers (Gururangan et al., 2022) train domain experts selected by domain at equal inference cost.
- Branch-Train-Merge (Li et al., 2022) branches domain copies from a trained seed model. My recipe is BTM's.
- c-BTM (Gururangan et al., 2023) replaces domain labels with k-means clusters.

My addition is the test against per-token MoEs: the 88-expert base, the carved and retrained rival at equal loaded memory, and the equal-disk tie.
