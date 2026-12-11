# Subject-level experts: +0.07 to +0.29 nats at equal time and loaded memory, a tie at equal disk, +0.046 over top-1 and +0.009 over top-2 routing when subjects disagree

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

## Claim A: subject copies win by +0.07 to +0.29 at equal time and loaded memory

| Base | Data | Generalist | Subject copies | Gain | Subjects | Seeds | Registered |
|---|---|---|---|---|---|---|---|
| MoE 8 | Stack Exchange | 3.558 | 3.420 | +0.139 | 8 of 8 | 2 | +0.10 to +0.17 |
| MoE 88 | Stack Exchange | 3.415 | 3.324 | +0.090 | 8 of 8 | 2 | +0.03 to +0.12 |
| MoE 8 | Wikipedia | 3.340 | 3.053 | +0.287 | 8 of 8 | 2 | +0.10 to +0.30, then +0.25 to +0.31 |
| MoE 8, full width | Stack Exchange | 3.120 | 3.050 | +0.070 | 8 of 8 | 2 | +0.04 to +0.10 |

Each prediction held inside its band. Scored on whole documents instead of windows (1,024 documents, below), the gains are +0.119 and +0.129 on the tiny MoE 8, +0.075 and +0.083 on MoE 88, +0.065 and +0.067 at full width, and +0.288 and +0.310 on Wikipedia articles, 8 of 8 each.

The strongest rival at equal loaded memory is MoE 88 cut down per subject. I keep each subject's 8 most-used experts per layer and retrain the cut with the same recipe and steps. The MoE-8 copies beat it by +0.027, on all 16 subject–seed pairs.

**The gain shrinks as the base gets stronger.** Dense copies gain +0.209, MoE-8 copies +0.139, MoE-88 copies +0.090. The fitted gain law gives +0.087 for MoE 88.

**It grows when the groups share less.** Languages share less than subjects: routing agrees with the language far more than with the subject (NMI 0.21–0.27 against 0.01–0.06). The language gain is twice the subject gain on the same base.

**It grows when the generalist is out of room.** The subject gain rose from 0.05 to 0.21 as the generalist trained past its capacity. MoE 8 sees 81 training tokens per weight here.

**Most of the gain is on new words.** On MoE 88, targets not yet seen in the window gain +0.114 and +0.116; repeated targets gain +0.031 and +0.059. On Wikipedia the split is +0.357 and +0.362 against +0.128 and +0.158.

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

### Without the label a blend keeps 94–101% of the gain per document

Nobody is told the subject. Each copy is fed its own label; the generalist is fed a label guessed from the document so far. All 8 copies and the generalist run on the first n tokens of a document. Each gets weight in proportion to how well it predicted the tokens so far, and the blend serves them. At token n the most likely model takes over alone for the rest of the document.

I score whole documents: the first 128 validation documents of each subject or language, 657 tokens on average on Stack Exchange and 719 on Wikipedia. Extra compute counts the 8 extra models on each document's first n tokens. Settings are picked on even documents and reported on odd ones.

| Model | Tokens blended (n) | Kept | Blend vs generalist told the subject | Extra compute per document |
|---|---|---|---|---|
| Tiny | 32 | 97%, 93% | +0.120, +0.127 (8 of 8) | 39% |
| Tiny | 64 | 99%, 101% | +0.123, +0.138 (8 of 8) | 78% |
| Full width | 32 | 83%, 81% | +0.057, +0.057 (8 of 8) | 39% |
| Full width | 128 | 99%, 94% | +0.069, +0.066 (8 of 8) | 156% |
| Wikipedia | 16 | 35%, 58% | +0.104, +0.186 (6 and 8 of 8) | 18% |
| Wikipedia | 32 | 93%, 94% | +0.279, +0.300 (8 of 8) | 36% |

Each cell gives seed 0, then seed 1; "kept" is the share of the told gain. My registered prediction was 80–100% at n 64 (tiny) and n 128 (full width), with 60% as the falsifier. Three of four landed in the band; tiny seed 1 kept 101%. On Wikipedia I predicted 95–102% at n 32 and at least 90% at n 16. It kept 93–94% at n 32 and failed at n 16. A wrong language costs 3.4 nats per token, 11 to 12 times the gain, so wrong picks on 2–4% of articles undo most of it. Openings tell languages apart less: in an article's first 8 tokens a wrong language costs 2.7 nats, against 4.4 just after.

Committing once one model holds nearly all the weight, instead of at a fixed token, helps when compute is tight. At 18% more compute it keeps 79–91% on Stack Exchange and 70–81% on Wikipedia, against 35–78% for the fixed blend. At 35% it adds nothing (94–102%). I had registered at least 97% at 35% and at least 85% on Wikipedia at 18%; both failed. A model holding 99.9% of the weight is still wrong on 1–3% of Wikipedia articles, so the weights are overconfident.

At 39% more compute, label-free copies beat the generalist that is told the subject, on 8 of 8 subjects at both widths and on both seeds. During those first tokens all 9 models are loaded. A hard chooser that serves the generalist until it commits keeps only 27% on windows: a wrong copy costs 0.5–1.6 nats, and the blend never pays that in full.

**Label-free copies tie MoE 88: −0.007 and +0.008.** Scored on 128-token windows, the tiny blend beat MoE 88 with a guessed label by +0.038 and +0.050 (7 of 8). That protocol restarts the guess in every window, which costs MoE 88 0.049. On whole documents the guess costs it 0.017. At n 64 the blend then ties MoE 88 (5 of 8 on each seed). I had registered +0.02 to +0.05, so this claim fails.

### At full width the copies gain +0.070 on two seeds and the trunk keeps half

| Arm | Private weights per subject | Gain | Subjects | Seeds | Registered |
|---|---|---|---|---|---|
| Full copy, seed 0 | 5.91M | +0.069 | 8 of 8 | 1 | +0.04 to +0.10 |
| Full copy, seed 1 | 5.91M | +0.071 | 8 of 8 | 1 | +0.05 to +0.09 |
| Trunk | 1.71M | +0.035 | 8 of 8 | 1 | 48–78% of the full copy |

All three predictions held. Full width clears the bar on two seeds. The full-width base trains 45,000 mixed steps. The generalist then trains 16,000 more mixed steps at lr 3e-4, the better of two rates on seed 0. Each copy trains 2,000 steps on its own subject, 16,000 in all.

The trunk keeps 50% of the full copy's gain, against 63% on the tiny model. Per private weight it is worth 1.7 times the full copy. Most of the gain is again on new words: +0.093 against +0.042 on repeated ones, averaged over the two seeds.

The gain is half the tiny model's, on a generalist 0.44 nats stronger. That is the direction the gain law gives.

## At equal disk subject structure buys nothing: −0.005 on Stack Exchange, +0.005 on Wikipedia

| Comparison | Disk | Gain | Subjects | Seeds |
|---|---|---|---|---|
| MoE-8 copies vs MoE 88, Stack Exchange | 18.3M vs 18.0M | −0.005 | 2 and 5 of 8 | 2 |
| Same, whole documents | 18.3M vs 18.0M | −0.026, −0.014 | 2 and 3 of 8 | 2 |
| MoE-8 copies vs MoE 88, Wikipedia | 18.3M vs 18.0M | −0.008, +0.019 | 2 and 7 of 8 | 2 |
| Walls from scratch vs per-token MoE | equal | −0.163 to −0.025 | 0 of 8 | 1 to 3 |
| MoE 88 with a subject trunk vs MoE 88 | 23.0M vs 18.0M | +0.024 | 8 of 8 | 1 |
| Team, 104M, best subject design vs per-token rival | equal | +0.0004 to +0.0015 | | 3 |

Per stored weight, a subject split is worth no more than a token split, on subjects and on languages. On Wikipedia I predicted a win of +0.02 to +0.10 per seed. MoE 88 gained more over MoE 8 than I expected (+0.290 and +0.273), and the copies only tied it. Walls that make experts private from the first step split shared knowledge eight ways and lose in all four designs I tried. A private trunk on MoE 88 gains +0.024, under the bar before any equal-disk rival is trained, so I dropped the equal-disk claim.

### The tie hides a pattern: distinctive subjects win at equal disk (r = 0.87 to 0.90)

I measure a subject's distinctiveness as the KL divergence of its word frequencies from the average over the 8 subjects. The table gives the copy's lead over MoE 88 on that subject, seed 0 then seed 1.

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

Distinctiveness predicts the gap: r = 0.87 on windows and 0.90 on documents. The copies win above about 0.21–0.24 and lose below. The per-subject gaps repeat across seeds (r = 0.85 and 0.99). Cooking wins on both protocols and both seeds. Physics, chemistry and biology lose on both; they share vocabulary with one another. I computed this from existing runs and did not register it.

The line does not carry across corpora. Wikipedia's languages are twice as distinctive as the most distinctive Stack Exchange subject, and the line gave +0.093 for them. The result was +0.005. Within Wikipedia, Swedish is the only language ahead by +0.03 on both seeds.

The team's five arXiv subjects are overlapping sciences, the side of this line where copies lose.

The reason is structural. A per-token MoE told the subject can already represent anything a subject router can (`theory.md`, Proposition 1). On real text the subjects share most of what is learnable: 0.1–0.3% of gradient conflict is between subjects, and about 11% of tokens are subject-specific. Subject-level experts only win once the subject has been learned and the remaining weights are scarce.

![Loss against disk at equal time per token](report_fig_disk.png)

## When subjects disagree, subject experts win +0.046 over top-1 routing and +0.009 over top-2

I make the subjects disagree. Each subject gets its own fixed shuffle of token ids 300 and up, in training and validation: 3,796 ids, 62% of tokens. The same context then needs a different answer in each subject.

The subject-level model has 32 experts in walled groups, 4 private to each subject, picked by the label. One always-on shared expert sits under them. The rivals are per-token MoEs told the subject: 32 experts with top-1 routing, with and without a shared expert, and 33 experts with top-2 routing. Full width, 2 layers, equal steps.

| Seed | vs per-token MoE | vs per-token MoE + shared expert | vs top-2 per-token MoE |
|---|---|---|---|
| 0 | +0.039 | +0.067 | +0.017 |
| 1 | +0.040 | +0.066 | −0.001 |
| 2 | +0.059 | +0.087 | +0.011 |
| Mean | +0.046 | +0.073 | +0.009 |
| Subjects won | 24 of 24 | 24 of 24 | 19 of 24 |

Across seeds the 95% interval is +0.018 to +0.074 against the plain per-token MoE (p = 0.02) and +0.043 to +0.102 against the one with the shared expert (p = 0.009). Within a seed the standard error is 0.002. I had registered +0.05 ± 0.02 for the second column. The shared expert costs the per-token MoE 0.027, so the plain one is the stronger of the two top-1 rivals. The rival with the shared expert matches the walled model exactly: 19.03M weights and two expert passes per token. The plain rival has 18.50M weights and one pass. Commands, data and saved losses are in `replication_conflict.md`.

**Four fifths of the gain is the second expert pass.** The top-2 rival matches the walled model in weights (19.03M) and in expert passes per token. It beats the plain per-token MoE by 0.037. Against it the walls lead by 0.009 (95% interval −0.014 to +0.031, p = 0.24) and trail on seed 1. I had registered a lead of at least +0.015 on every seed; that failed.

**Walls add subject knowledge and break copying.** Against the plain per-token MoE the walled model gains +0.101 on targets not yet seen in the window and gives back 0.027 on repeated ones. Without the shared expert the same walls lose by 0.053: repeated targets fall by 0.179. Every subject then has to relearn copying from an eighth of the data. The shared expert repairs most of it.

**The gain grows with the amount of disagreement.** On the tiny model, walled groups against the per-token MoE: −0.164 with no ids shuffled, −0.054 at 100, +0.037 at 500, +0.057 at 1,000 and +0.077 at 2,000 (3 seeds at 2,000, seed 0 elsewhere).

On real text the same design loses: −0.099 on Stack Exchange and −0.018 on Wikipedia at mid size. Real subjects disagree on too little. Between-subject conflict is 0.1–0.3% of the gradient conflict on Stack Exchange.

## Claim C: keeping the old model and adding a copy wins by +0.04 on old subjects and +0.10 on the new one

A ninth subject (music) arrives after 10,000 steps on eight subjects with an 88-expert per-token MoE. Every arm gets 1,500 update steps.

| Seed | Keep-and-add, old / music | Best single model, old / music | Lead, old | Lead, music |
|---|---|---|---|---|
| 0 | 3.908 / 4.019 | 3.944 / 4.128 | +0.036 | +0.109 |
| 1 | 3.915 / 4.020 | 3.955 / 4.114 | +0.040 | +0.094 |

Keep-and-add serves the old subjects with the untouched model and music with a copy trained on music only. The best single model that keeps the old subjects is half replay. Training on music alone forgets the old subjects (+0.65). Training only new experts keeps them but loses music by 0.74. The price is twice the disk.

## The team's 104M result is the same tie at equal weights

The team's final design (GCSR-SEM-K10) adds low-rank subject residuals to a 104.8M top-4 MoE on arXiv. At equal total weights it beats the per-token rival by +0.0004 to +0.0015. My equal-disk result is −0.005 on windows and −0.020 on documents. Two scales and two corpora give the same answer.

The win in Claim A comes from trading disk for loaded memory. It is largest when the generalist is out of room. My MoE 8 sees 81 training tokens per weight; the team's model sees 2.3. Their null result is what the room effect predicts.

## Related work

- DEMix layers (Gururangan et al., 2022) train domain experts selected by domain at equal inference cost.
- Branch-Train-Merge (Li et al., 2022) branches domain copies from a trained seed model. My recipe is BTM's.
- c-BTM (Gururangan et al., 2023) replaces domain labels with k-means clusters.

My addition is the test against per-token MoEs: the 88-expert base, the carved and retrained rival at equal loaded memory, and the equal-disk tie.
