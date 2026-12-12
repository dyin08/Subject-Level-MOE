# Plan: a clearly better subject-level MoE

Written 2026-12-07 15:50. Covers 12-07 to 12-11, when the report is due. Evidence is in `summary.md`, theory in `theory.md`. All losses are validation cross-entropy in nats per token; a positive gain means the subject-level design is better.

## The bar is +0.03 on 7 of 8 subjects and 2 seeds

I count a result as clearly better when four things hold:

- a paired gain of at least 0.03 over the strongest rival under the same constraint;
- at least 7 of 8 subjects;
- two seeds;
- the prediction was written before the run.

Seed noise on the tiny model is about 0.01, so 0.03 is three times noise.

## Claim A clears the bar on two seeds and two bases: +0.090 over MoE 88, +0.139 over MoE 8, +0.287 on Wikipedia, +0.070 at full width

| Comparison | Held equal | Gain | Subjects | Seeds |
|---|---|---|---|---|
| MoE-88 subject copies vs MoE 88 generalist | time, memory, steps | +0.090 | 8 of 8 | 2 |
| MoE-8 subject experts vs MoE 8 generalist | time, memory, steps | +0.139 | 8 of 8 | 2 |
| MoE-8 language experts vs MoE 8 generalist, Wikipedia | time, memory, steps | +0.287 | 8 of 8 | 2 |
| MoE-8 subject copies vs MoE 8 generalist, full width | time, memory, steps | +0.070 | 8 of 8 | 2 |
| Dense subject experts vs dense generalist | time, memory, steps | +0.209 | 8 of 8 | 1 |
| MoE-8 subject experts vs carved MoE 88 | time, memory, steps | +0.027 | 8 of 8 | 2 |
| MoE-8 subject experts vs MoE 88 | disk, time, steps | −0.005 | 2 and 5 of 8 | 2 |
| Subject copies vs generalist, full size, short training | time, memory, steps | +0.014 to +0.047 | 7 to 8 of 8 | 2 |
| Subject copies vs flat MoE, full size, short training | disk, time, steps | −0.034 | | 1 |
| Walls, real text | disk, time, steps | −0.163 to −0.025 | 0 of 8 | 1 to 3 |
| Walls with a shared expert, constructed conflict | disk, time, steps | +0.073 | 8 of 8 | 3 |
| New subject: old model kept, one copy added | update steps, time | +0.04 old, +0.10 new | | 2 |

Memory means the weights that must be loaded to serve one subject. Disk means all stored weights.

## Four findings decide where the next win can come from

**Per stored weight, a subject split and a token split are worth the same.** At equal disk the subject experts tie MoE 88 on the tiny model and lose at full size. Walls trained from scratch lose on real text in all four designs, because they split shared knowledge eight ways from the first step. I will not train another wall design from scratch.

**Room is the lever that worked.** The subject gain went from 0.05 to 0.21 when the generalist was trained until it ran out of room (Phase 23). Every large gain I have comes from that regime.

**The first subject-specific weights are worth the most.** In Phase 19 a per-subject part with 0.5% of the weights kept 12% of the full copy's gain, and the word table (58%) kept 78%. Gain grows as the 0.4 power of the weights made subject-specific. That test froze the shared weights 3,000 steps behind the rival, which cost every small part 0.06. It was never repeated on a trained-out model.

**Per-token experts stop paying.** On the tiny model 512 experts are no better than 64 (3.867 and 3.837 against 3.852).

The last two findings point at one untested design. On a large per-token MoE, a small subject-level part should buy more accuracy than the same weights spent on more per-token experts. The natural part is the trunk: the word table and attention, 0.71M weights per subject against 1.57M for the experts of an MoE 8. This is the inverse of walls. Walls made the experts private and shared the trunk, and lost. The copies that win also copy the trunk, and nobody has tested private trunks over shared per-token experts.

## Three claims to land

**Claim A, memory-bound serving.** At equal time per token and equal loaded weights, a subject-level MoE beats every per-token MoE. The price is disk. It clears the bar on two seeds against the MoE 8 generalist (+0.139). Against MoE 88 carved per subject and retrained it wins all 16 subject–seed pairs, by 0.027. Copies of MoE 88 beat the MoE 88 generalist by +0.090 on both seeds (plan 7), so it holds for the strongest per-token MoE I can train. Without the label, blending the copies over each document's first 32 tokens keeps 93–97% of the told gain and beats the generalist told the subject (8 of 8, both seeds), at 39% more compute per document. It ties MoE 88 with a guessed label (−0.007 and +0.008 at n 64); the window-level win over MoE 88 did not survive whole documents. On Wikipedia in eight languages the same recipe gains +0.282 and +0.292 (8 of 8 each, plans 9 and 12); on whole articles +0.288 and +0.310, and the blend over the first 32 tokens keeps 93% and 94%. At full width (5.9M weights per copy) the copies gain +0.069 and +0.071 (8 of 8 each, plans 10 and 11).

**Claim B, equal disk.** A per-token MoE with a subject-level trunk beats the same MoE given the same extra weights as per-token experts, at equal time, memory and steps. **Dropped 12-08:** on MoE 88 the trunk gains only +0.024 over the generalist (8 of 8), under the bar before any equal-disk rival is trained.

**Claim C, a new subject arrives.** Keeping the old model and adding one copy for the new subject beats the best single-model update on old and new subjects at equal update steps. The numbers exist on two seeds (Phase 15) and were never read this way.

## Schedule

| Stage | Runs | Compute (h) | Finish |
|---|---|---|---|
| 0 | Plan 6, plan 7 | 12 | done 12-08 15:52 |
| 1 | Parts frontier (plan 8) | 10 | done 12-09 00:05 |
| 2 | Wikipedia, label-free chooser seed 1 (plan 9) | 11 | done 12-09 07:30 |
| 3 | Full width (plan 10) | 9 | done 12-09 17:56 |
| 3b | Full width, seed 1 (plan 11) | 7 | done 12-10 01:14 |
| 3c | Wikipedia, seed 1 (plan 12) | 4 | done 12-10 06:30 |
| 3d | Wikipedia, equal disk (plan 13) | 5 | done 12-10 22:42 |
| 3e | Conflict data, top-2 rival (plan 14) | 3 | started 12-10 22:42; restarted 12-11 00:37 with fixed expert shapes (`BUCKET=1`, 4.4 GB a run); done 12-11 14:00: walls vs top-2 +0.009 (p = 0.24) |
| 4 | Report section | 0 | 12-10 18:00 |

Two runs at a time saturate the M3 GPU. Together they do about 10 MoE-8 steps per second, measured on 12-07. Finish times were revised 12-08 09:30 and assume an open lid. Plan 6 finished at 09:21 instead of 04:30 because the machine slept for parts of the night. Each night asleep adds about 8 hours. The failed gate (12-08 19:44) replaced plan 9's 20 hours of equal-disk rivals with 11 hours on Wikipedia.

## Queue as of 12-07 16:30

All stages run from `subj/runq.py`. It replaced the five stage scripts, with the same commands and predictions.

- Two runs at a time. Five at once used about 19 GB against the 10 GB cap and ran no faster.
- Priority: plan 6, plan 7, plan 8, plan 9, plan 10.
- Finished work is skipped, so the queue can restart at any point.
- Runs on battery too (since 12-07 19:01). Writing `pause` to `runs/battery` pauses runs while on battery.
- Gates pick plan 9's branch, plan 10's part and the grown rival's learning rate once their inputs exist.
- Log: `runs/queue.log`. Results: `runs/seed1_an.log`, `runs/plan7_an.log`, `runs/plan8_an.log`, `runs/lf_s1.log`, `runs/plan9_an.log`, `runs/plan10_an.log`.

Done: claim C (`runs/claimC.log`), the label-free chooser on seed 0 (`runs/lf_s0.log`) plan 6 (`runs/seed1_an.log`, 12-08 09:21), plan 7 (`runs/plan7_an.log`, 12-08 15:52), plan 8 (`runs/plan8_an.log`, 12-09 00:05) and the label-free chooser on seed 1 (`runs/lf_s1.log`, 12-09 00:04). The idle timing re-run (`bench3_q.sh`) was stopped.

### Stage 0 settles Claim A on the tiny model

Plan 6 repeats the three real-text claims on seed 1. Claim A stands on two seeds if subject experts beat the MoE 8 generalist by 0.08 or more.

Plan 6 (12-08) held all three predictions:

| Subject experts vs | Held equal | Seed 0 | Seed 1 | Prediction for seed 1 |
|---|---|---|---|---|
| MoE 8 generalist | memory, time, steps | +0.136 (8/8) | +0.141 (8/8) | +0.10 to +0.17 |
| MoE 88 carved + retrained | memory, time, steps | +0.027 (8/8) | +0.027 (8/8) | +0.01 to +0.05 |
| MoE 88 generalist | disk, time, steps | −0.010 (2/8) | +0.001 (5/8) | within ±0.03 |

Claim A stands on two seeds. The carved rival is the closest at equal memory: it loses every subject on both seeds, by 0.027, which is under my 0.03 margin. Equal disk is a tie on both seeds.

Plan 7 makes subject copies of MoE 88 on two seeds. The registered band is +0.03 to +0.12. Two predictors disagree inside it. The gain law fitted to the dense and MoE 8 results gives +0.087. The short-training results on a 64-expert base (+0.015 to +0.02), scaled by the two- to four-fold rise seen with room, give +0.03 to +0.08.

- At +0.03 or more on both seeds, Claim A holds for the strongest per-token MoE I can train.
- Below +0.02, Claim A is a small-generalist result and the report says so.

Plan 7 (12-08) landed at the gain law's value:

| MoE-88 subject copies vs | Seed 0 | Seed 1 | Mean | Prediction |
|---|---|---|---|---|
| MoE 88 generalist | +0.085 (8/8) | +0.096 (8/8) | +0.090 | +0.03 to +0.12, bet +0.07 |
| New targets | +0.113 | +0.116 | | |
| Repeated targets | +0.031 | +0.059 | | |

Claim A holds for the strongest per-token MoE I can train. Time per token, loaded weights and steps are equal; the price is 8 copies of MoE 88 on disk. The subject step shrinks from +0.139 on MoE 8 to +0.090 on MoE 88, not to zero. The rival at equal disk would be MoE 704, which I dropped (over 20 hours).

### Stage 1 finds which part should be subject-level

Plan 8 is queued and its first chain is running. It starts from the 90,000-step generalists. One part is trained per subject for 2,500 own-subject steps with everything else frozen and shared. The rival is the same generalist with 20,000 more mixed steps at its better learning rate. Steps, time per token and loaded weights are equal.

| Part | Stored weights per subject (M) | MoE 8 | MoE 88 |
|---|---|---|---|
| Attention | 0.13 | +0.00 to +0.03 | under +0.02 |
| Word table | 0.52 | +0.04 to +0.09 | +0.02 to +0.05 |
| Trunk | 0.71 | +0.05 to +0.10 | +0.02 to +0.06 |
| Experts | 1.57 | +0.02 to +0.06 | |
| Full copy | 2.28 | +0.08 to +0.14 | |

The table holds my predictions, written before the runs.

- Falsifier: MoE 8 trunk below +0.03. The gain then needs private experts and Claim B is dropped.
- Gate for stage 2: MoE 88 trunk or word table at +0.03 or more on at least 7 of 8 subjects.

The gate failed on 12-08 at 19:44 (`runs/plan9_gate.log`):

| MoE 88 part vs generalist (lr 3e-4) | Gain | Subjects | New targets | Repeated targets | Prediction |
|---|---|---|---|---|---|
| Trunk | +0.024 ± 0.004 | 8 of 8 | +0.025 | +0.027 | +0.02 to +0.06 |
| Word table | +0.011 ± 0.004 | 7 of 8 | +0.005 | +0.029 | +0.02 to +0.05 |

The trunk landed at the low end of its band, and the word table fell below its band. On the largest per-token MoE a subject-level trunk is real but small: 0.71M private weights per subject buy +0.024, against +0.090 for a full private copy. Plan 9 takes the Wikipedia branch.

Plan 8 finished on 12-09 at 00:05 (`runs/plan8_an.log`):

| MoE 8 part | Weights per subject (M) | Gain | Subjects | Share of full copy | Prediction |
|---|---|---|---|---|---|
| Attention | 0.13 | −0.008 | 0 of 8 | −8% | 0 to +0.03 |
| Word table | 0.52 | +0.048 | 8 of 8 | 47% | +0.04 to +0.09 |
| Trunk | 0.71 | +0.065 | 8 of 8 | 63% | +0.05 to +0.10 |
| Experts | 1.57 | +0.059 | 8 of 8 | 58% | +0.02 to +0.06 |
| Full copy | 2.28 | +0.102 | 8 of 8 | 100% | +0.08 to +0.14 |

Four of the five MoE 8 predictions held; attention fell below its band. On MoE 88 attention lost 0.023 (0 of 8), inside "under +0.02". The falsifier, MoE 8 trunk below +0.03, did not trigger.

- The word table carries the subject gain. The word table and the trunk are worth 0.09 per million private weights; the experts and the full copy 0.04.
- Attention alone hurts on both models, but it adds 0.017 on top of the word table.
- Phase 19's 0.4-power law predicts the trunk's share exactly (63%) and overstates the experts' (86%).
- Plan 10 uses the trunk. My registered rule puts its full-width share at 48% to 78% of the full copies' gain.

### Stage 2 tests Claim B against equal disk, or doubles down on Claim A

If the gate passes:

- the winning part on seed 1, from plan 6's seed-1 generalists;
- rival 1: the generalist grown by the same number of weights as per-token experts (MoE 88 to MoE 113 for trunks), all weights trained, 20,000 mixed steps;
- rival 2: MoE 113 from scratch for 110,000 steps.

I predict both rivals gain under 0.015 over the MoE 88 generalist given the same steps. Claim B lands if the part beats the grown rival on both seeds and the scratch rival on seed 0, each by 0.03 on 7 of 8 subjects. The scratch rival runs on one seed only; 110,000 steps twice does not fit.

The gate failed, so this branch runs. The same compute goes to Claim A: the MoE 8 recipe on Wikipedia in eight languages as a second dataset. I predict the language experts lead by +0.10 to +0.30, because languages share less than subjects. Below +0.08 falsifies it.

The prediction held on 12-09 at 07:30 (`runs/plan9_an.log`). Equal steps, time per token and loaded weights; seed 0:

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

- The gain is twice the Stack Exchange gain on the same base (+0.139). Languages share less than subjects, so each copy gives up less by leaving the mix.
- It sits near the top of the band, above my +0.20 bet.
- New targets gain +0.357 and repeated targets +0.128. Most of the gain is in words the model has not yet seen in the window.

In either case I run the label-free chooser for the MoE-8 subject experts, with no training. Nobody is told the subject: each expert is fed its own label, and the generalist is fed the subject a word-frequency classifier guesses from the text so far. The chooser tries all 8 experts on the first 8, 16, 32 or 64 tokens and commits to the best one only when its lead passes a threshold. Otherwise it stays with the generalist. The length and threshold are picked on even windows and reported on odd ones. I predict it keeps at least half of the told-the-subject gain with under 3% wrong picks. Dense experts kept 49% without the threshold.

Both seeds failed that prediction and still win like for like (seed 1, 12-09):

| Comparison | Seed 0 | Seed 1 | Subjects |
|---|---|---|---|
| Chooser vs MoE 8 generalist, guessed label | +0.078 | +0.082 | 8 of 8 on both |
| Chooser vs MoE 8 generalist, told | +0.038 | +0.041 | 6 of 8 on both |
| Chooser vs MoE 88, guessed label | −0.059 | −0.054 | 1 and 0 of 8 |

The chooser commits after 32 tokens. It keeps 27% of the told gain on both seeds, with 9.8% and 8.4% wrong picks. A wrong expert costs far more than a wrong label, so committing after 8 tokens loses at every threshold. Claim A holds without the label at equal time and memory. The price is all 8 experts on the first 32 tokens of each document.

**Soft choice, registered 12-09 15:50 before running.** The team's history (12-07) points away from a hard commit. A router reading recent text kept 75% of its oracle gain. Off-subject specialists helped when blended. A generic fallback helped. I test the no-training version on the saved per-token losses. Each of the 8 copies and the generalist is weighted by how well it predicted the window so far (Bayesian averaging). The prior and temperature are picked on even windows.

- Same cost as the chooser: blend over the first n tokens, then commit to the most likely model. I predict it keeps 30–45% of the told gain on both seeds. Below 30% falsifies it.
- Blend to the end: 9× the compute, an upper bound. I predict 60–90%.

The result landed above the band on both seeds (12-09 16:10, `runs/softlf_an.log`). Each cell gives seed 0, then seed 1; percentages are the share of the told gain kept:

| Tokens blended (n) | Hard chooser | Blend | Blend vs MoE 8, guessed label | Blend vs MoE 88, guessed label | Extra compute per document |
|---|---|---|---|---|---|
| 32 | 27%, 27% | 74%, 65% | +0.142, +0.139 (8 of 8) | +0.006, +0.002 (3 of 8) | 40% |
| 64 | 17%, 19% | 97%, 97% | +0.175, +0.187 (8 of 8) | +0.038, +0.050 (7 of 8) | 80% |

- The prediction missed high; the falsifier did not fire. Blending to the end keeps 112% and 109%, because nine models together beat the told copy.
- The chooser lost its gain in the first tokens. There it served the generalist with a guessed label, which trails the told copies by 0.25 in the first 32 tokens. The blend is close to the told copy from the first tokens, and it commits to a wrong copy 5% of the time.
- My Phase 22 shelves already showed this: the same Bayes average kept 95–98% of the oracle shelf's gain. I did not carry it over to the copies.
- At n 64 the label-free copies beat MoE 88 by +0.038 and +0.050 on 7 of 8 subjects, both seeds. Scored on whole documents this becomes a tie (−0.007, +0.008; see the per-document result below). The price is 80% more compute per document (documents average 638 tokens) and all 9 models for the first 64 tokens. After that one copy is loaded.

**Full-width blend, registered 12-09 16:25 before running.** The same blend on plan 10's full-width copies and its better generalist (lr 3e-4), forward passes only (`lf_p10.sh`, `softlf_p10_an.py`). The copies differ less at full width, so the subject is harder to spot but a wrong pick costs less. I predict the blend at the picked n keeps 75–100% of the told gain and beats the generalist with a guessed label on at least 7 of 8 subjects. Below 60% falsifies it.

**Result (12-09 18:02, `runs/softlf_p10_an.log`): held.** The picked n is 128; the blend keeps 97.2% (8 of 8), wrong picks 2.1%. Blending to the end keeps 105%.

| Tokens blended (n) | Hard chooser | Blend | Blend vs generalist told the subject | Blend vs generalist, guessed label | Extra compute per document |
|---|---|---|---|---|---|
| 32 | 8%, 10% | 40%, 39% | +0.029, +0.029 (8 of 8) | +0.068, +0.067 (8 of 8) | 40% |
| 64 | 11%, 16% | 70%, 73% | +0.051, +0.054 (8 and 7 of 8) | +0.090, +0.092 (8 of 8) | 80% |
| 128 | 2%, −4% | 97%, 91% | +0.071, +0.068 (8 of 8) | +0.110, +0.106 (8 of 8) | 161% |

- Identifying the subject takes twice the tokens at full width. At n 64 the blend keeps 70%, against 97% on the tiny model.
- The hard chooser keeps at most 11% (27% on the tiny model).
- At n 64 and above the label-free copies beat the generalist told the subject, on 8 of 8.

Claim C costs no compute. Recomputed 12-07 from `runs/add.jsonl` (`claimC.py`):

| Seed | Old subjects lead | Music lead |
|---|---|---|
| 0 | +0.036 | +0.109 |
| 1 | +0.040 | +0.094 |

The rival is the best single model that keeps the old subjects: half replay. Training only the new experts keeps the old subjects within 0.007 but loses 0.74 on music. Claim C holds on both seeds for both architectures, at twice the disk.

### Stage 3 checks the surviving claims at full width

Full width (256 wide, context 256, 2 layers), MoE 8, real text. The base trains 45,000 steps. Then come 16,000 more steps for three arms: the generalist, full copies, and the stage 1 winning part. The gain law says the gain shrinks as the base improves, so I predict full copies at +0.04 to +0.10. Below +0.03, Claim A is a tiny-model result. The generalist gets both learning rates (1e-3, 3e-4); the copies get 1e-3 only. I predict the part keeps the same share of the full copies' gain as on the tiny model, within 15 points.

**Result (12-09 17:56, `runs/plan10_an.log`): both predictions held.** Base 3.167; generalist 3.148 at lr 1e-3, 3.126 at 3e-4.

| Arm | Private weights (M) | Loss | Gain over generalist | Subjects | Registered |
|---|---|---|---|---|---|
| Full copies | 5.91 | 3.057 | +0.069 ± 0.004 | 8 of 8 | +0.04 to +0.10 |
| Trunk | 1.71 | 3.091 | +0.035 ± 0.003 | 8 of 8 | 48–78% of the full copies |

- The trunk keeps 50% of the full copies' gain (63% on the tiny model).
- New targets gain +0.094 (full) and +0.049 (trunk); repeated targets +0.038 and +0.017.
- The gain is half the tiny model's (+0.139), on a generalist 0.43 nats stronger.

**Plan 11, registered 12-09 18:20 before running: seed 1 at full width.** Plan 10 rests on seed 0. Plan 11 repeats it on seed 1: a new 45,000-step base, the generalist +16,000 mixed steps at lr 3e-4 (the better rate on seed 0), and full copies at 2,000 own-subject steps each. No trunk copies. Validation windows are the same as plan 10's. Seed spread on the tiny model was 0.005 to 0.011.

- I predict full copies at +0.05 to +0.09 over the seed-1 generalist, on at least 7 of 8 subjects. Below +0.03, or fewer than 7 of 8, full width does not clear the bar.
- I predict the blend on seed 1 keeps 75–100% of the told gain at the picked n. Below 60% falsifies it.
- About 10 hours with the lid open (`runq.py`, `plan11_an.py`, `lf_p11.sh`, `softlf_p11_an.py`).

**Result (12-10 01:19, `runs/plan11_an.log`, `runs/softlf_p11_an.log`): both held. Full width clears the bar on two seeds.**

| Seed | Generalist | Full copies | Gain | Subjects | New targets | Repeated targets |
|---|---|---|---|---|---|---|
| 0 | 3.126 | 3.057 | +0.069 ± 0.004 | 8 of 8 | +0.094 | +0.038 |
| 1 | 3.114 | 3.043 | +0.071 ± 0.003 | 8 of 8 | +0.091 | +0.047 |

- The 2-seed mean is +0.070; the seeds differ by 0.002.
- The seed-1 blend keeps 91.4% at the picked n (128), 8 of 8; blending to the end keeps 103%. It beats the generalist told the subject by +0.068 (8 of 8).

**Blend once per document, registered 12-10 01:25 before running.** The blend results so far restart in every validation window, but I count their compute once per document. This test scores whole documents. The first 128 validation documents of each subject are cut into consecutive chunks of the model's context (`mk_docs.py`). The blend runs over the first n tokens of the document, then the most likely model serves the rest. Compute is counted exactly: 8 extra models on min(n, length) tokens of each document. Settings are picked on even documents and reported on odd ones. Forward passes only, both widths, both seeds (`doc_score.sh`, `softdoc_an.py`).

- A wrong pick now costs a whole document, but only the first n tokens of each document pay for identification, and a document's opening names its subject.
- I predict the blend keeps 80–100% of the told gain at the tiny model's n 64 and at full width's n 128, on both seeds. Below 60% falsifies the label-free claim.
- I predict the tiny blend at n 64 beats MoE 88 with a guessed label by +0.02 to +0.05. Below +0.03 on either seed, the label-free win over MoE 88 does not clear the bar.

**Result (12-10 02:00, `runs/softdoc_an.log`): the share kept held; the win over MoE 88 failed.** 1,024 documents, mean length 657 tokens, 512 reported. Told gains on documents: tiny +0.124 and +0.137, full width +0.069 and +0.071, close to the window values.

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
- On all 1,024 documents, told: MoE-8 copies beat MoE 8 by +0.119 and +0.129 (tiny) and +0.065 and +0.067 (full width), MoE-88 copies beat MoE 88 by +0.075 and +0.083 (windows +0.085 and +0.096), 8 of 8 each; MoE 88 beats the MoE-8 copies by 0.026 and 0.014. Claim A holds per document.

**Plan 12, registered 12-10 02:15 before running: Wikipedia on seed 1.** Wikipedia (+0.282) is the one Claim A row on a single seed. Plan 12 repeats plan 9 on seed 1: a new 30,000-step MoE 8 base, the generalist +60,000 mixed steps, and 8 language copies at 7,500 own-language steps each, lr 1e-3 throughout. Same validation windows.

- I predict copies at +0.25 to +0.31 over the seed-1 generalist, on 8 of 8 languages. Below +0.10, or fewer than 7 of 8, Wikipedia does not clear the bar.
- About 6 hours with the lid open (`runq.py`, `plan12_an.py`).

The prediction held on 12-10 at 06:30 (`runs/plan12_an.log`). Seed 1, with seed 0 for comparison:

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

- Every language gains at least +0.25 on seed 1; no language moves more than 0.027 between seeds.
- New targets gain +0.362 and repeated targets +0.158 (seed 0: +0.357 and +0.128).
- Wikipedia now clears the bar on two seeds. Every Claim A row has two seeds.

**Wikipedia per document, registered 12-10 06:32 before running.** Wikipedia is the one Claim A row not yet scored on whole documents or without the label. Same protocol as the Stack Exchange blend: the first 128 validation articles per language, cut into consecutive 128-token chunks; copy k is fed label k, the generalist the language a word-frequency classifier guesses; settings picked on even articles, reported on odd. Plans 9 and 12, no training.

- Told, I predict copies beat the generalist by +0.24 to +0.30 per document on both seeds, 8 of 8. Stack Exchange documents kept 87–94% of the window gain. Below +0.15, or fewer than 7 of 8, falsifies it.
- Without the label, a language shows in its first words, so the blend keeps more than on Stack Exchange: 95–102% at n 32 and at least 90% at n 16, with under 1% wrong picks. Below 80% at n 32 falsifies it.
- About 30 minutes (`mk_docs.py`, `wdoc_score.sh`, `softdoc_an.py p9w | p12w`).

Result, 12-10 06:45 (`runs/wdoc_an.log`). 1,024 articles, 719 tokens on average. Seed 0, then seed 1; odd articles:

| n | Kept | Blend vs generalist told | Extra compute | Wrong picks |
|---|---|---|---|---|
| 8 | 5%, 15% | +0.015, +0.048 (6 of 8) | 9% | 2.5%, 2.0% |
| 16 | 35%, 58% | +0.104 (6 of 8), +0.186 (8 of 8) | 18% | 3.7%, 2.3% |
| 32 | 93%, 94% | +0.279, +0.300 (8 of 8) | 36% | 0.2%, 0.2% |
| 64 | 99%, 99% | +0.298, +0.314 (8 of 8) | 71% | 0, 0 |

- Told, on all 1,024 articles: +0.288 and +0.310, 8 of 8 each (windows +0.282, +0.292). Seed 0 is in the band; seed 1 is 0.010 above it. Not falsified. Unlike Stack Exchange, articles gain more than windows.
- Blend at n 32: 93% and 94%, below the 95–102% band and above the 80% falsifier. Wrong picks 0.2%: held.
- Blend at n 16: 35% and 58%, against at least 90%: failed. A wrong language costs 3.4 nats per token, 11 to 12 times the gain. Picking wrong on 2–4% of articles undoes a third to two thirds of the gain. Openings tell languages apart less: in an article's first 8 tokens a wrong language costs 2.7 nats, against 4.4 just after.
- The guessed language costs the generalist only 0.010 per token (right on 98% of tokens), so the blend beats the generalist guessed by 0.010 more than the generalist told.

**Plan 13, registered 12-10 06:52 before running: equal disk on Wikipedia.** On Stack Exchange the MoE-8 copies (18.3M weights on disk) tie MoE 88 (18.0M): −0.005. MoE 88 was never trained on Wikipedia. Plan 13 trains it with the Stack Exchange recipe on both seeds: 30,000 mixed steps from scratch, then 60,000 more at lr 1e-3, told the language. The rivals are the plan 9 and plan 12 language copies. Same validation windows.

- Languages share less than subjects, so the copies lose less by splitting the data. MoE 88 also gains more from capacity here, but its word table and attention stay shared, and the word table carries most of a copy's gain. On Wikipedia, walls from scratch already beat a flat MoE at equal disk by +0.032 on 5 tiny seeds.
- I predict MoE 88 beats the MoE 8 generalist by +0.18 to +0.27, and the copies beat MoE 88 by +0.02 to +0.10 on each seed (bet +0.05).
- An equal-disk win needs at least +0.03 on 7 of 8 languages on both seeds. Below that on either seed, the tie holds on languages too.
- About 8.5 hours for both seeds side by side, 0.34 s per step (`runq.py`, `plan13_an.py`).
- Second prediction, added 12-10 17:34 with the generalists at step 9,500 of 60,000 and no plan 13 score yet. On Stack Exchange the per-subject gap to MoE 88 follows the subject's distinctiveness (KL of its word frequencies from the 8-subject average): gap = −0.071 + 0.331 × distinctiveness on windows, r = 0.87, same pattern on both seeds (`distinct_an.py`, not registered). Wikipedia's mean distinctiveness is 0.49, twice the largest Stack Exchange value, so the line gives +0.093. It is an extrapolation; I keep the +0.02 to +0.10 band and move the bet to +0.07.
- Fairness check, added 12-10 21:35 with no plan 13 score yet. The settings match field by field except the expert count. MoE 88 draws languages uniformly, so its 60,000 steps give each language 7,500 on average, the same as each copy. All 16 copy score files use the same 1,024 windows, and the analysis checks MoE 88's files against them. One weakness of the rival: at the 30,000-step checkpoint, 16 to 23 of the 88 second-layer experts get under a tenth of their fair share of tokens (30 to 33 under half). Stronger balancing hurt the flat 88 on conflict data (12-02) but was never tried on Wikipedia. I report the final balance with the result.

**Plan 13 result (12-10 22:42, `runs/plan13_an.log`): the equal-disk tie holds on Wikipedia. My prediction failed.**

| Seed | MoE 8 generalist | MoE 88 | Copies | MoE 88 vs MoE 8 | Copies vs MoE 88 | Languages at +0.03 |
|---|---|---|---|---|---|---|
| 0 | 3.3407 | 3.0506 | 3.0590 | +0.290 (8 of 8) | −0.008 ± 0.006 (2 of 8) | 1 of 8 |
| 1 | 3.3392 | 3.0662 | 3.0470 | +0.273 (8 of 8) | +0.019 ± 0.006 (7 of 8) | 3 of 8 |

- Copies vs MoE 88: predicted +0.02 to +0.10 per seed (bet +0.07, line +0.093). Result −0.008 and +0.019, mean +0.005. The win rule fails on both seeds, so the tie holds on languages too.
- MoE 88 vs the MoE 8 generalist: predicted +0.18 to +0.27. Result +0.290 and +0.273. Extra per-token experts gain more on languages than I expected, and that gain cancels the copies'.
- Swedish is the only language above +0.03 on both seeds (+0.041, +0.051). Without it the gap is −0.015 and +0.015. Spanish loses on both (−0.049, −0.018).
- The distinctiveness line does not carry across corpora: +0.093 predicted, +0.005 measured.
- MoE 88's balance did not even out: at the end 22 and 17 of its 88 second-layer experts get under a tenth of their fair share. The copies tie a rival that leaves a fifth of one layer idle, so a better-balanced MoE 88 would only widen its side of the tie.

**Plan 14, registered 12-10 20:06 before running: the conflict-data win against a top-2 per-token MoE.** On conflict data the walled model with a shared expert beats the plain per-token MoE by +0.046 on 3 seeds. It also runs two expert passes per token against one, and carries 2.8% more weights. The rival that matched it exactly, the per-token MoE with the same shared expert, lost 0.027 to the plain one, so that match is weak. Plan 14 adds the standard way to spend a second pass: a per-token MoE with 33 experts and top-2 routing, gates renormalised over the two (`TOPK=2`), no shared expert. It matches the walled model in weights (19,026,944 against 19,026,432) and in expert passes per token. Everything else as before: full width, 2 layers, CONFLICT=3796, 9,000 steps, told the subject, seeds 0–2, the same 1,024 validation windows. The top-1 code path is unchanged: a 20-step check gives bit-identical losses before and after the change.

- I predict top-2 beats the plain per-token MoE by 0 to +0.03 (bet +0.015).
- I predict the walled model beats top-2 on every seed, with a 3-seed mean of +0.015 to +0.05 (bet +0.03).
- A fair win at equal weights and equal compute needs all 3 seeds above zero and a 3-seed 95% interval above zero. All seeds above zero with the interval reaching zero is a lean. A mean below +0.01 or any seed below zero means the +0.046 came from the second expert pass, and the report will say so.
- One run at a time after plan 13, to stay under 10 GB; about an hour each (`runq.py`, `conflict_rep_an.py`).
- Code check, added 12-10 21:35 before the first top-2 run (`test_top2.py`). The layer's output matches a hand computation exactly, top-1 and top-2, with and without UNPAD. Every chosen expert gets a gradient and no other does, and the balance term matches its formula. No token is dropped in training. For a given seed every arm sees the same batches: the data generator is seeded by the seed alone.
- Learning check, 12-10 23:15, seed 0 at step 1,500 of 9,000. On identical batches top-2 is level with top-1 at step 500 (5.796 against 5.810) and behind at 1,000 and 1,500 (by 0.065 and 0.105). The walled model leads top-1 by 0.091 at 1,500. Renormalised top-2 gates give the experts full weight from the first step, while a top-1 expert's output is scaled by its gate, about 1/32 at the start, so early curves can differ. The registered final comparison decides. The run takes 520 s per 500 steps against 170 s for top-1, with the GPU shared with another job; memory is flat at 9.9 GB.
- Restart, 12-10 23:25: the first top-2 run reached 10.2 GB at step 2,000, over the 10 GB cap. I stopped it and restarted plan 14 from step 0 with the GPU allowance lowered from 0.2 to 0.12 (`runq.py`). The allowance changes memory use, not results. The partial log is `runs/FX33L2K2_flat_c3796_s0_try1.log`.
- Second restart, 12-11 00:37. At allowance 0.12 the GPU ran out of memory at step 1, three times (`runs/FX33L2K2_flat_c3796_s0_try2.log`). The 10 GB was not the GPU: a memory map showed GPU memory flat at 2.2 GB and host memory growing. With `UNPAD=3` every expert runs on exactly its own tokens, so tensor shapes change every step, and the GPU library keeps every shape it has seen. A 600-step check of that dispatch alone grew 0.4 GB in 20 seconds. `BUCKET=1` rounds each expert's group up to one of a few fixed sizes and masks the extra rows to zero; the same check stays flat at 1.5 GB. The arithmetic is the same: `test_top2.py` matches the hand computation exactly with and without it. Plan 14 now runs with `BUCKET=1` at the old allowance (0.2). The walled and plain arms ran without it; the change touches memory use, not results.
- Check at step 1,000 (12-11 01:16): memory flat at 4.4 GB, against 9.9 GB before. Loss 5.805 and 5.686 at steps 500 and 1,000, against 5.796 and 5.711 in the first try; rounding differences grow over steps, so the curves match but not to the bit. Seeds 0 and 1 now run side by side.

**Plan 14, three seeds (12-11 14:00, `runs/plan14_an.log`; seeds 0 and 1 first reported 10:55): the conflict-data win is the second expert pass. Walls lead top-2 by +0.009, p = 0.24.**

| Seed | Walls + shared vs top-2 | Subjects | New targets | Repeated targets | Top-2 vs plain |
|---|---|---|---|---|---|
| 0 | +0.017 ± 0.002 | 8 of 8 | +0.023 | +0.005 | +0.022 |
| 1 | −0.001 ± 0.002 | 5 of 8 | +0.018 | −0.028 | +0.041 |
| 2 | +0.011 ± 0.002 | 6 of 8 | −0.007 | +0.030 | +0.048 |
| Mean | +0.009 | 19 of 24 | +0.011 | +0.002 | +0.037 |

- Rule registered 12-10 20:06: any seed below zero means the +0.046 came from the second expert pass. Seed 1 is below zero, so the verdict is set. Across 3 seeds: +0.009, seed s.d. 0.009, 95% interval −0.014 to +0.031.
- Predictions: walls beat top-2 on every seed by +0.015 to +0.05: failed (mean +0.009; seed 1 below zero). Top-2 beats plain by 0 to +0.03: held on seed 0, above the band on seeds 1 and 2.
- The new-target lead seen on seeds 0 and 1 (+0.023, +0.018) reverses on seed 2 (−0.007). Not registered; descriptive only.
- Against the plain per-token MoE, walls win +0.046 (p = 0.020, 24 of 24 subjects), the number in the report; four fifths of it (+0.037) is the second expert pass.

**Plan 15, registered 12-11 11:02 before running: three niche tests and the team's GCSR residual.** Tiny model (width 128, context 128, batch 16), real Stack Exchange text, told the subject, seeds 0 and 1. All scoring on 128 windows per subject (4 times the 32 used for Claim C), paired. New runs use `BUCKET=1` (same arithmetic). A smoke test on 8 windows per subject ran before this entry; it touched removal only and is noted there.

- **15a, adding a subject again: philosophy.** Claim C's recipe with philosophy, never used before, in place of music. From the 10,000-step MoE 88 (`A_flat_s0`, `A_flat_s1`), grow to 94 experts; 1,500 steps at lr 3e-4. Keep-and-add: the untouched base serves the 8 old subjects, a copy trained on philosophy only serves philosophy. Rival: half replay (half philosophy, half old subjects), the best single model on music. Prediction: keep-and-add leads by +0.02 to +0.06 on the old subjects and +0.05 to +0.15 on philosophy, on both seeds (music: +0.036 and +0.040; +0.109 and +0.094). Falsified if either lead is at or below zero on either seed.
- **15b, removing a subject.** Forward passes only. Remove one subject at a time and score all eight. Per-token MoE 88 (`A_flat`): ban the removed subject's 6 most-used experts per layer (counted on 256 of its training windows). Walled MoE (`A_mix`: 40 shared experts plus 6 private per subject): ban its 6 private experts. Selectivity = the other subjects' mean rise over the removed subject's rise. Prediction: walls leave the other subjects exactly unchanged (by construction: no other subject can reach those experts) and raise the removed subject by +0.05 to +0.15; the per-token MoE raises the other subjects by at least 30% of the removed subject's rise, on both seeds. The smoke test (8 windows, 3 subjects, seed 0) showed walls +0.06 to +0.11 with others at 0.000, and the per-token MoE above 30%.
- **15c, domain vocabulary at equal disk.** Existing scores: MoE-8 copies against MoE 88 at equal disk (Stack Exchange, `lib_cap_*`, seeds 0 and 1; Wikipedia, plan 13). A target token is subject-specific for subject k if it is at least twice as frequent in k's training text as in the 8-subject pool (add-one counts), shared if between half and twice, and rare in k if under half. Gap = MoE 88 loss minus copy loss, averaged per subject, then over subjects. Prediction: copies win on subject-specific targets by +0.02 to +0.10 and lose on shared targets, on both seeds of Stack Exchange; on Wikipedia the specific-target gap is also positive. Falsified if the specific-target gap is at or below zero on either Stack Exchange seed.
- **15d, the team's GCSR residual in our setting.** Continue `A_flat_s0` and `A_flat_s1` for 3,000 steps at lr 3e-4 in three arms: GCSR (generic residual rank 28, plus 8 subject deviations rank 22, centered, soft router with a null choice, sigmoid gate, subject label as group, router prior in the first 30% of steps, router loss 0.0095); GEN-RES (generic residual alone, rank 204, matched in weights); TOKEN (no residual). Adaptations: groups are the subject labels, not embedding clusters; one residual per MoE layer. Predictions: GCSR beats TOKEN by 0 to +0.01 and ties GEN-RES (−0.005 to +0.005), on both seeds; dropping a subject's deviation raises that subject by under 0.02 and the others by under 0.005. If so, GCSR adds a little accuracy but no add-or-remove modularity: the subject knowledge stays in the shared MoE.

**15c result (12-11 11:15, `subj/plan15c_an.py`, `runs/plan15c_an.log`): the equal-disk tie is a trade. Copies win big on their own vocabulary and lose on everything else.**

| Corpus, seed | All targets | Subject-specific (share) | Shared (share) | Rare in subject (share) |
|---|---|---|---|---|
| Stack Exchange, 0 | −0.010 | +0.237 ± 0.012, 8 of 8 (17%) | −0.030 ± 0.005, 1 of 8 (79%) | −0.579 ± 0.031, 0 of 8 (4%) |
| Stack Exchange, 1 | +0.001 | +0.263 ± 0.011, 8 of 8 | −0.023 ± 0.005, 1 of 8 | −0.585 ± 0.031, 0 of 8 |
| Wikipedia, 0 | −0.008 | +0.116 ± 0.008, 8 of 8 (36%) | −0.023 ± 0.006, 1 of 8 (58%) | −0.604 ± 0.030, 0 of 8 (6%) |
| Wikipedia, 1 | +0.019 | +0.144 ± 0.008, 8 of 8 | +0.001 ± 0.006, 2 of 8 | −0.539 ± 0.030, 0 of 8 |

- Not falsified: the specific-target gap is positive on both Stack Exchange seeds and on Wikipedia, every subject every time. The size missed my band: +0.24 and +0.26 against +0.02 to +0.10.
- A copy is far better on words its subject over-uses and far worse on words its subject under-uses (another subject's vocabulary showing up). The shared majority sits slightly against the copies. These three cancel to the tie.

- Plan 15a, 15b and 15d stopped 12-11 11:22 at the team's request, before any were scored: the paper's model is GCSR, which needs no new accuracy check. Two philosophy runs (`PH_only_s0`, `PH_rep_s0`) finished and stay unscored. Plan 16 replaces them.

**Plan 16, registered 12-11 11:37 before running: two additions to the GCSR paper, on a small GCSR model.** The team's GCSR summary already covers deleting, swapping and editing a module. This plan adds (a) what a deleted module takes with it, and (b) adding a new subject as a new module instead of editing an old one, which answers the summary's weakness that editing overwrites the module's original subject (Catalan +1.12).

- Model: the tiny MoE 88 (`A_flat_s0`, `A_flat_s1`), continued 3,000 steps at lr 3e-4 with the GCSR residual from `subj_moe.py` (generic residual rank 28, 8 centered subject modules rank 22, soft router with a null choice, sigmoid gate, router prior in the first 30% of steps, router loss 0.0095). Differences from the team's K10: the prior uses the subject label, not label-free clusters, so modules map one-to-one to subjects (a best case for modularity); width 128, 2 layers; a module is 11K weights. Scoring on 128 windows per subject.
- **16a, deletion by word type.** Drop subject k's module (its router choice masked, centering over the rest) and score all 8 subjects. Word types per subject as in 15c (over-used at least 2x, shared, under-used below half). Predictions: the own subject rises +0.005 to +0.05 and the other subjects' mean rise is under a tenth of that (selectivity at least 10; the team's Stack Exchange value is 60x), both seeds; the own rise on over-used words is at least twice the rise on shared words, both seeds. Falsified if selectivity is under 10 or the word-type ratio under 2 on either seed.
- **16b, adding philosophy.** Philosophy never seen in training (label row starts at zero). 1,500 steps on philosophy only, lr 1e-3, no router prior or router loss, everything else frozen, in three arms: label only (the philosophy label row); new module (a 9th module, open only to philosophy tokens and left out of the centering, plus its router row and the label row); edit (biology's module, the subject closest to philosophy in word use, plus the label row; routing frozen). Reference: half replay of the whole model (9th module, half philosophy and half old subjects, lr 3e-4). Gain = loss before (the base with a zero label row) minus loss after, on philosophy. Forgetting = mean change on the old 8 subjects. Predictions, both seeds: the new module leaves the old subjects unchanged (by construction; the smoke test moved no token by more than 2e-6); its philosophy gain is above the label-only gain and at least half the edit arm's; the edit arm raises biology by at least +0.005. Falsified if the new module's gain is under half the edit arm's on either seed.

**Plan 16 result (12-11 13:00, `subj/plan16_an.py`, `runs/plan16_an.log`): adding a subject as a new module beats editing an old one and forgets nothing; deleting a module removes its subject's words and gives back other subjects' words.** Three training runs (`GC_gcsr_s0`, `AD_rep_s0`, `AD_rep_s1`) ran out of memory in the extra evaluation after training. Each had saved its checkpoint first, and the checkpoints were scored separately.

16a, deleting one subject's module (mean over the 8 subjects):

| Seed | Own rise | Others' rise | Selectivity | Over-used words | Shared words | Under-used words |
|---|---|---|---|---|---|---|
| 0 | +0.0032 | +0.00006 | 50× | +0.040 | −0.003 | −0.034 |
| 1 | +0.0037 | +0.00011 | 33× | +0.048 | −0.003 | −0.034 |

- Own rise: failed on the small side. +0.0032 and +0.0037 against +0.005 to +0.05; per subject +0.0018 to +0.0051.
- Selectivity at least 10: held, 50× and 33× (team, Stack Exchange: 60×).
- Over-used rise at least twice the shared rise: held on both seeds. The ratio itself is negative, since shared words get slightly better.
- A module raises its subject's over-used words and lowers words the subject under-uses. Deleting it costs +0.04 on the first and gives back 0.034 on the second. The two cancel to the small net rise.

16b, adding philosophy (gain = loss before minus loss after; old subjects = mean change on the 8 trained subjects):

| Arm | Weights trained | Philosophy gain, s0 / s1 | Old subjects, s0 / s1 | Biology, s0 / s1 |
|---|---|---|---|---|
| Label row only | 128 | +0.375 / +0.308 | 0 / 0 | 0 / 0 |
| New module | 11,648 | +0.440 / +0.379 | 0 / 0 | 0 / 0 |
| Edit biology's module | 11,392 | +0.410 / +0.351 | +0.050 / +0.062 | +0.284 / +0.339 |
| Half replay, whole model | 18M | +0.795 / +0.740 | +0.034 / +0.033 | +0.033 / +0.029 |

- New module leaves old subjects unchanged: held. Largest token change 5e-6 and 6e-6.
- New module above label only: held, +0.066 and +0.070.
- New module at least half the edit arm's gain: held. It beats the edit arm by +0.031 and +0.028 at the same size.
- Edit raises biology at least +0.005: held, +0.28 and +0.34. Gain / forgetting 8.1 and 5.7 (team, French edit: 5.2).
- Half replay gains about twice as much on philosophy and moves every old subject by +0.03.

**Plan 17, registered 12-11 13:15 before running: GCSR's modularity against a plain per-token MoE and walled subject experts.** Plan 16 tested GCSR alone. Here the same delete and add tests run on the plain MoE 88 (`A_flat`) and on walls (`A_mix`: 40 shared experts plus 6 private per subject), 2 seeds, same 128 windows per subject. GCSR numbers come from plan 16.

- **17a, deleting a subject.** Plain MoE: ban the subject's 6 most-used experts per layer, and separately its 1 most-used. Walls: ban its 6 private experts. Selectivity = own rise over the other subjects' mean rise. Predictions, both seeds: plain MoE with 6 banned has others at 30% or more of own (selectivity 3.3 or less, as registered for 15b at 11:02); 1 banned, selectivity 5 or less; walls leave others exactly unchanged and raise own by +0.05 to +0.15; selectivity ranks walls above GCSR (50×, 33×) above plain MoE; GCSR's own rise (+0.003) is the smallest of the four.
- **17b, adding philosophy.** 1,500 steps on philosophy only unless stated. Plain MoE: label row only (lr 1e-3, rest frozen); 6 new experts open to every token, plus their router rows and the label row (lr 1e-3, rest frozen); whole model on philosophy only (lr 3e-4); half replay (lr 3e-4). Walls: a new private group of 6 experts for philosophy, plus router rows and label row (lr 1e-3, rest frozen). Gain is measured against each model's own start (walls: the grown model before training). Predictions, both seeds: plain new experts make the old subjects worse by +0.002 to +0.05, because old tokens can route to them; GCSR new module and walls new group change them by 0; plain whole-model fine-tune makes them worse by +0.10 or more; plain replay by +0.01 to +0.05; plain new experts and walls new group (1.19M weights each) end at a lower philosophy loss than GCSR's new module (11.6K); the plain label row gain is within 0.05 of GCSR's. If plain new experts also leave the old subjects unchanged (under 0.001 on both seeds), GCSR's no-forgetting is not distinctive against a per-token MoE.

**Plan 17 result (12-11 14:55, `subj/plan17_an.py`, `runs/plan17_an.log`): GCSR adds a subject as well as walls at a hundredth of the weights, with no forgetting; for deleting, walls are clean and GCSR's module holds little of its subject.** Three training runs (`P17_newexp_s1`, `PH_only_s1`, `PH_rep_s1`) finished all 1,500 steps and saved, then ran out of memory in the extra evaluation after training; the saved checkpoints were scored.

17a, deleting a subject (mean over the 8 subjects, seed 0 / seed 1):

| Model, what is removed | Own rise | Others' rise | Selectivity |
|---|---|---|---|
| Plain MoE, 6 experts | +0.249 / +0.306 | +0.144 / +0.201 | 1.7× / 1.5× |
| Plain MoE, 1 expert | +0.044 / +0.062 | +0.022 / +0.026 | 2.1× / 2.4× |
| Walls, private group | +0.115 / +0.109 | 0 / 0 | ∞ |
| GCSR, module | +0.003 / +0.004 | +0.0001 / +0.0001 | 50× / 33× |

- All five deletion predictions held: plain 6 at 3.3× or less, plain 1 at 5× or less, walls exactly 0 for others with own in +0.05 to +0.15, walls above GCSR above plain, GCSR's own rise the smallest.
- A GCSR module is 20 to 30 times more selective than a plain MoE's experts. But deleting it removes a thirtieth of what deleting a subject's walls removes.

17b, adding philosophy (gain against each model's own start; old subjects = mean change on the 8 trained subjects; seed 0 / seed 1):

| Model, arm | Weights trained | Philosophy gain | Old subjects |
|---|---|---|---|
| GCSR, label row | 128 | +0.375 / +0.308 | 0 / 0 |
| GCSR, new module | 11,648 | +0.440 / +0.379 | 0 / 0 |
| GCSR, edit biology's module | 11,392 | +0.410 / +0.351 | +0.050 / +0.062 |
| GCSR, half replay | all | +0.795 / +0.740 | +0.034 / +0.033 |
| Plain MoE, label row | 128 | +0.288 / +0.251 | 0 / 0 |
| Plain MoE, 6 new experts | 1.19M | +0.312 / +0.264 | +0.002 / +0.005 |
| Plain MoE, whole model on philosophy | all | +0.825 / +0.793 | +0.595 / +0.636 |
| Plain MoE, half replay | all | +0.728 / +0.691 | +0.020 / +0.019 |
| Walls, new private group | 1.19M | +0.440 / +0.348 | 0 / 0 |

- Held: plain new experts make old subjects worse, +0.0023 and +0.0047 (band +0.002 to +0.05); GCSR new module and walls new group change them by 0; whole-model fine-tune +0.59 and +0.64 (at least +0.10); plain replay +0.020 and +0.019 (+0.01 to +0.05).
- Failed: plain new experts and walls new group end at a lower philosophy loss than GCSR's new module. They end higher: 4.507 / 4.521 and 4.476 / 4.486, against 4.406 / 4.414. The 11.6K-weight module gains as much as the walls' 1.19M-weight group and 0.12 more than the plain MoE's new experts.
- Failed: plain label row within 0.05 of GCSR's. GCSR's label row gains 0.087 and 0.057 more.
- The GCSR model trained 3,000 steps longer than the plain and walled models (old subjects 3.869 against 3.927 and 3.961). Gains are measured against each model's own start.

**Plan 18, registered 12-11 14:58 before running: plan 17's adding test at equal training.** In plan 17 the GCSR model had 3,000 more steps than the plain and walled models. Here the plain model and the walls get the same 3,000 steps (lr 3e-4, same data, no GCSR), then the same additions: plain label row, plain 6 new experts, walls new private group (1,500 steps on philosophy, lr 1e-3, rest frozen). 2 seeds, same 128 windows per subject, gain against each model's own start.

- Predictions, both seeds: GCSR's new module (+0.440, +0.379) still beats plain new experts by at least 0.05; GCSR's label row (+0.375, +0.308) still beats the plain label row by at least 0.03; walls' new group lands within 0.05 of GCSR's new module; plain new experts still make the old subjects worse (above +0.001).
- If plain new experts come within 0.05 of GCSR's new module on either seed, plan 17's lead over plain new experts came from the extra training.

**Plan 19, registered 12-11 15:17 before running: the add test on Zach's own GCSR-SEM-K10, retrained small.** Plan 18 stopped at 15:15 before any result: the user asked for Zach's exact method. Code, data, semantic clusters, losses, router prior, persistent KL (λ 0.0095), ranks 28/22 and LR schedule come unchanged from his bundle (`subj/zach_bundle`, two shims in `zach_common.py`: bundle root, and RoPE angles computed on the CPU because the Mac GPU has no float64). For time: 4 layers, width 256 (28M weights, 12.9M of them the 50,304-token embedding), 16 rows of 1,024 tokens per step, 8M training tokens, 1 seed; the prior holds and ends at the same fractions of training as his. arXiv q-bio is held out of training and its semantic cluster dropped (K = 4 on cs, math, physics, stat), so q-bio can be added afterwards. Rival: his TOKEN-4 backbone, same size, data and steps. Routing stays label-free: every new router row starts at zero and is trained.

- Add q-bio, 1.5M q-bio tokens, rest frozen unless stated. GCSR: new module (a 5th module outside the centering, its router row, KL to the new cluster on q-bio); edit (the module of the old cluster closest to q-bio, routing frozen); replay (whole model, half q-bio). TOKEN-4: 4 new experts and their router rows; replay.
- Predictions: GCSR's new module makes the 4 old subjects worse by less than TOKEN-4's new experts do; TOKEN-4's new experts gain more on q-bio than GCSR's new module (46 times the weights); editing makes the old subjects worse by more than the new module; both replays gain the most on q-bio and make the old subjects worse by +0.01 to +0.05. GCSR beats TOKEN-4 on the 4 trained subjects by 0 to +0.03 before any addition.
- If GCSR's new module forgets within 20% of TOKEN-4's new experts, its no-forgetting advantage needs the label gate of plans 16 and 17 and does not hold under label-free routing.

Stopped 12-11 20:36 by the user, before any result. Both bases trained (8M tokens, `runs/zach/base_*_s0.log`) and the GCSR new-module addition finished (`ckpt/zach/add_new_s0.pt`); no model was scored. From 16:16 to 20:25 the queue's memory guard stopped and restarted the TOKEN-4 addition every two minutes, because that job alone uses about 11 GB, above the 11.2 GB stop line. None of the predictions above was tested.

**Commit when confident, registered 12-10 07:16 before running.** The fixed blend commits every document at token n. On Wikipedia at n 16 that failed: 2–4% of articles commit wrong, and a wrong language costs 11 to 12 times the gain. Instead each document commits at the first token where one model holds weight τ or more, or at token n_max. Easy documents stop early and ambiguous ones keep blending. Same scores, no new runs (`softdoc_adapt.py`). β, the generalist prior, τ and n_max are picked on even documents under a compute budget, and reported on odd ones. The budgets are the fixed blend's own compute at n 16 and n 32.

- At the n 32 budget I predict the confident commit keeps at least 97% on all four tiny cases: Stack Exchange and Wikipedia, both seeds.
- At the n 16 budget I predict at least 85% on Wikipedia, against 35% and 58% for the fixed blend.
- If it keeps under 2 points more than the fixed blend at equal compute in every case, confidence adds nothing.

Result, 12-10 07:25 (`runs/softdoc_adapt.log`), odd documents:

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

### Stage 4 writes the report section

Claims A and C, each with its table, and the equal-disk tie as the negative result. One figure: loss against disk at fixed time per token, with the per-token MoE curve and the subject-level points.

The frame joins my results to the team's 104M record (`summary.md`, 12-08). At equal total weights, subject structure is worth about zero on real text at both scales: −0.005 on the tiny model, +0.0004 to +0.0015 at 104M. The win comes from trading disk for loaded memory. It is largest when the generalist is out of room: 81 training tokens per weight on MoE 8 here, 2.3 in the team's runs.

Related work for Claim A:

- DEMix (Gururangan et al. 2022) trains domain experts at equal inference cost.
- Branch-Train-Merge (Li et al. 2022) branches domain copies from a trained seed model. That is my recipe.
- c-BTM (Gururangan et al. 2023) does the same with k-means clusters in place of labels.

My addition is the test against per-token MoEs at equal time per token and loaded memory: the 88-expert base, the carved and retrained rival, and the equal-disk tie.

## Dropped

| Item | Reason |
|---|---|
| Walls trained from scratch on real text | 4 designs, 0 wins |
| Last-layer walls | Failed on seeds |
| Lookup shelf | Off goal since 11-30 |
| Distilled MoE 8 rival | Carved rival covers equal memory |
| MoE 704 rival for plan 7 | Over 20 h |
| Idle timing re-run | Needs a quiet machine; stopped 12-07 |
