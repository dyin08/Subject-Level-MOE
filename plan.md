# Plan: a clearly better subject-level MoE

Written 2026-12-07 15:50. Covers 12-07 to 12-11, when the report is due. Evidence is in `summary.md`, theory in `theory.md`. All losses are validation cross-entropy in nats per token; a positive gain means the subject-level design is better.

## The bar is +0.03 on 7 of 8 subjects and 2 seeds

I count a result as clearly better when four things hold:

- a paired gain of at least 0.03 over the strongest rival under the same constraint;
- at least 7 of 8 subjects;
- two seeds;
- the prediction was written before the run.

Seed noise on the tiny model is about 0.01, so 0.03 is three times noise.

## One claim clears the bar on one seed: +0.136 at equal time and memory

| Comparison | Held equal | Gain | Subjects | Seeds |
|---|---|---|---|---|
| MoE-8 subject experts vs MoE 8 generalist | time, memory, steps | +0.136 | 8 of 8 | 1 |
| Dense subject experts vs dense generalist | time, memory, steps | +0.209 | 8 of 8 | 1 |
| MoE-8 subject experts vs carved MoE 88 | time, memory, steps | +0.027 | 8 of 8 | 1 |
| MoE-8 subject experts vs MoE 88 | disk, time, steps | −0.010 | 2 of 8 | 1 |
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

**Claim A, memory-bound serving.** At equal time per token and equal loaded weights, a subject-level MoE beats every per-token MoE. The price is disk. It holds for MoE 8 on one seed. It still needs a second seed, the strongest per-token base, a label-free chooser and a larger model.

**Claim B, equal disk.** A per-token MoE with a subject-level trunk beats the same MoE given the same extra weights as per-token experts, at equal time, memory and steps. It is untested. It is my main bet for a broad win.

**Claim C, a new subject arrives.** Keeping the old model and adding one copy for the new subject beats the best single-model update on old and new subjects at equal update steps. The numbers exist on two seeds (Phase 15) and were never read this way.

## Schedule

| Stage | Runs | Compute (h) | Finish |
|---|---|---|---|
| 0 | Plan 6, plan 7 | 10 | 12-08 03:00 |
| 1 | Parts frontier (plan 8) | 9 | 12-08 11:00 |
| 2 | Second seed, equal-disk rivals, label-free chooser | 12 | 12-09 08:00 |
| 3 | Full width | 12 | 12-10 00:00 |
| 4 | Report section | 0 | 12-10 18:00 |

Finish times assume mains power and an open lid.

### Stage 0 settles Claim A on the tiny model

Plan 6 repeats the three real-text claims on seed 1. Claim A stands on two seeds if subject experts beat the MoE 8 generalist by 0.08 or more.

Plan 7 makes subject copies of MoE 88 on two seeds. The registered band is +0.03 to +0.12. Two predictors disagree inside it. The gain law fitted to the dense and MoE 8 results gives +0.087. The short-training results on a 64-expert base (+0.015 to +0.02), scaled by the two- to four-fold rise seen with room, give +0.03 to +0.08.

- At +0.03 or more on both seeds, Claim A holds for the strongest per-token MoE I can train.
- Below +0.02, Claim A is a small-generalist result and the report says so.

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

### Stage 2 tests Claim B against equal disk, or doubles down on Claim A

If the gate passes:

- the winning part on seed 1, from plan 6's seed-1 generalists;
- rival 1: the generalist grown by the same number of weights as per-token experts (MoE 88 to MoE 113 for trunks), all weights trained, 20,000 mixed steps;
- rival 2: MoE 113 from scratch for 110,000 steps.

I predict both rivals gain under 0.015 over MoE 88. Claim B lands if the part beats both by 0.03 on two seeds.

If the gate fails, the same compute goes to Claim A: the MoE 8 recipe on Wikipedia in eight languages as a second dataset.

In either case I run the label-free chooser for the MoE-8 subject experts, with no training. It tries all 8 experts on the first 16, 32 or 64 tokens and commits to the best one only when its lead passes a threshold. Otherwise it stays with the generalist. I predict it keeps at least half of the told-the-subject gain with under 3% wrong picks. Dense experts kept 49% without the threshold.

Claim C costs no compute. I recompute it from `runs/add.jsonl` and write it up.

### Stage 3 checks the surviving claims at full width

Full width (256 wide, context 256, 2 layers), MoE 8, real text. The base trains 45,000 steps. Then come 16,000 more steps for three arms: the generalist, full copies, and the stage 1 winning part. The gain law says the gain shrinks as the base improves, so I predict full copies at +0.04 to +0.10. Below +0.03, Claim A is a tiny-model result.

### Stage 4 writes the report section

Three claims, each with its table. One figure: loss against disk at fixed time per token, with the per-token MoE curve and the subject-level points.

## Dropped

| Item | Reason |
|---|---|
| Walls trained from scratch on real text | 4 designs, 0 wins |
| Last-layer walls | Failed on seeds |
| Lookup shelf | Off goal since 11-30 |
| Distilled MoE 8 rival | Carved rival covers equal memory |
| MoE 704 rival for plan 7 | Over 20 h |
| Idle timing re-run | Needs a quiet machine |
