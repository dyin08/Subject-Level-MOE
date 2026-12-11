# Theory: why subject experts win, lose or tie

Written 2026-12-02. Companion to `summary.md`. Every number here is recomputed from saved results by `subj/theory_fit.py` (no training). Each result is labelled:

- **Proved:** follows from the definitions, with the assumption stated.
- **Tested:** a model fitted on some measurements that predicted others it was not fitted on.
- **Fitted only:** describes the data but has not yet predicted anything; its predictions are listed in section 9 so the queued runs can test them.

| # | Result | Status | Headline |
|---|---|---|---|
| 1 | Walls are a special case of a flat MoE told the subject | Proved | Every win of walls is a learning effect, never extra capacity |
| 2 | The conflict data is a per-subject relabelling | Proved | An ideal design pays nothing for conflict; walls remove 37–56% of the cost, mixed 17–25% |
| 3 | Top-1 MoEs with equal expert width do equal arithmetic per token | Proved | With ideal kernels MoE 88 costs at most 1.022× MoE 8 per token |
| 4 | Inference overhead is a fixed cost per expert call (GPU) | Tested (GPU); fails on CPU | 0.31 ms per call explains 83–97% of MoE 88's extra GPU time; with fixed-capacity dispatch MoE 88 costs 1.00–1.07× MoE 8 at batch ≥ 16 |
| 5 | Training overhead is padding × load imbalance | Tested, no free parameters | Predicts 1.234× large-batch step ratio; measured 1.259× |
| 6 | Equal-time break-even | Proved, given the learning curve | Subject experts win at equal time iff MoE 88's step costs more than 1.093× a MoE-8 step; with ideal kernels they lose by 0.007 |
| 7 | Conflict dose-response is linear | Fitted on 6 + 4 points | Walls break even at 31% shuffled tokens, mixed at 16% |
| 8 | Walls = knowledge gain − copying damage | Identity (exact) + tested law (predicted $m$ = 16 to 0.001); placement tested | Group size repairs copying, not knowledge. Placement: on seed 0, walls in the last layer only won (+0.048) and in the first layer only lost (−0.083), but last-layer walls are seed-unstable (+0.048, +0.018, −0.103; mean −0.013), so placement is not a reliable fix. An always-on shared expert is: +0.073 against flat + shared expert over 3 seeds, 8/8 on every seed. On real Stack Exchange text last-layer walls also remove the copying damage but still lose (−0.025, all on new targets) |

---

## 0. Setup and notation

- **Experts:** a top-1 MoE layer has $E$ experts. Each is an FFN $f_e(x) = W^{(2)}_e\,\mathrm{gelu}(W^{(1)}_e x)$ with the same hidden width $h$.
- **Routing:** the router scores each expert as $r_e(x) = w_e^\top \mathrm{LN}(x)$. A token goes to the top-scoring expert $e^* = \arg\max_e r_e$ and the output is $p_{e^*} f_{e^*}(x)$, where $p = \mathrm{softmax}(r)$.
- **Subjects:** there are $S = 8$. Each document's subject $s$ is known, and a learned label embedding $c_s$ is added to the input in every arm (`--cl_embed lab8`).
- **Walls** ("subject groups"): the experts are split into $S$ disjoint groups $G_1, \dots, G_S$ of $m = E/S$ experts, and a token of subject $s$ may only use $G_s$, i.e. $e^* = \arg\max_{e \in G_s} r_e$ with the softmax taken over $G_s$.
- **Flat:** the same model with no mask.
- **Mixed:** some experts are open to all subjects (shared) and the rest are walled.

---

## 1. Walls are a special case of a flat MoE told the subject (proved)

**Assumption (subject is readable).** At each MoE layer the subject is linearly separable from $\mathrm{LN}(x)$ with a margin. That is, there are vectors $a_1, \dots, a_S$ and $\gamma > 0$ such that for every token of subject $s$:

$$a_s^\top \mathrm{LN}(x) - \max_{s' \neq s} a_{s'}^\top \mathrm{LN}(x) \ge \gamma.$$

The label embedding is added at the input and carried by the residual stream, so this holds unless the network actively erases the label.

**Proposition 1.** Take any walled model with parameters $\theta$. Build a flat model with the same $\theta$ except that the router rows become $w'_e = w_e + \lambda\, a_{g(e)}$, where $g(e)$ is the group of expert $e$. As $\lambda \to \infty$, the flat model's routing equals the walled routing on every token, and its loss converges to the walled loss. Hence

$$\min_\theta L_{\text{flat}+\text{label}}(\theta) \le \min_\theta L_{\text{walls}}(\theta).$$

**Proof.**
- **Argmax stays in the group.** For a token of subject $s$, every expert in $G_s$ gets the same bonus $\lambda a_s^\top \mathrm{LN}(x)$. Every expert outside gets at most $\lambda(a_s^\top \mathrm{LN}(x) - \gamma)$. So any in-group expert out-scores any out-of-group expert by at least $\lambda\gamma - \Delta_{\max}$, where $\Delta_{\max}$ is the largest gap between two original scores. Once $\lambda\gamma > \Delta_{\max}$, the argmax lies in $G_s$.
- **Same choice inside the group.** The bonus is the same for every in-group expert, so the argmax within $G_s$ is the walled argmax.
- **Same gate.** The probability on out-of-group experts is at most $(E - m)\, e^{-(\lambda\gamma - \Delta_{\max})} \to 0$. So the full softmax probability of the chosen expert converges to its softmax probability within the group, which is the walled gate.
- **Same loss.** The layer output is continuous in the gate, and the rest of the network is identical, so the loss converges. ∎

**Strict inclusion.** The reverse fails. A walled model cannot send a token to an expert outside its group, so whenever the best expert for some token lies in another subject's group, flat can do strictly better.

**Consequence.** Walls never add expressive power. Every measured win of walls is a learning effect: inductive bias, how well each part learns from limited data, or how training finds its solution. The result covers mixed walls too: give the shared experts no bonus.

**Why flat does not find the walled solution (remark, not proved).**
- Under top-1 routing the router gets a gradient only through the chosen expert's gate, $\partial L / \partial r_j = (\partial L / \partial p_{e^*})\, p_{e^*} (\delta_{j e^*} - p_j)$. It never learns what an unchosen expert would have done.
- Routing by subject pays off only once experts have specialised by subject, and experts specialise only if routing sends them one subject. Walls break this chicken-and-egg problem by construction.
- **Evidence:**
  - Flat models told the subject route only partly by subject: layer-1 NMI 0.41–0.52, against 0.68–0.78 for walls (full width and tiny, maximum conflict).
  - At the same storage they stay 0.04–0.05 behind walls on targets the model has to know (section 8).

---

## 2. The conflict data is a per-subject relabelling (proved)

`CONFLICT=c` applies a fixed permutation $\pi_s$ of the ids $300, \dots, 299 + c$ to every token of subject $s$, in training and validation alike.

**Proposition 2.** For each subject, the conflict text is the original text with token ids renamed by $\pi_s$. Take any model on the original data, and give it per-subject input and output embedding tables: row $\pi_s(i)$ of subject $s$'s tables is set to row $i$ of the original. That model scores exactly the original loss on the conflict data. An architecture with per-subject embeddings therefore pays nothing for conflict.

**Consequences.**
1. **What the benchmark measures.** It tests how well an architecture can implement eight relabellings with shared embeddings, not new subject knowledge. Walls inside the FFN only partly emulate per-subject tables, and per-subject tables would solve the benchmark outright. The report should present it as a test of resolving conflicting token meanings, not as evidence about natural subjects.
2. **How much of the conflict cost each design removes.** "Conflict cost" here is the loss at shuffled share $f$ minus the loss at $f = 0$, divided by $f$ (tiny model, 88 experts; `theory_fit.py` D):

   | Design | Conflict cost per unit of $f$ | Share removed vs flat |
   |---|---|---|
   | Flat | 1.21–1.34 | — |
   | Walls (11 private per subject) | 0.59–0.79 | 37–56% (more at low conflict) |
   | Mixed (40 shared + 6 private) | 1.01–1.11 | 17–25% |

   The ideal design (Proposition 2) has cost 0.
3. **Copying is the same in every subject.** If an id appeared earlier in the window, the right prediction is that same id, whatever the subject. Copying is the skill all subjects share most exactly, and walls force each subject to learn it separately (section 8).

---

## 3. Equal arithmetic per token (proved)

**Proposition 3.** Top-1 MoE layers with the same expert width $h$ apply exactly one expert per token, so the FFN arithmetic per token is the same for every $E$. Only the router differs, at $2dE$ FLOPs per token per layer.

For the tiny model ($d = 128$, $h = 384$, 2 layers, $T = 128$, $V = 4{,}096$):
- A token costs 1,835,008 FLOPs in the forward pass (the 4,096-word output layer is 57% of it).
- MoE 88's router adds 45,056 FLOPs, against 4,096 for MoE 8.
- With ideal kernels the step-time ratio is therefore at most **1.022**.

Any larger measured ratio comes from the implementation: padding, per-call overhead, or optimizer and indexing kernels.

**The advantage that does not depend on implementation is resident memory.** A document routed by subject needs only its own expert model in memory: 2.3M weights for a MoE-8 subject expert, against 18.0M for MoE 88, which needs all of its experts unless pruned. Its accuracy is level with MoE 88 at equal steps (3.423 vs 3.413). MoE 88 cut to each subject's 8 most-used experts and retrained with the same recipe and steps scores 3.450 (plan 5), so the small-MoE subject expert is the better model at that memory.

---

## 4. Inference overhead: a fixed cost per expert call (tested on GPU; fails on CPU; removed by fixed-capacity dispatch)

- **The benchmark.** `bench_time.py` runs a MoE layer as a Python loop over the experts used, with a GPU sync on each call. With $N$ tokens and a uniform router, a layer calls $E(1 - (1 - 1/E)^N)$ distinct experts.
- **The model.** MoE time minus dense time equals $\kappa \cdot (\text{expert calls}) + \delta \cdot N$.
- **The fit.** $\kappa$ and $\delta$ were fitted on MoE 88 alone at batch 1, 16, 64 and 256: two parameters, four points.

**GPU:** $\kappa = 309\,\mu$s per call, $\delta = 0.35\,\mu$s per token. The model reproduces MoE 88 within 2% at all four batch sizes. Per-call cost is 97%, 95% and 83% of MoE 88's extra time at batch 16, 64 and 256.

| MoE 8, not used in the fit | Batch 1 | 16 | 64 | 256 |
|---|---|---|---|---|
| Observed overhead (ms) | 8.3 | 6.3 | 7.7 | 11.5 |
| Model (ms) | 5.0 | 5.7 | 7.8 | 16.4 |
| Error | −40% | −10% | +2% | +43% |

So the per-call term is confirmed where it dominates, but the per-token term differs between MoE 8 and MoE 88.

**CPU:** the model fails, even on the MoE 88 points it was fitted to (+96% and −20%). On CPU the overhead grows with tokens, not calls: 3.1, 8.9, 18.3 and 34.1 ms at batch 1 to 256.

**Conclusion.** On the GPU, MoE 88's "5.7× slower than MoE 8" at batch 16 is the cost of 176 synchronised Python calls per forward pass, not of the design. A batched dispatch with no per-expert sync should bring the GPU ratio near 1.

**Test (12-05, `runs/bench2*_*.jsonl`): it does.** Fixed-capacity dispatch (every expert gets $\lceil 1.25N/E \rceil$ slots, no host sync, overflow dropped), microseconds per token, GPU:

| MoE 88 / MoE 8 | Batch 1 | 16 | 64 | 256 |
|---|---|---|---|---|
| Old loop (one synced call per expert) | 6.20 | 7.06 | 3.73 | 1.90 |
| Fixed capacity, tiny model | 1.29 | **1.07** | **1.00** | **0.83** |
| Fixed capacity, full width | 1.47 | **1.02** | **1.02** | — |

- At batch ≥ 16 MoE 88 costs the same as MoE 8 (prediction: ≤ 1.2). One subject's walled group served alone (MoE 11) costs the same as MoE 8 (4.55 against 4.76 µs at batch 16, tiny; 7.98 against 9.04, full width).
- Caveat: another GPU job (outside this project) ran during the benchmark, which inflates absolute times and the old loop's ratios (7.06 here against 3.20 on an idle machine). An idle-machine re-run is queued (`bench3_q.sh`).
- CPU, fixed capacity: 1.24 / 1.46 / 1.06 (tiny, batch 16 / 64 / 256), 1.14 / 1.07 (full width, batch 16 / 64). Closer to 1 than the loop, but noisier.
- **Consequence for the goal.** With a fair dispatch, equal inference time means equal steps and equal arithmetic. Subject experts get no speed advantage from serving fewer experts; any win must be an accuracy win at equal steps.

---

## 5. Training overhead: padding × load imbalance (tested, no free parameters)

The training dispatch pads every expert's batch to the busiest expert's count. Its FFN therefore does $\phi$ times the necessary work, where the padding factor $\phi$ is the busiest expert's load divided by the mean load.

- **The model.** If a balanced FFN takes a share $s$ of the per-token time, per-token cost is proportional to $(1 - s) + s\,\bar\phi$, where $\bar\phi$ is the padding factor averaged over the layers.
- **$s$, measured independently.** From the GPU inference sweep of dense FFN width at batch 256: 1.76, 1.99, 2.44 and 3.36 µs per token at width 384, 768, 1536 and 3072. That gives a slope of 0.0006 µs per unit of width, so $s = 0.130$.
- **$\bar\phi$, measured independently.** From the speed-test runs' own routing at batch 256: MoE 88 2.64 and 3.52 (mean 3.08); MoE 8 1.20 and 1.25 (mean 1.22).
- **Prediction:** large-batch step ratio $\frac{0.87 + 0.13 \times 3.08}{0.87 + 0.13 \times 1.22} = 1.234$.
- **Measured:** 1.259, the marginal ratio between batch 64 and 256. That is within 2% with no fitted parameter.

**Fixed overhead per step.** A straight-line fit of step time against batch gives an intercept of 85 ms for MoE 88 and 24 ms for MoE 8. The 62 ms difference is not explained by FLOPs; it is likely the optimizer and indexing kernels. That fixed cost is why the ratio is 3.2 at batch 16.

**Conclusion.** Everything that makes a MoE-88 training step dearer than a MoE-8 step is either fixed per-step overhead or padding multiplied by imbalance. Neither is a property of routing by token as such.

---

## 6. Equal training time: when do subject experts win? (proved, given the learning curve)

- **Budget (Phase 23).** MoE 88 trains for 90,000 steps. The subject route spends 30,000 MoE-8 steps on a base, then gives each of 8 experts $n = (90{,}000\, r - 30{,}000)/8$ own-subject steps. Here $r$ is MoE 88's step time divided by a MoE-8 step time; an expert step costs the same as a MoE-8 step.
- **Learning curve.** Expert loss is taken as linear in $\log n$ through the two measured points: 7,500 steps gives 3.423, and 32,402 steps gives 3.311.
- **Rival.** MoE 88 scores 3.413.

**Break-even.** The experts tie MoE 88 at $n^* = 8{,}547$ steps, which means $r^* = 1.093$. **At equal training time, subject experts win if and only if a MoE-88 step costs more than 1.093× a MoE-8 step.**

| Step-time ratio $r$ | Where it comes from | Steps per expert | Lead over MoE 88 |
|---|---|---|---|
| 3.195 | measured, batch 16 | 32,197 | +0.102 |
| 1.361 | measured, batch 256 | 11,567 | +0.023 |
| 1.234 | padding model, large batch (section 5) | 10,134 | +0.013 |
| 1.022 | ideal kernels (section 3) | 7,751 | **−0.007** |

The batch-256 row assumes an expert step costs the same as a MoE-8 step. `spd2_an.py` used the measured expert time, which was taken on battery, and got +0.015.

**Conclusion.** The equal-time win comes from our implementation: fixed overhead at small batch, padding at large batch. With kernels that do equal work for equal arithmetic, the subject route loses by 0.007, the same tie as at equal steps. The report should say so.

---

## 7. Conflict dose-response is linear in the shuffled share (fitted on 10 points)

Gap between walls and flat (positive means walls are better) against $f$, the share of target tokens whose id is shuffled. Tiny model, 88 experts; seeds averaged where there are 3.

| Shuffled ids | $f$ | Walls (11 per subject) | Mixed (40 shared + 6 private) |
|---|---|---|---|
| 0 | 0.000 | −0.163 | −0.039 |
| 100 | 0.133 | −0.064 | +0.006 |
| 500 | 0.319 | +0.037 | +0.034 |
| 1,000 | 0.410 | +0.057 | — |
| 2,000 | 0.517 | +0.077 | +0.067 |
| 3,700 | 0.617 | +0.114 | — |
| **Fit** | | **0.433 f − 0.134** (R² 0.947) | **0.197 f − 0.031** (R² 0.968) |
| **Break-even** | | $f^* = 0.31$ (about 470 ids) | $f^* = 0.16$ (about 130 ids) |

- **Reading:** gap $= (\text{conflict cost removed per unit } f) \times f - (\text{cost of not sharing})$.
  - Walls remove more conflict cost: slope 0.43 against 0.20.
  - Walls also pay a larger cost for not sharing: 0.13 against 0.03.
  - Mixed trades a smaller gain for a smaller cost, so it breaks even at lower conflict.
- **Residuals:** the largest are at $f = 0$ (−0.029) and $f = 0.32$ (+0.033), within the seed-to-seed spread of the gap (0.014–0.038).
- **What would falsify the linear model:** any shuffle level whose gap lies more than about 0.04 from the line.

---

## 8. Walls = knowledge gain − copying damage (identity, plus a fitted law)

Split every target token by whether it already appeared earlier in the window: repeated or new. The pooled gap then decomposes exactly as

$$\Delta = \pi_{\text{new}}\,\Delta_{\text{new}} + \pi_{\text{rep}}\,\Delta_{\text{rep}}, \qquad \pi_{\text{new}} = 0.574,\ \pi_{\text{rep}} = 0.426.$$

Full width, 2 layers, maximum conflict:

| Private experts per subject $m$ | $\Delta_{\text{new}}$ | $\Delta_{\text{rep}}$ | $\Delta$ | Repeated-target loss, flat → walls |
|---|---|---|---|---|
| 4 (32 experts) | +0.047 | −0.187 | −0.053 | 2.813 → 2.999 |
| 11 (88 experts) | +0.045 | −0.029 | +0.013 | 2.806 → 2.835 |
| 16 (128 experts), run after the fit | +0.085 | −0.013 | +0.043 | 2.823 → 2.836 |

**Findings.**
- **Knowledge.** Walls gain about +0.046 on new targets, the same with 4 and with 11 experts per subject.
- **Copying.** Walls lose on repeated targets, and group size changes only this term.
- **Flat's copying is not limited by expert capacity.** Flat's repeated-target loss is 2.813 with 32 experts and 2.806 with 88.
- **Reading, from Proposition 2 (consequence 3):** copying is identical in every subject. A flat model learns it once; walls make each subject relearn it in its own experts.
- **The tiny model barely copies** (flat repeated-target loss 3.62, against 2.81 at full width). So copying damage is small there, and walls win there.

**Seed 1 (arrived after the fit):** at $m = 11$, $\Delta_{\text{new}} = +0.075$, $\Delta_{\text{rep}} = +0.004$, $\Delta = +0.045$. The walls arm barely moved (3.831 → 3.846); the flat arm moved by 0.047 and copies worse on seed 1 (repeated-target loss 2.888 against 2.806). So $g$ is not constant across seeds: its spread is the flat rival's seed noise, and the law below (fitted on seed 0) understates the walls at $m = 11$ by about 0.03 on seed 1.

**Fitted law (fitted on $m$ = 4 and 11; tested at $m$ = 16).**
- Copying damage $\Delta_{\text{rep}}(m) = -2.42\, m^{-1.85}$. **Tested:** it predicted $-0.014$ at $m = 16$; measured $-0.013$. Refit on all three points: $-2.62\, m^{-1.90}$. A two-parameter alternative with a floor, $\Delta_{\text{rep}} = +0.051 - 0.947/m$, fits the three points to within 0.006.
- Knowledge gain $g$: assumed constant at $+0.046$. **Failed at $m = 16$:** $+0.085$. About half of the rise is the flat rival's new-target loss getting worse with 128 experts (4.614 → 4.637), half the walls improving (4.569 → 4.552). With seed noise in the flat arm of about 0.03 (seed 1 above), $g$ is better read as $+0.05$ to $+0.08$ than as a constant.
- Break-even: $m^* \approx 7$ private experts per subject (7.3 from the original law; 7.3 again under the $1/m$ law with the mean $g$). Above it walls win, and the margin grows with $m$: $-0.053$, $+0.013$, $+0.043$ at $m$ = 4, 11, 16.

**Two contradictions this does not explain.**
1. On the tiny model, 4 experts per subject also removed the knowledge gain: new targets +0.004 against a large gain with 11. So at tiny width the knowledge term depends on group size too.
2. Mixed walls (16 shared + 2 private, 4 layers) lose almost as much on repeated targets (−0.135) as all-private walls, even though shared experts are on offer.

The second suggests that copying needs something on every token's path, not merely available as a top-1 alternative. Two hypotheses, which predict opposite things:
- **H_out:** the damage comes from the last FFN writing a subject-specific guess over the copied signal.
- **H_in:** the damage comes from early walls corrupting the features attention matches on. *(Favoured by seed 0 alone; withdrawn 12-06 after last-layer walls lost copying on seed 2, repeated −0.182.)*

---

## 9. Registered predictions (written 12-02 before the results)

| Run | Prediction from the theory | What would falsify it |
|---|---|---|
| `plan1` (2): always-on shared expert, 4 per subject | If it carries the shared copying skill: $\Delta_{\text{rep}} \to 0$, $\Delta \approx +0.027$ (section 8). | $\Delta \le 0$ with $\Delta_{\text{rep}}$ still below −0.10: copying damage is not about a missing shared path. **Outcome (12-02): $\Delta = +0.067$, $\Delta_{\text{rep}} = +0.070$, $\Delta_{\text{new}} = +0.063$.** Not falsified; the direction held, and the size beat the prediction because the shared expert also *hurts* flat (−0.028, repeated −0.105). Against the best flat model (no shared expert) the walls lead by +0.039. The missing shared path was the copying damage. |
| `plan1` (3): walls in one layer only | H_out: walls only in layer 0 give $\Delta \in [0, +0.027]$; walls only in layer 1 give $\Delta \in [-0.079, -0.053]$. H_in: the reverse. | The two orders tell H_out and H_in apart. Both near −0.03 would mean placement does not matter. **Walls in layer 0 only (12-02): $\Delta = -0.083$, $\Delta_{\text{rep}} = -0.216$, $\Delta_{\text{new}} = +0.021$**, outside H_out's interval $[0, +0.027]$. H_out is falsified for layer 0; H_in is favoured. **Walls in layer 1 only: $\Delta = +0.048$ (8/8), $\Delta_{\text{rep}} = +0.100$, $\Delta_{\text{new}} = +0.007$.** H_in is confirmed: copying damage enters through early walls, and output-side walls are safe and even help. |
| `plan1` (1): flat 88 with stronger balancing | Proposition 1: walls can only lose ground as flat's optimisation improves. Section 5: better balance lowers $\bar\phi$, so the balanced flat 88 trains faster per token. | Walls' lead grows against the balanced flat. **Tiny outcome (12-02): the lead grew, 0.11 → 0.15; balance made flat worse (4.692 / 4.701 against 4.652).** This row was badly framed: it equated better balance with better optimisation, and the data says they differ. Forced balance is a constraint, not an improvement, so it does not bear on Proposition 1. The speed half cannot be checked: the laptop slept during these runs. **Full width:** balanced flat (aux 0.05) is worse by 0.024, almost all on repeated targets (−0.049), and walls lead it by +0.037. Forced balance mainly damages the flat model's copying. That fits section 8: the flat model's uneven load is partly the shared copying skill living in a few busy experts. |
| 8 private per subject (64 experts), full width | $\Delta = +0.004$ (break-even) | Outside ±0.03 |
| 16 private per subject (128 experts), full width | $\Delta = +0.020$, $\Delta_{\text{rep}} = -0.014$ | $\Delta < 0$. **Outcome (12-05): $\Delta = +0.043$ (8/8), $\Delta_{\text{rep}} = -0.013$, $\Delta_{\text{new}} = +0.085$.** The copying prediction held to 0.001; the total beat it because the knowledge term was not constant. Not falsified. |
| Plan step 4: batched dispatch, no per-expert sync | GPU inference ratio MoE88/MoE8 ≤ 1.2 at batch ≥ 16 (section 4). Training ratio ≈ 1.2 at batch 256 (the 62 ms fixed overhead remains), approaching 1.022 at large batch. | GPU inference ratio above 2 **Outcome (12-05): 1.07 / 1.00 / 0.83 at batch 16 / 64 / 256 (tiny), 1.02 / 1.02 (full width); MoE 11 ≈ MoE 8.** Held, on a machine with another GPU job running; idle re-run queued. |
| Equal-time comparison with fair kernels | Lead below +0.01 at batch ≥ 64 (section 6) | Lead above +0.03 |
| `plan2` (1): which experts handle repeated targets | Flat 88 (aux 0.01), layer 1: its 5 busiest experts' tokens are at least 60% repeated targets (base rate 43%). The balanced flat has lower copy specialisation. Walls with 4 per subject have lower within-subject copy specialisation than with 11. | 5 busiest experts near the 43% base rate. **Outcome (12-03): falsified.** The busiest experts take 40–47% repeated targets (base 43%), expert–repeated NMI is 0.01–0.02, and there are no copy experts. Copying is not concentrated in experts. |
| `plan2` (3a): MoE 88 cut to each subject's k experts | k = 8 (equal memory to a MoE-8 subject expert) costs MoE 88 at least 0.10, so subject experts beat it by at least 0.08; k = 32 within 0.03 of the full MoE 88 | Pruned k = 8 within 0.03 of the full MoE 88. **Outcome (12-03): k = 8 6.611, k = 16 5.517, k = 32 4.306 against full MoE 88 3.413 and subject experts 3.423.** The first part held by far; k = 32 failed. Per-token routing spreads each subject over nearly all experts, so a small per-subject budget cannot hold them (no retraining after pruning). |
| `plan3`: walls only in the last layer on real text (11 per subject) | H_in: shared early layers keep what subjects have in common, so the knowledge loss of walls everywhere (Stack Exchange new targets −0.113) mostly goes away. Stack Exchange −0.03 to +0.01; languages (mid size) +0.01 to +0.03. | Stack Exchange below −0.06: walls cost knowledge even in the last layer alone. **Stack Exchange outcome (12-05): $\Delta = -0.025$ (0/8), $\Delta_{\text{new}} = -0.039$, $\Delta_{\text{rep}} = -0.001$.** Inside the interval, at its low end; not falsified. Copying damage vanishes, as H_in says, and two thirds of the knowledge loss goes away. The rest stays: on real text no knowledge term is left to gain. Languages run dropped 12-06 (design withdrawn on seeds). |
| `plan4` B: seeds 1 and 2 of the two winning designs (4 per subject, full conflict) | Both are learning effects (Proposition 1), so they should survive a change of seed if the mechanism (shared path for copying) is real. Shared-expert walls vs flat + shared expert: 3-seed mean +0.05 ± 0.02. Last-layer walls vs plain flat: +0.04 ± 0.02. Each design positive on every seed. | 3-seed mean below +0.01 for either design. **Seed 1 (12-06): shared-expert walls +0.066 (8/8), last-layer walls +0.018 (8/8); 2-seed means +0.066 and +0.033.** **Seed 2: last-layer walls −0.103 (0/8; repeated −0.182). 3-seed mean −0.013: falsified, design withdrawn.** **Shared-expert walls seed 2: +0.087 (8/8); 3-seed mean +0.073 (s.d. 0.012), positive on every seed and subject: held** (size just above the band). Against the plain flat +0.046 (s.d. 0.011). |
| `plan4` B0: last-layer walls + shared expert (seed 0) | Additive model (layer-wise effects measured against the plain flat: flat + shared expert new +0.032 / repeated −0.105; last-layer walls new +0.007 / repeated +0.100): new ≈ +0.04, repeated ≈ 0, $\Delta \approx +0.02$, worse than last-layer walls alone (+0.048). | Above +0.06: the two fixes compound, so they act on different things. **Outcome (12-06): $\Delta = +0.020$ (7/8), $\Delta_{\text{new}} = +0.024$, $\Delta_{\text{rep}} = +0.015$.** The additive total held exactly (parts within 0.02). No compounding: the shared expert costs last-layer walls 0.084 on repeated targets, as it costs flat 0.105. Last-layer walls alone remain the best design. |
| `plan6`: seed 1 of the real-text claims (tiny, Stack Exchange) | Proposition 1 makes (a) a tie at equal storage, and seed noise at tiny size is about 0.01, so the tie should repeat: within ±0.03. (b) and (c) are learning effects of the start point and of subject fine-tuning; they should repeat in sign: +0.01 to +0.05 and +0.10 to +0.17. | (a) subject experts behind MoE 88 by more than 0.03; (b) carved ahead; (c) below +0.08. **Outcome (12-08): (a) +0.001 (5/8), 2-seed mean −0.005; (b) +0.027 (8/8), mean +0.027; (c) +0.141 (8/8), mean +0.139.** All three held; (b) repeated to 0.001. |
| `plan7`: MoE-88 subject experts (7,500 own-subject steps each from the 30k MoE 88) vs the MoE 88 generalist (+60k mixed); seeds 0 and 1 | Proposition 3: equal arithmetic per token; resident memory equal. The subject gain is a learning effect that shrinks as the base grows (dense +0.208, MoE 8 +0.136); the same sub-additivity of experts and subject (0.141 / 0.213) gives about +0.09. Band +0.03 to +0.12 (bet +0.07), at least 6 of 8 subjects on each seed. | 2-seed mean below +0.02: the subject step does not stack on a large per-token MoE. **Outcome (12-08): +0.085 (8/8) and +0.096 (8/8), mean +0.090; new targets +0.113 / +0.116, repeated +0.031 / +0.059.** Held, at the gain law's +0.087. The subject gain shrinks with the base (dense +0.208, MoE 8 +0.139, MoE 88 +0.090) but stays three times the bar. |
| `plan8`: one part trained per subject (2,500 own-subject steps, rest frozen and shared) from the 90k generalists vs the generalist +20k mixed; MoE 8 and MoE 88, seed 0 (`plan.md` stage 1) | Phase 19's concavity (gain ∝ subject-specific weights^0.4, measured on active weights, which are the same in MoE 8 and MoE 88) without its frozen-base handicap. MoE 8: full +0.08 to +0.14, trunk +0.05 to +0.10, word table +0.04 to +0.09, experts +0.02 to +0.06, attention 0 to +0.03. MoE 88: trunk +0.02 to +0.06, word table +0.02 to +0.05, attention under +0.02. | MoE 8 trunk below +0.03: the gain needs private experts; the equal-disk claim is dropped. **MoE 88 outcome (12-08): trunk +0.024 (8/8), inside its band at the low end; word table +0.011 (7/8), below its band.** The stage 2 gate (+0.03 on 7 of 8) failed; claim B is dropped and plan 9 runs Wikipedia. **MoE 8 outcome (12-09): full +0.102, trunk +0.065, word table +0.048, experts +0.059 (each 8/8), attention −0.008 (0/8); MoE 88 attention −0.023.** Four of five MoE 8 bands held; attention fell below its band. Not falsified (trunk above +0.03). The 0.4-power law gives the trunk's share of the full copy exactly (63%) but overstates the experts' (86% predicted, 58% measured): per private weight the word table is worth twice the experts. |
| `plan9`, gate passed (claim B): the plan-8 part on MoE 88 vs per-token MoEs with the same stored weights (grown from MoE 88, both seeds; from scratch, seed 0) | Proposition 1 allows the per-token MoE everything the part does, so a win must be a learning effect; Phase 13 (512 experts no better than 64) says extra per-token experts are nearly worthless here. Each rival gains under 0.015 over the generalist given the same steps. | Grown rival within 0.015 of the part on either seed  **Not run: the gate failed (12-08).** |
| `plan9`, gate failed: MoE-8 language experts vs MoE 8 generalist, Wikipedia, seed 0 | Languages share less than subjects (routing NMI 0.21–0.27 vs 0.01–0.06), so splitting costs less: +0.10 to +0.30 (bet +0.20). | Below +0.08. **Outcome (12-09): +0.282 ± 0.008 (8/8; new targets +0.357, repeated +0.128). Held, near the top of the band; twice the Stack Exchange gain on the same base (+0.139).** |
| Label-free chooser (`lf_an.py`), seeds 0 and 1 | Experts differ by 0.5–1.6 nats on wrong subjects (Phase 23), so a few tokens identify a useful expert; the threshold keeps the generalist when unsure. Keeps ≥ 50% of the told gain with < 3% wrong picks. | Below 50%, or wrong picks ≥ 3% at the picked setting. **Seed 0 (12-07): keeps 27%, wrong picks 9.8% (n 32, δ 0): falsified.** Like for like (nobody told) it still leads the MoE 8 generalist by +0.078 (8/8); behind MoE 88 with a guessed label by 0.059. The premise was wrong in its sign of consequence: because experts differ so much, a wrong pick costs 0.5–1.6, and 10% wrong picks eat most of the gain. **Seed 1 (12-09): keeps 27.3%, wrong picks 8.4% (n 32, δ 0.05): falsified again.** Like for like it leads the MoE 8 generalist by +0.082 (8/8); 2-seed mean +0.080. |
| Soft label-free choice (`softlf_an.py`), seeds 0 and 1; registered 12-09 15:50 before running | The team's history (12-07): a router reading recent text kept 75% of its oracle gain; off-subject specialists helped when blended; a generic fallback helped. Weighting the 8 copies and the generalist by how well each predicted the window so far (Bayesian averaging; prior and temperature tuned on even windows) avoids paying 0.5–1.6 for a hard wrong pick. Same cost as the chooser (blend for the first n tokens, then commit to the most likely model): keeps 30–45% of the told gain on both seeds. Blending to the end (9× compute, an upper bound): 60–90%. | Same-cost blend below 30% on either seed. **Outcome (12-09): above the band on both seeds; not falsified.** At the chooser's n (32): 74% and 65% (chooser 27%, 27%). At the picked n (64): 97% and 97%, wrong picks 5.5% and 4.9%. Full blend 112% and 109%. Like for like at n 64: +0.175 and +0.187 over the MoE 8 generalist, +0.038 and +0.050 over MoE 88 (7/8 each), at 80% more compute per document. The band ignored Phase 22, where the same Bayes average kept 95–98% of the oracle shelf's gain. |
| Full-width blend (`softlf_p10_an.py`), plan 10 copies, seed 0; registered 12-09 16:25 before running | The tiny-model blend kept 97%. At full width the copies differ less: identification is harder, a wrong pick cheaper. The Bayes average handles both. Keeps 75–100% of the told gain at the picked n; beats the guessed-label generalist on ≥ 7 of 8. | Below 60%. **Outcome (12-09): held.** Picked n 128: keeps 97.2% (8/8), wrong picks 2.1%; full blend 105%. At n 64: 70%; at n 32: 40%. Hard chooser at most 11%. Vs the guessed-label generalist +0.110 (n 128), +0.090 (n 64); vs the generalist told the subject +0.071 and +0.051 (8/8 each). Identification takes twice the tokens of the tiny model, as the premise said. |
| `plan10`: full width MoE 8, 45k base; full copies and the plan-8 part vs generalist +16k | Gain law (gain shrinks as the base improves): full copies +0.04 to +0.10; the part keeps the same share of the copies' gain as on the tiny model, ±15 points. | Full copies below +0.03: claim A is a tiny-model result. **Outcome (12-09): full copies +0.069 ± 0.004 (8/8); the trunk +0.035 (8/8), 50% of the full copies' gain against 63% on the tiny model. Both held.** New targets +0.094, repeated +0.038. |
| `plan11`: plan 10 on seed 1, full copies vs the generalist +16k (lr 3e-4); registered 12-09 18:20 before running | Seed spread on the tiny model 0.005–0.011 around the seed-0 gain (+0.069): full copies +0.05 to +0.09, ≥ 7 of 8. | Below +0.03 or fewer than 7 of 8: full width does not clear the bar. **Outcome (12-10): +0.071 ± 0.003 (8/8); held.** Seed 0 +0.069; 2-seed mean +0.070. New targets +0.091, repeated +0.047. |
| Full-width blend, seed 1 (`softlf_p11_an.py`); registered 12-09 18:20 before running | Same as seed 0 (97.2% at n 128). Keeps 75–100% of the told gain at the picked n. | Below 60%. **Outcome (12-10): held.** Picked n 128: keeps 91.4% (8/8), wrong picks 2.5%; full blend 103%. At n 64: 73%. Vs the generalist told the subject +0.068 (n 128, 8/8), +0.054 (n 64, 7/8). |
| Blend once per document (`softdoc_an.py`), whole validation documents, both widths and seeds; registered 12-10 01:25 before running | Only the first n tokens of a document pay for identification, and a document's opening names its subject; a wrong pick costs a whole document. Keeps 80–100% of the told gain at n 64 (tiny) and n 128 (full width). Tiny n 64 vs MoE 88 with a guessed label: +0.02 to +0.05. | Below 60% kept. Vs MoE 88 below +0.03 on either seed: the label-free win over MoE 88 misses the bar. **Outcome (12-10): kept 99.2% / 101.0% (tiny n 64), 99.1% / 94.2% (full n 128): not falsified, tiny seed 1 one point above the band. Vs MoE 88 guessed at n 64: −0.007 / +0.008 (5/8): failed.** The window protocol restarted the guess every window (MoE 88 penalty 0.049 there, 0.017 on documents); that, not the blend, made the window-level win. At n 32 the blend beats the generalist told the subject on 8/8 at both widths and seeds. |
| `plan12`: plan 9 (Wikipedia, 8 languages) on seed 1; registered 12-10 02:15 before running | Seed 0 gave +0.282; seed spread on Stack Exchange 0.005–0.011, wider allowed for the larger gain: +0.25 to +0.31, 8 of 8. | Below +0.10 or fewer than 7 of 8: Wikipedia does not clear the bar. **Outcome (12-10): +0.292 ± 0.007 (8/8); held.** Seed 0 +0.282; 2-seed mean +0.287. Lowest language +0.252 (Spanish). New targets +0.362, repeated +0.158. |
| Wikipedia per document (`softdoc_an.py p9w`, `p12w`), plans 9 and 12; registered 12-10 06:32 before running | Stack Exchange documents kept 87–94% of the window gain; a language shows in its first words. Told: +0.24 to +0.30 on both seeds, 8 of 8. Label-free blend keeps 95–102% at n 32, ≥ 90% at n 16, wrong picks < 1%. | Told below +0.15 or fewer than 7 of 8. Blend below 80% at n 32. **Outcome (12-10): told +0.288 / +0.310 (8/8), seed 1 0.010 above the band; blend at n 32 93% / 94%, below the band, not falsified; wrong picks 0.2%. At n 16 35% / 58%: the ≥ 90% prediction failed.** A wrong language costs 3.4 nats per token, 11–12× the gain, so 2–4% wrong picks undo most of it; in an article's first 8 tokens a wrong language costs 2.7, against 4.4 just after, so openings tell languages apart less. |
| `plan13`: MoE 88 on Wikipedia (30k + 60k, both seeds) vs the plan 9 and 12 language copies, equal disk (18.0M vs 18.3M); registered 12-10 06:52 before running | Languages share less, so splitting costs the copies less; MoE 88 keeps its word table and attention shared, and the word table carries most of a copy's gain. MoE 88 beats the MoE 8 generalist by +0.18 to +0.27; copies beat MoE 88 by +0.02 to +0.10 per seed (bet +0.05). | Below +0.03, or fewer than 7 of 8, on either seed: no equal-disk win on languages either. **Outcome (12-10 22:42): falsified; the tie holds.** Copies vs MoE 88 −0.008 (2 of 8) and +0.019 (7 of 8), mean +0.005; 1 and 3 of 8 languages at +0.03. MoE 88 vs MoE 8 +0.290 and +0.273, above the band. |
| Commit when confident (`softdoc_adapt.py`), tiny Stack Exchange and Wikipedia, both seeds; registered 12-10 07:16 before running | A wrong commit costs 11 to 12 times the gain on Wikipedia, so the commit point should depend on the document: easy ones early, ambiguous ones late. At the fixed blend's n 32 compute: ≥ 97% kept in all four cases. At its n 16 compute: ≥ 85% on Wikipedia (fixed: 35%, 58%). | Under 2 points better than the fixed blend at equal compute in every case. **Outcome (12-10): both thresholds failed, not falsified.** n 32 budget: 94.4 / 101.5% (Stack Exchange), 94.6 / 94.9% (Wikipedia), −2.2 to +8.3 points on the fixed blend. n 16 budget: +7 to +46 points in all four cases; Wikipedia 81.0 / 70.4%. A model holding 99.9% of the weight is still wrong on 1–3% of articles: the posterior is overconfident, likely because losses on nearby tokens are correlated. |
| `plan14`: walls + shared expert vs a top-2 per-token MoE, 33 experts, equal weights and expert passes, CONFLICT=3796, seeds 0–2; registered 12-10 20:06 before running | The walled model runs two expert passes per token (its own and the shared one) against one for the plain MoE. A top-2 MoE spends the second pass without walls. If walls matter, they beat it on every seed by +0.015 to +0.05; top-2 beats plain by 0 to +0.03. | Any seed below zero, or mean below +0.01: the +0.046 came from the second pass. **Outcome (12-11 14:00, 3 seeds): falsified.** +0.017 (8 of 8), −0.001 (5 of 8), +0.011 (6 of 8); mean +0.009, p = 0.24. Top-2 beats plain by +0.022, +0.041, +0.048 (mean +0.037). The second pass explains four fifths of the win. |
| Distinctiveness and the equal-disk gap (`distinct_an.py`); existing scores, not registered in advance | A copy gives up the other subjects' data and keeps its own. The more a subject's words differ from the pool, the less the other subjects' data was worth to it, so the copy should do better against MoE 88 on distinctive subjects. **Outcome (12-10): r = 0.87 (windows), 0.90 (documents) between a subject's unigram KL from the pool and its gap to MoE 88; per-subject gaps repeat across seeds (r 0.85, 0.99); crossover near KL 0.21–0.24.** The windows line extrapolated to Wikipedia (KL 0.49) gives +0.093, written before plan 13 landed. **Plan 13 (12-10 22:42): +0.005. The line holds within Stack Exchange and does not transfer across corpora.** | — |
| Claim C (Phase 15 data, `claimC.py`): keep the old model and add a copy vs the best single-model update | Not registered in advance (computed from existing runs). **Outcome (12-07): old subjects +0.036 / +0.040, music +0.109 / +0.094 (seeds 0 / 1).** | — |
| `plan5`: MoE 88 (30k) carved to each subject's 8 most-used experts, then retrained 7,500 own-subject steps (equal memory, shape and total steps as the MoE-8 subject experts) | Once carved, it is the same 8-expert model on the same data for the same steps, so only the start differs. Carved experts saw about 1/11 of a MoE-8 expert's tokens and cover part of the subject's traffic, so they start behind and mostly catch up: 3.44 (3.40–3.48), within 0.03 of 3.423. | Carved beats the MoE-8 subject experts by more than 0.03: a retrained cut of the big per-token MoE is the better memory-limited model. **Outcome (12-06): carved + retrained 3.450, behind the MoE-8 subject experts by 0.027 ± 0.003 (0/8); no retraining 6.261.** Held. The memory advantage survives the strongest per-token rival at equal memory, shape and steps. Code-drift check +0.002. |

---

## 10. Limits

- **The learning curve in section 6** is a two-point interpolation in $\log n$. A third point would test it.
- **Section 7** is linear over 6 points with seed noise of about ±0.02. It describes rather than predicts outside 0 ≤ f ≤ 0.62.
- **Section 8's power law** was fitted on two group sizes and predicted the third's copying damage to 0.001. All three are seed 0; the knowledge term moves with the flat rival's seed noise.
- **Section 5** takes the FFN's share of step time from a GPU inference sweep, not from training. CPU training was not measured.
- **Proposition 1 is about the best achievable loss,** not about what training finds. The gap between the two is what the experiments measure.
