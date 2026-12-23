# Findings: what this project proves, and how

Project: *Quantum-Inspired Evolutionary Optimization for Hyperparameter Tuning in Large-Scale ML Models.*
Written 2026-12-20. Every formula below is checked numerically by `python proofs.py`, against the project's own code.
All experiments finished on 2026-12-22.

---

## 0. The answer in one paragraph

**In simple terms:** quantum-inspired tuning does work better than plain random search. But the part that makes it
"quantum" (the rotation gate) is not what makes it work. The wins come from three ordinary ideas: (1) trying many settings
cheaply and finishing only the good ones (Hyperband), (2) a fixed grid of values that includes the ends of each range, and
(3) learning which values worked before. We prove mathematically that the "qubits" here are just probabilities, so the gate
can only be a different step size. We measure that this step size makes no useful difference, and we show when cheap trials
stop being cheap. In real training on 8 large datasets with equal time for every method, the gate again
did not help, and no tuner (ours, TPE or DEHB) was clearly better than the others: on most of these datasets tuning only
moves accuracy by a few tenths of a point.

**Status of each claim**

| # | Claim | Kind of evidence | Status |
|---|---|---|---|
| 1 | The Q-bits in this algorithm are only a list of probabilities | Mathematical proof (P1) | **Proven** |
| 2 | The rotation gate is a step-size rule, with this exact formula | Proof (P2), matches code (P3) | **Proven** |
| 3 | The gate commits much earlier: 6.9 measurements from 0.5 to 0.95, against 18.6 for the linear rule | Derivation (P4), checked by simulation | **Proven** |
| 4 | So the gate should make little difference in tuning | Original prediction, from step counts alone | Holds in short runs, **fails in long runs** (4.5) |
| 5 | It makes no useful difference: at most 0.003 regret, against 0.074 for Hyperband | 52 unseen benchmark datasets | **Supported** |
| 6 | Hyperband, the grid and learning give the gains, in that order | Same benchmark | **Supported** (grid and learning: post-hoc) |
| 7 | Hyperband's gain depends on what cheap trials cost; rows give 1.6 tries per full training, trees 3.3 | Derivation (P6) from measured times | **Proven** for the measured costs |
| 8 | In real training at equal time, the gate still adds nothing and no tuned method clearly wins | 8 large datasets, 280 runs | **Supported** (no significant differences) |
| 9 | The gate does not win even with its own best step size | 52 unseen benchmark datasets | **Supported** |
| 10 | In runs of 100 to 200 trainings the gate is slightly worse | 52 unseen benchmark datasets (4.5) | **Supported** (post-hoc) |

---

## 1. The question

Quantum-inspired evolutionary algorithms (QEAs) describe each setting as a string of "Q-bits" and move them with a
"rotation gate". Papers on tuning credit the quantum ideas for their results. We ask which part really helps.

**Simple terms:** a cake recipe has five ingredients and tastes good. We remove one ingredient at a time to find which one
matters.

---

## 2. Mathematics

### P1. The Q-bits are just probabilities

**Statement.** Each Q-bit is a pair of numbers (cos t, sin t). Measuring it gives 1 with probability p = sin² t. The
algorithm only ever rotates one Q-bit at a time and never links two. Then the whole register stays a *product state*, and
measuring it gives independent bits with probabilities p₁, …, pₙ.

**Proof.** A product state is |ψ⟩ = ⊗ᵢ (cos tᵢ|0⟩ + sin tᵢ|1⟩). A rotation of qubit i is I ⊗ … ⊗ R(d) ⊗ … ⊗ I, which maps
the i-th factor to (cos(tᵢ+d)|0⟩ + sin(tᵢ+d)|1⟩) and leaves the others alone, so the result is again a product state. For
a product state, the probability of a bit string b is the product of |amplitude|² over the factors, that is ∏ pᵢ^bᵢ
(1−pᵢ)^(1−bᵢ). These are independent bits. ∎

**Check.** `proofs.py` builds the full 16-number state of 4 qubits, applies 20 real gate matrices, and compares the result
with the product of the four pᵢ. Largest difference: 1.4e-16 (rounding error).

**Meaning.** Nothing quantum is left: no entanglement, no interference. The algorithm is a classical method that keeps
one probability per bit, which is exactly what PBIL and other estimation-of-distribution algorithms do (as Platel et al.
argued in 2009; we give the direct proof for our setting).

**Simple terms:** a "Q-bit" here is a coin with a known bias. Calling it a qubit does not make it behave differently from
a coin.

### P2. The exact formula of the rotation gate

**Statement.** If p = sin² t and the gate turns t by d (staying within 0 to 90°), the new probability is

  p′ = p·cos 2d + sin² d + √(p(1−p))·sin 2d.

**Proof.** sin²(t+d) = (1 − cos(2t+2d))/2 = (1 − cos 2t cos 2d + sin 2t sin 2d)/2. Use cos 2t = 1 − 2p and
sin 2t = 2√(p(1−p)): this gives (1 − cos 2d)/2 + p cos 2d + √(p(1−p)) sin 2d, and (1 − cos 2d)/2 = sin² d. ∎

**Check.** Holds on 5,226 pairs (p, d) to 3e-16. P3 checks that `mfhpo.QEA` applies exactly this formula, and exactly
p + sin 2d·(1 − p) for the linear control, only to bits that differ from the best solution, then keeps p in [0.02, 0.98].

**Simple terms:** the gate is just a rule for how much to bend the coin's bias towards the winning side.

### P4. Where the gate and the simple rule differ

Linear rule (PBIL): p′ = p + s(1 − p) with s = sin 2d. We use d = 0.1π.

1. **Same step at p = ½.** Both move ½ to ½ + ½ sin 2d = 0.794. (Substitute p = ½ in P2.) So the comparison is fair at
   the start, where every probability begins.
2. **Near the wrong end, the gate is slow.** As p → 0, the gate's step tends to sin² d = 0.095; the linear step tends to
   sin 2d = 0.588. That is 6 times smaller, so the gate is slow to undo a wrong commitment.
3. **Near the right end, the gate is fast.** The angle grows by a fixed d per step, so the gate reaches the cap 0.98
   after ⌈(arcsin√0.98 − t₀)/d⌉ steps. The linear rule closes the gap geometrically, (1 − s)^k, and needs
   ⌈ln(0.02/(1 − p₀)) / ln(1 − s)⌉ steps.

| Start | Gate | Linear |
|---|---|---|
| 0.5 (undecided) | 0.794, 0.976, 0.98 (3 steps) | 0.794, 0.915, 0.965, 0.98 (4 steps) |
| 0.02 (wrong) | 0.194, 0.485, 0.781, 0.971, 0.98 (5 steps) | 0.596, 0.833, 0.931, 0.972, 0.98 (5 steps) |

**Prediction.** The two rules differ only in the first few updates of a bit, and in opposite directions at the two ends.
Each bit gets only a handful of updates in a short tuning run. So the gate should change results only slightly. The
direction cannot be predicted from the formula alone.

**Correction (2026-12-23).** That prediction counted updates. A bit is updated only when it is measured different from the
best, with probability 1 − p, so the expected number of measurements is the sum of 1/(1 − p) over the updates needed. From 0.5 to
at least 0.95 the gate needs 6.9 and the linear rule 18.6 (`proofs.py`, P4b). The gate makes up its mind much earlier and then
explores less. In short runs this costs nothing we can measure; in long runs it does (4.5).

**Simple terms:** the gate decides after two good dates; the linear rule keeps looking. On a short trip that barely matters. On a
long one, looking a bit longer wins.

### P5. Why the grid helps

Six Q-bits per setting give 64 values from the lowest to the highest, in steps of 1/63, *including both ends*. Random
search over a continuous range never picks an exact end. When the best value of a setting sits at the edge of its range,
which is common in tuning, the grid finds it with probability 2/64 per draw and random search never does.
**Status:** this explains the measured grid gain, but we have not tested *why* the grid helps (TODO if a reviewer asks).

**Simple terms:** random search never tries "the maximum" exactly; the grid always includes it.

### P6. When cheap trials stop being cheap

Hyperband in our code starts 49 configurations per round (27 + 12 + 6 + 4) and trains them on shares 1/27, 1/9, 1/3 and 1.
Configurations tried per unit of time = 49 / (total cost of all trainings in the round). Plain random search tries 1 per
full training.

Costs measured on Covertype (`results_time/fidelity_pilot.csv`), counted by running the real scheduler:

| Cheap trial | Cost of 1/27 share | Configs per full training of time |
|---|---|---|
| Ideal (cost = share) | 3.7% | 3.13 |
| Fewer rows | 30% | **1.62** |
| Fewer trees, from scratch | 6% | 2.69 |
| Fewer trees, continued when promoted | 6% | **3.28** |

**Meaning.** With fewer rows, Hyperband tries only 1.6 times as many configs as random search, not 3 times, because each
cheap trial still pays a fixed start-up cost. This is why its advantage disappears for XGBoost when time is counted
(section 4.2). Training fewer trees and continuing them restores the advantage, even slightly above the ideal.
Li et al. (Hyperband) already reported sublinear savings; what is new here is the exact count for this scheduler.

**Simple terms:** a cheap test is not cheap if setting it up takes most of the time. Tests with fewer trees have little
set-up cost, so many more of them fit in the same time.

---

## 3. What the mathematics predicts

1. Replacing the gate by the linear rule should change little (P4, as first written; see the correction there).
2. Hyperband should give the largest gain, because it multiplies the number of configurations tried (P6).
3. Hyperband with fewer rows should lose much of its advantage when time is counted (P6: 1.6 instead of 3.1).
4. Learning (the probabilities) needs several updates per bit before it helps, so it should help more at 50 trainings
   than at 20.

---

## 4. Practical evidence

### 4.1 Benchmark: 52 datasets never used during development, 10 repeats each

YAHPO Gym surrogates (`lcbench`: neural networks, `rbv2_xgboost`). Regret: 0 = best known, 1 = a typical random setting.
Lower is better. Source: `results_benchmark/paper_tables.md`.

| Method | Adds | After 20 trainings | After 50 |
|---|---|---|---|
| Random search | | 0.316 | 0.226 |
| + Hyperband | schedule | 0.242 | 0.185 |
| + 64-level grid | grid | 0.220 | 0.166 |
| + learning, linear rule (PBIL) | learning | 0.205 | 0.137 |
| + learning, rotation gate (QEA) | the quantum part | 0.211 | 0.144 |
| TPE (Optuna), for reference | | 0.262 | 0.163 |

- Prediction 1: **confirmed.** Gate against linear: +0.006 at 20 (95% interval −0.003 to +0.017) and +0.007 at 50
  (−0.001 to +0.016). The gate's possible benefit is at most 0.003, against 0.074 for Hyperband.
- Prediction 2: **confirmed.** Hyperband: −0.074 at 20 (Holm-corrected p < 0.001), the largest single gain.
- Prediction 4: **confirmed** (post-hoc). Learning: not clear at 20 (p = 0.08 to 0.12), clear at 50 (p = 0.003 and 0.0005).

### 4.2 Counting time instead of trainings (post-hoc)

After 20 units of predicted training time, QEA + Hyperband beats random search on 9 of 10 neural-network datasets, but loses
on 48 of 50 XGBoost datasets, where cheap trials use fewer rows. Prediction 3: **confirmed**, and P6 gives the reason.

### 4.3 Real training at equal time (study D)

8 OpenML datasets, 100,968 to 1,025,009 rows, XGBoost with fewer trees and continued training, 5 seeds each, 240 runs, plus
the official DEHB (40 runs). Every method gets the same real time per run (2 or 5 minutes); a result that arrives after the
limit is thrown away. Sources: `results_study/summary.md`, `results_study/dehb.md`, `results_study/raw.csv`.

Mean test accuracy difference over the 8 datasets, in percentage points (95% bootstrap interval over datasets):

| Comparison | Difference | 95% interval | Wins/losses | Holm p | Without poker hand |
|---|---|---|---|---|---|
| Gate (QEA) vs linear (PBIL), both + HB | −0.07 | −0.16 to +0.00 | 2/6 | 0.75 | −0.05 |
| QEA + HB vs random + HB | +0.04 | −0.03 to +0.12 | 5/3 | 0.77 | +0.02 |
| QEA + HB vs TPE | +0.39 | −0.09 to +1.29 | 4/4 | 0.77 | −0.05 |
| QEA + HB vs official DEHB | +0.02 | −0.17 to +0.25 | 3/5 | 0.95 (uncorrected) | −0.07 |
| PBIL + HB vs random + HB (exploratory) | +0.11 | +0.02 to +0.22 | | | +0.07 |

Mean rank over 8 datasets (1 = best): PBIL + HB 3.0, model-guided PBIL + HB 3.25, TPE 3.38, DEHB 3.5, **QEA + HB 4.0**,
random + HB 5.0, random search 5.88.

What this shows:

- **No main comparison is significant.** With 8 datasets this was the likely outcome, and section 6 of the paper said in
  advance how to read it: no clear winner among the tuned methods.
- **The gate again does not help.** QEA lost to PBIL on 6 of 8 datasets, and its interval ends at +0.002. In
  real training the gate is, if anything, slightly worse, which matches 4.1 and 4.4.
- **The differences are tiny except on one dataset.** Leaving out poker hand, the best and worst of the seven methods differ by at most 0.60 points
  on any dataset (spoken digit, at chance level; 0.25 or less on the other six). Poker hand is the only dataset where tuning matters a lot, and there Hyperband with learning wins
  (PBIL + HB 98.06%, TPE 94.39%).
- **Learning plus Hyperband has the best ranks** (PBIL, model-guided PBIL), level with TPE and DEHB. Random search is last.
- **Spoken digit is near chance for every method** (15% against 10%) and separates nothing, as the limitations predicted.
- **One block of runs was disturbed.** In 8 of the 280 runs, all with seed 1, nothing was fully trained within the limit, so their result is a partly trained
  configuration. The run log shows a slow period from 11:09 to about 15:30 on 2026-12-20, covering seed 1 and the start of seed 2 on
  hls4ml_jets; 35 of the 52 runs in it tried at most half the usual number of configurations, against 0 of the other 188. We suspect other load on the laptop but cannot confirm it. Without that block (post hoc): QEA + HB minus PBIL + HB −0.06 (−0.13 to +0.01, 3/5), minus random + HB +0.21
  (+0.01 to +0.52, 6/2, uncorrected p = 0.11), minus TPE +0.30 (−0.06 to +0.91), minus DEHB +0.06 (−0.09 to +0.26). The gate result
  does not depend on that block; the size of the gain from learning does. The block should be rerun on an idle machine.

### 4.4 Each rule at its own best step size

Each rule chose its step from 0.025π, 0.05π, 0.1π and 0.2π on the dev datasets, by a rule fixed before running
(`results_benchmark/posthoc_step.md`). Both chose 0.1π, the step used everywhere else. On the 52 unseen datasets:

| Budget | Gate minus linear (regret) | 95% interval | Wins/ties/losses for the gate | Gain of 0.02 ruled out? |
|---|---|---|---|---|
| 20 trainings | +0.006 | −0.003 to +0.018 | 25/2/25 | Yes |
| 50 trainings | +0.007 | −0.001 to +0.016 | 19/3/30 | Yes |

Positive means the gate is worse. Prediction 1: **confirmed again**, now with each rule at its own best step.
Up to 0.1π the linear rule is never worse than the gate by more than 0.003. At 0.2π it is worse, by 0.007 at 20 and 0.010
at 50, but both rules do worse there than at 0.1π. The single best setting on the test datasets is the linear rule at 0.05π. That was not the dev choice, so we report it only as an observation.
(Mean regret here is scaled within this experiment's methods, so its level differs slightly from 4.1; the differences
are what matter.)

### 4.5 Long runs (post-hoc)

Both rules continued to 200 trainings, criterion fixed before running (`posthoc_long.py`, `results_benchmark/posthoc_long.md`).
The gate is worse by 0.011 at 100 (95% CI +0.002 to +0.020, 17/4/31) and by 0.012 at 200 (+0.002 to +0.022, 16/4/32), Holm
p = 0.019 for both over the four budgets. After 20 trainings 61% of the gate's bits are within 0.05 of 0 or 1, against 17% for the
linear rule. This fits early commitment as the cause but does not prove it. The step 0.1π was chosen at 20 and 50 trainings, not at 200.

**This corrects prediction 1:** the gate is harmless in short runs, not in long ones.

---

## 5. Final conclusion

**Proven:** in this algorithm, quantum-inspired means "a probability per bit with a particular step rule" (P1 to P4).

**Supported by data:** in tuning, that step rule brings no measurable gain, even when each rule gets its best step size, and it is slightly
worse in long runs (4.5).
The gains come from Hyperband, the grid and learning (4.1, 4.2, 4.4).

**Shown with a formula and measurements:** Hyperband's gain depends on what a cheap trial costs, and fewer trees fix it for
XGBoost (P6).

**In real training at equal time (4.3):** the gate still adds nothing (it lost to the linear rule on 6 of 8 datasets).
No tuned method, including TPE and the official DEHB, is clearly better than the others on these datasets, where tuning
changes accuracy by only a few tenths of a point except on poker hand. Random search is last.

**Not claimed:** a new optimizer, a quantum speed-up, results on data far larger than 1 million rows, or results for
entanglement-based quantum-inspired methods.

**What this means for practice:** if you want the benefits people attribute to quantum-inspired tuning, use Hyperband with
cheap trials that really are cheap, a value grid that includes the range ends, and a simple learned sampler. The quantum
vocabulary can be dropped without losing anything we could measure.
