# How much can another repair learn?

A guided research project in learning theory | Working notes, December 2026

Start with a question from the final-semester report - *Boosting: New age methodologies* by Khwab Kalra, Lisa Liu and Garvin Huang. When learning stalls on one part of a population, how much of the remaining error can we still remove? The original question motivates this independent, AI-assisted exploration. The constructions here combine existing ideas.

## 1. Do the smallest experiment by hand

Take 20 equally likely student records. Of ten students who studied less, one passed. Of ten who studied more, nine passed. Imagine sampling a record uniformly, with replacement. Let X tell us only which group the record belongs to. Let Y be 1 for pass and 0 for fail. We know the entire distribution in this thought experiment.

A forecast of 0.5 gives squared loss 0.25 whether the outcome is 0 or 1. What happens if we forecast 0.1 in the first group? Nine failures each cost 0.01 and one pass costs 0.81. The average is (9 × 0.01 + 0.81)/10 = 0.09. The second group gives the same loss at 0.9. The improvement is 0.16. Accuracy alone would treat 0.51 and 0.99 as the same positive prediction. Squared loss distinguishes their confidence. For a single binary probability it is also called the Brier score.

**Pause.** Replace the data by five passes in each group. Can knowing the group help? Write down the two new subgroup averages before reading on.

Both are 0.5. In either population a model forced to give one forecast sees half passes. Even infinitely many samples of Y alone cannot distinguish the populations. Their joint distributions of X and Y differ. This is why we must specify available information before describing an error as unavoidable.

## 2. Derive the best possible prediction

A random variable is a number determined by a random draw. Its expectation is a probability-weighted average. Conditional expectation repeats this averaging within a specified group. Write η(x) = P(Y=1 given X=x). For one fixed x and forecast a, multiply each possible loss by its probability.

$$
R_x(a)=η(1-a)^2+(1-η)a^2
=η-2ηa+a^2=η(1-η)+(a-η)^2.
$$

The last equality adds and subtracts η². The first term is independent of a. The square is at least zero and vanishes exactly at a=η. Averaging over inputs gives

$$
R(f)=E[(Y-f(X))^2]=R^*+E[(f(X)-η(X))^2],\quad R^*=E[η(X)(1-η(X))].
$$

The first term is the Bayes risk with the specified features. A previously hidden feature can reduce it. For example, if Y equals a hidden fair bit, the best risk without the bit is 0.25 and with it is zero. In the student example R* is 0.09 because group is the only feature. Claiming that the same risk applies to a model with attendance records would exceed the evidence.

**Exercise.** For η=0.8, compare forecasts 0.5 and 0.7. Answer: the irreducible term is 0.16. The losses are 0.25 and 0.17. The second forecast recovers 0.08 and leaves 0.01 of excess loss.

## 3. Turn a failed search into a precise question

Let G be a population subset of probability at least μ>0. Condition all risks on membership in G. A hypothesis is a prediction rule. A hypothesis class is a menu of rules. Let F be the allowed final predictors, including the current f. Define

$$
C(F,f;G)=R_G(f)-\inf_{t\in F}R_G(t)
=\sup_{t\in F}[R_G(f)-R_G(t)].
$$

A supremum is the smallest upper bound. In a finite menu it is the maximum. The option to keep f gives zero gain, so C cannot be negative. A positive witness is one t that gains at least Δ. A negative certificate gives checkable evidence that every t gains at most τ. A failed optimizer alone gives neither guarantee. For a statistical certificate record the fixed menu, baseline, sampling design, group, confidence level and sufficient data to reproduce an upper bound U. Declare a negative certificate only when U ≤ τ.

Example: three possible losses are 0.22, 0.20 and 0.18 with baseline 0.22. The second candidate witnesses gain 0.02. Exhaustion gives the exact ceiling 0.04. At τ=0.03 a negative claim fails. At τ=0.05 it holds. A larger menu can invalidate it.

For a fixed partition with masses mᵢ, any feasible final rule obeys

$$
R(f)-R(t)=\sum_i m_i [R_i(f)-R_i(t)]\leq\sum_i m_i U_i.
$$

This follows by averaging conditional losses over disjoint groups. Equality of the best global gain with the sum of local optima needs independently selectable local rules. For a certified subset of cells use Uᵢ there and the trivial bound Rᵢ(f) elsewhere. Joint confidence is required. If masses are unknown, replacing them by sample fractions requires a separate error analysis.

**Overlap check.** Three equal atoms have labels 0,1,1. Initially predict zero everywhere. The first atom cannot improve. Overwrite all with one. Overall loss drops from 2/3 to 1/3, yet the first atom now gains one by reverting. This explains why a group guarantee attached to the old forecast may expire after a repair.

## 4. Separate three sources of excess loss

Suppose F is contained in a richer class A, both contain f, and B and D are their respective best risks. Add and subtract B and D.

$$
R(f)=R^*+(D-R^*)+(B-D)+(R(f)-B).
$$

Every term is nonnegative. The second is the approximation cost even for A. The third is the cost of restricting A to F. The fourth is the improvement left within F. It may include sampling and search error. To isolate optimization error one must specify an objective and compare the algorithm to the optimum of that same objective. A population optimum and a training objective are different quantities.

If confidence intervals for the gains of F and A are [L_F,U_F] and [L_A,U_A] on one event, then the benefit B−D of enlarging the menu is between max(0,L_A−U_F) and U_A−L_F. Derive this by subtracting the gains. Even a tight interval says nothing about D−R* without additional assumptions.

## 5. Why one more split matters

Use independent uniform signs x,z. Set η=0.5+0.4xz. The four means in order (--,-+,+-,++) are 0.9,0.1,0.1,0.9. This is a noisy parity pattern, called XOR here up to swapping labels. Averaging either row or column gives 0.5. Hence the optimal single-sign forecast is 0.5, by Section 2. A rule 0.5+0.4x actually pays 0.16 extra relative to that constant. With the menu 0.5 and 0.5 ± 0.4 times either sign, no single rule improves.

Ask whether x is positive. On yes use 0.5+0.4z, on no use 0.5−0.4z. These two formulas implement the conditional mean. Risk falls from 0.25 to 0.09. One split can therefore unlock 0.16 with the same leaf menu. For the weaker signal 0.18xz, the true means are 0.32 and 0.68. Each lies closer to 0.5 than either 0.1 or 0.9. Routing alone can never improve. Adding the correct interaction recovers 0.0324.

### A general result you can defend at a whiteboard

Take d≥2 mutually independent, uniformly distributed signs, η=1/2 + a times their product, 0<a≤1/2. Allow single-coordinate tests, leaves predicting 1/2 or 1/2 ± b times one coordinate, with 0<b≤1/2. Start at 1/2. Then

$$
C_k=\begin{cases}0 & k<d-1,\\ \max(0,2ab-b^2)& k\ge d-1.\end{cases}
$$

**Proof.** A path of length less than d−1 fixes at most d−2 coordinates. Conditional on reaching that leaf, the unqueried signs remain independent and fair because each test reads a single coordinate. Even after observing the one coordinate a leaf predictor may use, at least one independent fair sign remains. The conditional expectation of the product is therefore zero, so the conditional mean of Y is 1/2. No leaf improves on the baseline. Correlated features need not have this property. At depth d−1 query the first d−1 signs. Use their product to choose the sign of the last coefficient. The squared deviation from η drops from a² to (a−b)². Keeping the baseline gives zero if this difference is negative. No deeper tree beats the closest available value at any input. This proves both directions. The code tests the matched case through d=5. Try b=0.4, a=0.2 to see the tie.

## 6. Compute the optimum without listing every tree

A repair tree asks a binary question at each internal node. Each leaf selects an existing rule or keeps f. Depth counts questions on the longest path. Reading k successive fixed subgroup overwrites backwards represents them by a decision list of depth at most k, provided their tests and replacements are in the menus. Full trees can represent more. Arbitrary additive boosting and newly trained predictors may fall outside the guarantee.

For each input i and rule h store its weighted gain sᵢ(h). For subset A let B(A) be the largest column sum over rows in A. Set V₀(A)=B(A). To allow another question compute

$$
V_k(A)=\max\{B(A),\max_s[V_{k-1}(A_{s=0})+V_{k-1}(A_{s=1})]\}.
$$

**Proof by induction.** Depth zero is one choice. Every deeper tree either stops or has a first test. Once that test is fixed, its children cover disjoint rows and their leaf choices are independent. By induction each child’s best value is known. Adding them and maximizing over first tests exhausts all possibilities. Keeping original row weights matters. Averaging each child separately and summing gives a tiny branch too much influence.

Read study.py in this order: gain, best, predict, synthetic, run. Inside best, ids stores the current rows. winner starts as a leaf. A tuple stores the winning test and its two subtrees. Empty audit branches can be skipped when maximizing empirical gain since the nonempty branch alone achieves the same score. The code does not prune according to test performance. Worst-case enumeration of split paths grows rapidly with depth. Caching identical subsets can help.

## 7. How to certify an unknown population quantity

Subtract two squared losses on the same outcome. The outcome square cancels.

$$
(f-y)^2-(h-y)^2=(h-f)(2y-h-f).
$$

### Design A. Repeated labels at known atoms

Let qᵢ be known probabilities summing to one inside the group. At each of M cells collect n independent Bernoulli labels with mean ηᵢ. Write pᵢ for their observed average. Hoeffding’s inequality bounds the probability of an error larger than r by twice exp(−2nr²). A union bound says the probability of any miss is no larger than the sum of those M bounds. Set that sum to δ and solve for r.

$$
r=\sqrt{\log(2M/δ)/(2n)}.
$$

On this event each empirical gain differs from truth by at most 2r times the absolute prediction difference. Feed the recursion the following two score matrices, once with each sign.

$$
s_i^{\pm}(h)=q_i[(h_i-f_i)(2p_i-h_i-f_i)\pm2r|h_i-f_i|].
$$

For each tree add over all its leaves. The true gain is sandwiched for every tree on the same event. Taking maxima preserves the inequalities, so L≤C≤U for all depths. If the entire uncertainty box lies in [0,1], the upper bound is exact for that box. Pick an upper-maximizing tree and choose each mean at the endpoint favored by its selected coefficient. If an endpoint is infeasible the formula can overestimate. The lower bound need not be tight because a single adverse mean vector may not minimize every tree at once.

At n=512, M=16 and δ=0.05, r is about 0.0794. A rule changing a forecast by 0.4 pays a margin about 0.0635. For the saved XOR sample at depth one the interval is [0.0882,0.2153]. At depth zero it is [0,0]. Boundary at depth one gives [0,0.0582]. At tolerance 0.03 those mean positive, certified and unresolved respectively. The sample here uses a new draw sequence and fixed post-repair baselines, separate from the initial draft’s Monte Carlo experiment.

### Design B. Independent rows with unknown masses

Exact repeat labels are rare in tabular data. Freeze the fitted predictors and split tests using training data. Assume the audit rows are independent draws from one target distribution. For any fixed tree its per-row gain lies between −1 and 1. Hoeffding for range length two gives tail probability at most 2 exp(−nε²/2). Count possible trees by N₀=H and Nₖ=H+S Nₖ₋₁², with H leaf choices and S tests. Each internal node chooses one test and an ordered pair of subtrees. Duplicates are harmless for this upper count.

$$
ε=\sqrt{2\log(2N_k/δ)/n},\quad
L=\max(0,\widehat C_k-ε),\quad U=\min(1,\widehat C_k+ε).
$$

Apply the union bound to every fixed tree, then take maxima as before. The audit-selected tree is included. A separate test set evaluates its realized performance. study.py uses the maximum count for all depths. residual.py allocates δ/3 to each depth to obtain tighter shallow bounds. With H=4 and S=3 the counts are 4, 52, 8116. The guarantees are per task and split. Reusing observations across random splits creates dependent summaries. They do not support 20 independent replications of a population claim.

**What the sample size guarantees.** At depth two, `residual.py` allocates 0.05/3 to this depth. Because keeping the baseline is allowed, the empirical maximum is nonnegative. Even at zero empirical gain, the upper bound can reach 0.03 or less only if

$$
n \ge \left\lceil 2\log(6\cdot 8116/0.05)/0.03^2 \right\rceil = 30{,}643.
$$

This is a necessary sample size for this rule, not a promise of certification. With 142 audit rows on WDBC and 449 on Parity, the penalties are approximately 0.4407 and 0.2478. Neither permits a negative certificate at 0.03. A positive decision remains possible if the lower bound exceeds 0.03.

**What happened in the experiment.** In [the residual audits](results/residual.csv), all 40 depth-two intervals (20 splits per task) had lower bound zero and upper bound above 0.03. All were inconclusive. The sample-size calculation alone rules out only the negative decision. Enlarging the candidate menu can further increase the penalty.

An alternative upper bound follows from C≤R(f). The baseline loss lies in [0,1], so its audit mean plus sqrt(log(1/δ)/(2n)) gives a one-sided upper bound. The separate_risk_cap column reports this standalone comparison. To take the minimum of two bounds at 95% confidence, allocate error across both before calculating them. Do not take the minimum of two nominal 95% limits and assume 95% joint coverage.

## 8. Connect back to the seminar

A positive bias bounty exhibits one improving replacement on a group. A depth-zero negative audit controls every replacement in a frozen menu. Multicalibration motivates checking groups defined by prediction values. Our real-data tests threshold fitted probabilities at 0.5. These experiments do not implement the full multicalibration algorithm.

**One-sided improvement and loss indistinguishability.** Keep the input distribution fixed and compare real labels with simulated labels drawn from Bernoulli(f(X)). For the test that subtracts the squared loss of h from that of f, the simulated expected gain is $-E[(h-f)^2]$. A positive real gain therefore separates the two expectations. A negative certificate bounds the real gain from above. Indistinguishability for this test requires the absolute difference between the two expectations to be small.

For example, take f=0.5, h=1 and η=0.4. The real gain is −0.35 and the simulated gain is −0.25. Neither favors switching to h, yet the expectations differ by 0.10. Even an exact zero ceiling for the menu containing f and h does not imply indistinguishability for this test at a tolerance below 0.10.

Online forecasting raises a separate question. A small best weighted correlation on an observed sequence is a statement about a transcript. A population upper bound here assumes a sampling model. Transferring the proof to adaptive outcomes would require new assumptions or a different concentration argument.

## 9. Your independent research assignment

1. Recreate the student example in a blank notebook. Change group sizes and check the weighted decomposition. Explain aloud what observation could refute a claim of irreducible noise.
2. Hand-enumerate the parity problem at d=2. Reimplement best before viewing the provided function. Run the exhaustive tests and explain every mismatch.
3. Read results/residual.csv. Compare an observed best gain to the held-out gain of the selected tree. Explain why a negative test gain does not refute a nonnegative optimum.
4. Design a new simulation with d=3, b=0.4, a in {0.1,0.2,0.3,0.4}. Predict the exact ceilings before running it. Repeat with correlated signs and identify which proof step fails.
5. A promising next experiment would compare variance-sensitive bounds with the range bound at fixed coverage. Precommit to τ, depth, menus and seeds. Report false certification, abstention, average interval width and runtime. On real data avoid labeling a certificate false using a noisy test estimate alone.

A defensible answer to the original question is conditional. We can bound future gain for a defined class. A class expansion that succeeds exposes a limitation of the smaller class. A class expansion that fails leaves the source of error unresolved.

See README.md for the observed benchmarks and sources.
