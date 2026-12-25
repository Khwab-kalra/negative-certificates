# Referee report and falsification protocol

**Internal assessment — major revision.** The project has a sound finite-class question, a useful counterexample and a reproducible implementation. I would reject a claim that it diagnoses the cause of learning failure or provides a practical general stopping rule for boosting. I would encourage a narrower paper about certifying remaining gain under specified update rules. This AI-assisted critique is part of the project. No external referee or researcher endorsed it.

## What would convince a skeptical reader?

State the allowed final predictors F, the comparator f, the population G, the loss and the tolerance before looking at the audit. Define C as the largest population reduction in risk. For a valid upper bound U at a fixed audit size, require P(U<C) ≤ .05. Certify only if U ≤ .03. This implies P(stop and C>.03) ≤ .05. It says nothing about P(C>.03 given stop) across a mixture of problems. The original definition is a target. The evidence is the computation and the statistical argument that upper-bounds it.

| Claim | Attempt to disprove it | Finding |
|---|---|---|
| The optimum is computed correctly | Exhaustive enumeration and parity identities | Supported on the checked finite examples |
| A one-step plateau implies global stagnation | Three independent signs with parity labels | Refuted for a strict greedy split learner. Gains by depth are 0, 0, .16 |
| A ceiling for full replacements bounds mixtures | Allow a fractional step on Boundary | Refuted even with exact probabilities |
| The audit is useful at the sample sizes studied | Compare to a risk-only cap | Unsupported on both real tasks |
| A certificate isolates noise | Compare Coin, Boundary and XOR with the same baseline | Refuted without extra assumptions |
| The method improves on prior theory | Compare to optimal trees, intersection–union tests and convex dual gaps | Priority is unestablished |

The strongest part of the work is the separation between representable outcomes and individual updates. The weakest is the jump from that separation to explaining why a learner stopped. A positive gain for a richer model witnesses missed structure. Failure of the richer search leaves open approximation error, missing information and noise.

## 1. A simpler one-sided argument

For iid audit rows, fix the entire class and baseline using independent training data. Let t* maximize true gain. This tree is unknown but fixed conditional on training. On every audit sample, its measured gain is at most the empirical maximum. If each row's gain has range width at most w, then

$$
P(C>\widehat C+u)\le P(G(t^*)>\widehat G(t^*)+u)\le \exp(-2nu^2/w^2).
$$

Set u = w sqrt(log(1/δ)/(2n)). For bounded Brier losses w=2 always works. The proof also holds for a supremum using fixed near-maximizers and a limit. This is an intersection–union argument: to certify, rule out large gains for every candidate. If a profitable candidate exists, a false stop must have underestimated that particular candidate. The reverse tail for a selected winner does require selection control. One-sided validity is cheaper than the original simultaneous two-sided guarantee. For post-hoc selection across multiple depths, groups or rounds, use simultaneous bounds or fresh audits. Exact maximization or a provable computational upper bound is essential. Replacing the maximum by greedy search destroys this proof.

For equally sized strata, the independent contributions may have different expectations. Apply Hoeffding to their weighted sum. On the four parity cells, f=.5 and allowed values are .1,.5,.9. Flipping Y changes the gain of any fixed tree by at most .8. With n labels per cell use w=.8 and total count 4n. This exploits the experimental design. All methods here are evaluated separately, without selecting the smallest limit after the fact.

## 2. Stress test with known truth

Run python -m evals.evaluate after the original study, or python reproduce.py from scratch. See results/stress.csv. At depth one with true mean .5+a xz and menu amplitude .4, exact gain is max(0,.8a−.16). Nine amplitudes include the tie at a=.2375, and the gains .028 and .032 on either side of the cutoff. Six sizes, 5,000 independent draws per setting and a common audit for each comparison yield 270,000 audits. These are exploratory simulations, not a preregistration. Sampling uncertainty of a reported frequency is at most .71 percentage points in standard error per cell. Zero out of 5,000 has a one-sided 95% binomial upper limit about .06%, per cell.

![Stop rates by sample size](results/stress.png)

| Exact gain | Labels per cell | Point estimate | Cell box | Tree union | Fixed-best bound |
|---|---:|---:|---:|---:|---:|
| 0 | 512 | 100% | 10.88% | 0% | 99.14% |
| .010 | 2,048 | 100% | 1.96% | 81% | 98.60% |
| .032 | 512 | 39.80% | 0% | 0% | 0.04% |

Entries are stop frequencies for a = 0.18, 0.2125 and 0.24, respectively. A stop in the final row is an error. The point estimate is an intentionally unsafe control. The cell box spends .05 over four cells and both tails. The one-sided union control counts 5 + 2×5² = 55 syntactic trees. The fixed-best argument removes that factor. The trivial cap .25 never stops. The largest observed undercoverage rate for the one-sided bound was 0.4% across the grid. This is evidence of conservatism on these distributions. The bound still has class-dependent power through upward selection bias of the empirical maximum.

## 3. The counterexample that changes the paper

Use η=.5+.18xz, f=.5 and t=.5+.4xz. At every input the nearest available leaf value is .5. The replacement ceiling is exactly zero at every depth. For g=(1−α)f+αt,

$$
R(f)-R(g)=.144α-.16α^2.
$$

The full update loses .016. At α=.45 the forecast equals η and gains .0324. The exact same data cross the stopping threshold simply by changing the legal update. In [the mixture simulations](results/mixtures.csv) at 512 labels per cell per split, the replacement-only rule stops 99.08% of the time at a=.18. Those decisions are correct for replacements and wrong for mixtures. At 2,048 labels per cell per half, all 5,000 decisions would be wrong for mixtures. The [line search](results/line_search.csv) shows the population calculation.

### A convex comparator worth testing

Let K be the convex hull of the fixed trees including f. For any pilot g chosen independently of audit labels, set

$$
A_g(t)=R(f)-R(g)+2E[(Y-g)(t-g)].
$$

Expanding squares gives A_g(t)=R(f)−R(t)+E[(t−g)²]. Thus the supremum of A over K upper-bounds the remaining convex gain. A is affine in t, so maximizing over the original trees suffices. Equivalently, feed the recursion the original per-row gain plus (t−g)². At g=f this is the standard Frank–Wolfe gap. At the optimal convex pilot the directional derivatives towards all feasible rules are nonnegative for risk, giving equality. The statistical width in the stratified experiment stays .8 because the added term is label-independent. Condition on the pilot before applying the fixed-best proof.

We use an independent pilot to estimate the parity coefficient by averaging (Y−.5)xz and clipping it to [−.4,.4]. This deliberately exploits the known signal family. The pilot lies in K. The pooled baseline uses both halves to estimate the tangent at f, holding total labels equal. For a=.1 the true convex gain is .01. With 16,384 total labels, the pilot method stops in 70.76% of 5,000 trials and the pooled baseline in 0%. At a=.18 neither tangent method falsely stops at that size. These are synthetic results under a favorable pilot. The comparison needs a generic convex optimizer and independent real-data replication before a practical claim. The convex hull permits mixtures of complete trees. It need not contain arbitrary additive or adaptively refitted ensembles.

## 4. Reality check with the existing benchmarks

The depth-two audit starting from logistic regression uses 142 WDBC and 449 parity audit rows. The stored risk-only Hoeffding cap can be inverted to recover the sample risk. For a bounded baseline loss X with mean m, convexity gives E exp(λX) ≤ 1−m+m exp(λ). Apply Markov to the product for λ<0, minimize over λ and obtain the lower-tail bound exp(−n kl(p,m)) for sample mean at most p<m. Invert n kl(p,u)=log(20) above p for a 95% upper bound. Here kl(p,u)=p log(p/u)+(1−p)log((1−p)/(1−u)). Since future squared risk is nonnegative, this caps every possible gain.

| Mean upper bound over 20 splits | WDBC | Parity |
|---|---:|---:|
| Original joint bound | .4430 | .2646 |
| Fixed depth, one-sided | .2077 | .1323 |
| Baseline loss only, Hoeffding | .1221 | .1278 |
| Baseline loss only, KL | .0618 | .1032 |

None of the four bounds certified a stop at 0.03. The original bound covers three depths jointly. The fixed-depth calculation targets depth two alone. Each risk-only bound is a separate 95% procedure. The original and one-sided range penalties alone exceed .03 at these sizes. This failure was predictable before training. Neither test gain nor a fitted model’s accuracy identifies the population optimum. Repeated splits share rows, so 40 decisions do not represent 40 independent datasets. The [real-data comparison](results/referee_real.csv) reuses the project's saved splits. This is a secondary analysis, not independent external validation.

## 5. Conditions for a stronger submission

1. Freeze the update family. Compare complete replacement, mixtures and strict greedy trajectories. For equal-budget comparisons let every competitor spend the same number of labels, including selection and pilot data.
2. Lock one threshold based on a meaningful loss cost. Also report a sensitivity curve. Pick the new generator and seeds before examining outcomes. Keep confirmatory data separate from the present grid.
3. Include imbalanced and correlated features, rare groups, dropout of useful features, and larger menus with redundant predictors. Test all three failure modes: undercoverage, low correct-stop rate, and excessive cost. A method that never stops cannot win on safety alone.
4. Evaluate a real boosting trajectory. Freeze a checkpoint and dictionary on training data, audit future mixtures and compare with the next fixed number of updates on untouched test data. Use a confidence budget across repeated looks. A verified gain above the ceiling challenges the assumptions. Failing to find one never establishes validity.
5. A possible prospective bar is at least 80% correct stops when gain ≤.01, false-stop probability bounded by .05 for gain >.03, and fewer labels than the strongest applicable simple comparator at matched error. These are proposed engineering criteria. They are not claims about the completed study.

## Literature and scope

Read [Bias Bounties](https://arxiv.org/abs/2201.10408) for local corrections, [Multicalibration as Boosting](https://arxiv.org/abs/2301.13767) for the role of weak learning, [MurTree](https://www.jmlr.org/papers/v23/20-520.html) for optimal tree search and [Jaggi 2013](https://proceedings.mlr.press/v28/jaggi13.html) for convex dual gaps. The available evidence supports a study of how update rules change the object being certified. It does not establish a new general boosting theorem.
