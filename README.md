# Negative certificates for bounded-depth repairs

[Evaluation and counterexamples](evals/README.md) · [Research guide](GUIDE.md) · [Exact examples](results/synthetic.csv) · [Model comparison](results/summary.csv) · [Remaining gain](results/residual.csv)

Can we rule out every allowed repair that would reduce expected squared loss by more than 0.03? A **negative certificate** answers yes when a valid upper confidence bound on the best possible improvement is at most 0.03.

**What we found.** In the synthetic parity example, one split raises the maximum gain from zero to 0.16. A separate example shows that a weighted update can improve a forecast even when every full replacement fails. On the two real datasets, all 40 depth-two audits starting from logistic regression were inconclusive at 0.03. The [critical review](evals/REFEREE.md) explains why.

This working project grew out of a joint course report by Khwab Kalra, Lisa Liu and Garvin Huang. The follow-up involved substantial AI assistance. It has not been peer-reviewed, and originality has not been established.

## Reproduce the study

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root. The experiments run offline after installation.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The runner regenerates the input exports, benchmark scores, evaluation tables and plots, then runs all tests. It overwrites generated files in `data/`, `results/` and `evals/results/`. The scripts load the datasets bundled with scikit-learn. Editing the exported CSVs does not change the training data.

For a quick check of the committed outputs, run `python -m unittest discover -v`. For the evaluation alone, see [evaluation instructions](evals/README.md). Tests cover exact optimization, parity, overlapping repairs, input validation, dataset labels, aggregate scores, audit bounds and local links. Numerical results may vary slightly across platforms. The synthetic study fixes post-repair predictions and draws one audit per group and sample size.

## Benchmark design

For each seed from 0 to 19, NumPy’s `default_rng` shuffles the row indices. We fit each base model on the training rows, select a repair on the audit rows and score the selected predictor on the held-out test rows.

| Task | Train | Audit | Test | Positive label |
|---|---:|---:|---:|---|
| Wisconsin Diagnostic Breast Cancer (WDBC) | 284 | 142 | 143 | Benign |
| Digits parity | 898 | 449 | 450 | Odd digit |

The confidence calculations assume independent, identically distributed audit rows conditional on training. Examples from the same writer in Digits may violate independence. These row splits cannot establish performance on unseen writers or suitability for clinical use.

Leaf choices are training prevalence, a depth-one decision tree, standardized logistic regression and 50 stages of gradient boosting with depth-two trees. Split tests ask whether one of the three nonconstant forecasts exceeds 0.5. Repairs have extra selection data compared with fixed baselines. All share identical training rows and test rows. These are comparisons of procedures with unequal selection budgets. No test labels enter fitting or routing.

![Test Brier scores with one split standard deviation](results/comparison.png)

| Method | WDBC Brier | WDBC accuracy | Parity Brier | Parity accuracy |
|---|---:|---:|---:|---:|
| Prevalence | .2380 | 61.43% | .2503 | 49.84% |
| Stump | .0899 | 90.14% | .1651 | 79.16% |
| Logistic | .0243 | 96.96% | .0678 | 90.78% |
| Boosting | .0401 | 94.37% | .0582 | 93.39% |
| Depth 0 | .0243 | 96.96% | .0590 | 93.29% |
| Depth 1 | .0287 | 96.29% | .0601 | 92.87% |
| Depth 2 | .0280 | 96.43% | .0552 | 93.21% |

Lower Brier scores indicate better probability forecasts. We predict the positive class at probabilities of 0.5 or higher. Error bars show one sample standard deviation across overlapping splits. Scores are descriptive. The [per-split scores](results/scores.csv) feed the [summary table](results/summary.csv).

In [the prevalence audit](results/audits.csv), `count` is the number of syntactic trees at the row’s depth. All three intervals use the largest count (8,116) for simultaneous coverage within one split. A tree tuple stores the test index, false child and true child. Leaves 0–3 follow the table’s first four rows. Tests 0–2 follow stump, logistic and boosting.

### A harder question after training

In [the residual audit](residual.py), the baseline changes to logistic regression. Each depth receives one third of the 0.05 error budget. At depth two, mean audit gain is .00228 on WDBC and .01677 on parity. The selected rule's mean test gain is −.00364 and +.01263 respectively. In 14/20 WDBC splits and 1/20 parity splits, the selected rule raises test loss. Tie-breaking can differ with menu order. A fixed trained model can be hard to improve even when a search finds attractive in-sample choices.

All 40 depth-two empirical maxima are at most 0.03. Neither task yields a valid negative decision at .03 under the specified bound. All 40 intervals straddle the threshold. Even the simple standalone upper bound from baseline risk is tighter on average than the finite-tree bound here. This is a substantive limitation of this approach. The depth-two confidence penalty alone exceeds 0.03 at both audit sizes.

### What is already known?

- [Bias Bounties](https://arxiv.org/abs/2201.10408) studies subgroup corrections and safeguards against regression. We ask how large a gain can remain across a specified collection of future repairs.
- [Multicalibration as Boosting for Regression](https://proceedings.mlr.press/v202/globus-harris23a.html) relates regression corrections to calibration and proves convergence under a weak-learning condition. Our finite-menu study makes no such convergence claim.
- [MurTree](https://www.jmlr.org/papers/v23/20-520.html) is prior work on optimal tree search. Our small recursion optimizes paired squared-loss improvements with fixed model leaves. No runtime advantage is claimed.
- [Loss Outcome Indistinguishability](https://arxiv.org/abs/2210.08649) motivates the two-world comparison in the guide.
- [Computerized Diagnosis of Breast Fine-Needle Aspirates](https://www.biz.uiowa.edu/faculty/nstreet/research/bj97.pdf) reports a historical 97.5% projected accuracy from 569 training cases and 97.9% on a separate 192-case series. Our 96.96% logistic accuracy comes from a different random-split protocol. These numbers provide historical context only. Parity changes the target, so ten-class Digits scores cannot be compared. We have no published certificate rate under this exact protocol.

## Data attribution

Both UCI datasets are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). CSVs were exported from scikit-learn with a binary target appended. Exclude both `original` and `binary` columns from features.

- [Wolberg, Mangasarian, Street & Street (1993), Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). 569 rows, 30 features. The [loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) uses 1 for benign.
- [Alpaydin & Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). The [loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) supplies 1,797 examples from the original test portion. We repartition these rows and predict odd versus even from 64 pixel values.
- [Synthetic counts](data/synthetic.csv) are generated locally. Each row records the number of binary trials (`n`) and successes (`hits`). True cell means are used only to generate outcomes and calculate ground truth.
