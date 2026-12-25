# Negative certificates for bounded-depth repairs

[Start with the research guide](GUIDE.md) · [Exact examples](results/synthetic.csv) · [Model comparison](results/summary.csv) · [Remaining gain](results/residual.csv)

Can we certify that no allowed repair improves a probability forecast by more than 0.03 in squared loss? This educational study develops a proof for known finite distributions and tests a conservative alternative for ordinary tabular observations. It builds on a question in a joint class report by Khwab Kalra, Lisa Liu and Garvin Huang. This follow-up was prepared with substantial AI assistance. It is a working research project, with no claim of priority or peer review.

## Run locally

Use Python 3.12 in a fresh environment. After installing dependencies the experiment takes no network access. Run from the repository root.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py
~~~

The command runs unit tests, exports bundled scikit-learn data to CSV and regenerates all results. The CSVs document the inputs. Modifying them does not change the loaders. Tests compare the dynamic program with direct enumeration, verify the parity threshold and check overlapping repairs. The synthetic experiment uses known post-training predictions and one audit per sample size. See the guide for calculations.

## Benchmark design

For each task and seed 0–19, shuffle rows uniformly using NumPy default_rng. Cut at floor(n/2) and floor(3n/4). Fit all base models on the first half. Select the repair on the next quarter. Evaluate once on the final quarter. The benchmark assumes exchangeable independent rows. Writer identity in Digits can violate independence. This is a row-split demonstration, without claims about unseen writers or clinical use.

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

Lower Brier is better. Accuracy thresholds probabilities at 0.5. Error bars show one sample standard deviation across overlapping splits. Scores are descriptive. Paired raw scores and split standard deviations are in results/scores.csv and results/summary.csv. results/audits.csv describes gains relative to prevalence. A tree tuple stores test index, false child and true child. Leaves 0–3 follow the table’s first four rows. Tests 0–2 follow stump, logistic and boosting.

### A harder question after training

In residual.py the baseline changes to logistic regression. At depth two, mean audit gain is .00228 on WDBC and .01677 on parity. The selected rule's mean test gain is −.00364 and +.01263 respectively. In 14/20 WDBC splits and 1/20 parity splits, the selected rule raises test loss. Tie-breaking can differ with menu order. A fixed trained model can be hard to improve even when a search finds attractive in-sample choices.

All 40 depth-two point estimates fall below .03. Neither task yields a valid negative decision at .03 under the specified bound. All 40 intervals straddle the threshold. Even the simple standalone upper bound from baseline risk is tighter on average than the finite-tree bound here. This is a substantive limitation of this approach. The guide derives why sample size made the result predictable.

### What is already known?

- [Bias Bounties](https://arxiv.org/abs/2201.10408) studies subgroup corrections and safeguards against regression. We ask how large a gain can remain across a specified collection of future repairs.
- [Multicalibration as Boosting for Regression](https://proceedings.mlr.press/v202/globus-harris23a.html) relates regression corrections to calibration and proves convergence under a weak-learning condition. Our finite-menu study makes no such convergence claim.
- [MurTree](https://www.jmlr.org/papers/v23/20-520.html) is prior work on optimal tree search. Our small recursion optimizes paired squared-loss improvements with fixed model leaves. No runtime advantage is claimed.
- [Loss Outcome Indistinguishability](https://arxiv.org/abs/2210.08649) motivates the two-world comparison in the guide.
- [Computerized Diagnosis of Breast Fine-Needle Aspirates](https://www.biz.uiowa.edu/faculty/nstreet/research/bj97.pdf) reports a historical 97.5% projected accuracy from 569 training cases and 97.9% on a separate 192-case series. Our 96.96% logistic result is a different random-split protocol. These numbers provide historical context only. Parity changes the target, so ten-class Digits scores cannot be compared. There is no matched published certificate rate established here.

## Data attribution

Both UCI datasets are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). CSVs were exported from scikit-learn with a binary target appended. Exclude both original and binary columns from features.

- [Wolberg, Mangasarian, Street & Street (1993), Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). 569 rows, 30 features. The [loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) uses 1 for benign.
- [Alpaydin & Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). The [loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) supplies 1,797 examples from the original test portion. We repartition these rows and predict odd versus even from 64 pixel values.
- data/synthetic.csv is generated here. Each row records n trials and hits successes. True cell means are used only to generate outcomes and calculate ground truth.
