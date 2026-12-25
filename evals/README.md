# Evaluation of negative certificates

Read the [referee report](REFEREE.md) for the proofs, counterexamples and limitations. From the root of the repository, run the following commands to use the saved [residual gains](../results/residual.csv) and [audit sample sizes](../results/audits.csv).

~~~sh
python -m pip install -r requirements.txt
python -m unittest evals.test_evaluation
python -m evals.evaluate
~~~

To regenerate everything, install dependencies and run `python reproduce.py` once from the project root. This includes the evaluation and tests. The standalone evaluation overwrites the five files below.

## Reading the tables

Each simulated setting uses 5,000 trials. Rates are fractions between 0 and 1. A stop means the proposed upper limit is at most 0.03. Undercoverage means the limit falls below the population gain by more than the numerical tolerance of 1e-12. A false stop means the rule stops when the population gain exceeds 0.03. A low false-stop rate can coexist with frequent abstention.

The stress experiment counts four cells per trial. The mixture experiment generates two independent halves with four cells each. Its `total_labels` counts both halves, even for methods that use only the audit half. The `replacement_only` column value identifies a deliberately mismatched comparator when assessing convex mixtures. The real-data study has no known population optimum, so it reports bounds and held-out gains.

## Outputs

| Output | Question |
|---|---|
| [Stress tests](results/stress.csv) | When does the audit stop too early? |
| [Weighted steps](results/line_search.csv) | Can a partial update beat every full replacement? |
| [Mixtures](results/mixtures.csv) | Does a convex certificate address that failure? |
| [Real-data comparisons](results/referee_real.csv) | Does the bound beat a baseline based on current risk alone? |

![Stop frequencies for three population gains](results/stress.png)
