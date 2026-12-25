# Evaluation of negative certificates

Read the [referee report](REFEREE.md) for the proofs, counterexamples and limitations. From the root of the repository, run the following commands to use the saved [real-data audit](../results/residual.csv).

~~~sh
python -m pip install -r requirements.txt
python -m unittest evals.test_evaluation
python -m evals.evaluate
~~~

To regenerate the base study first, run `python reproduce.py` before the commands above. The evaluation imports best, gain and write from the root study.py module. SciPy is installed with scikit-learn.

| Output | Question |
|---|---|
| [Stress tests](results/stress.csv) | When does the audit stop too early? |
| [Weighted steps](results/line_search.csv) | Can a partial update beat every full replacement? |
| [Mixtures](results/mixtures.csv) | Does a convex certificate address that failure? |
| [Real-data comparisons](results/referee_real.csv) | Does the bound beat a baseline based on current risk alone? |

![Stop frequencies for three population gains](results/stress.png)
