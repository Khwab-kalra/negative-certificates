"""Regression checks for the published protocol and its generated evidence."""
import csv
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits

from evals.evaluate import depth_two, kl_upper, real_rows
from study import best, joint_interval, tree_counts

ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


class TestProtocol(unittest.TestCase):
    def test_invalid_tree_inputs(self):
        scores = np.ones((3, 2))
        tests = np.zeros((3, 1), dtype=bool)
        for x, s, k in [(scores, tests, -1), (scores, tests[:2], 1),
                        (scores, tests.astype(int), 1), (scores * np.nan, tests, 0)]:
            with self.assertRaises(ValueError):
                best(x, s, k)

    def test_kl_endpoints(self):
        self.assertEqual(kl_upper(1, 10), 1)
        for p, n in [(1.1, 10), (-.1, 10), (0, 0)]:
            with self.assertRaises(ValueError):
                kl_upper(p, n)

    def test_invalid_audit_keys(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'audits.csv'
            path.write_text('task,seed,depth,n\nWDBC,0,2,142\n' + 'WDBC,0,2,142\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                depth_two(path)
            path.write_text('task,seed,depth,n\nWDBC,0,2,142\n')
            (path.parent / 'residual.csv').write_text('task,seed,depth\n')
            with self.assertRaisesRegex(ValueError, 'matching'):
                real_rows(path.parent)

    def test_class_sizes_and_intervals(self):
        self.assertEqual(tree_counts(4, 3, 2), [4, 52, 8116])
        self.assertEqual(tree_counts(2, 1, 2), [2, 6, 38])
        self.assertLess(joint_interval(.1, 1000, 38)[1], joint_interval(.1, 1000, 8116)[1])
        audits = read('results/audits.csv')
        self.assertEqual(len(audits), 120)
        for row in audits:
            n = int(row['n'])
            self.assertEqual(n, {'WDBC': 142, 'Parity': 449}[row['task']])
            self.assertEqual(int(row['count']), [4, 52, 8116][int(row['depth'])])
            loss = float(row['empirical'])
            radius = math.sqrt(2 * math.log(2 * 8116 / .05) / n)
            self.assertAlmostEqual(float(row['upper']), min(1, loss + radius))
            self.assertAlmostEqual(float(row['lower']), max(0, loss - radius))

    def test_targets_and_features(self):
        for task, loader in [('WDBC', load_breast_cancer), ('Parity', load_digits)]:
            data = loader()
            path = ROOT / 'data' / (task + '.csv')
            with path.open() as f:
                self.assertEqual(next(csv.reader(f)), [*data.feature_names, 'original', 'binary'])
            a = np.loadtxt(path, delimiter=',', skiprows=1)
            np.testing.assert_allclose(a[:, :-2], data.data, rtol=1e-11)
            np.testing.assert_array_equal(a[:, -2], data.target)
            np.testing.assert_array_equal(a[:, -1], data.target % 2)

    def test_synthetic_population(self):
        raw = read('data/synthetic.csv')
        self.assertEqual(len(raw), 48)
        for row in raw:
            self.assertTrue(0 <= int(row['hits']) <= int(row['n']))
            x, z = int(row['x']), int(row['z'])
            signal = {'main': .4*x, 'coin': 0, 'xor': .4*x*z, 'boundary': .18*x*z}
            self.assertAlmostEqual(float(row['eta']), .5 + signal[row['group']])
        for r in read('results/synthetic.csv'):
            expected = .16 if r['group'] == 'xor' and int(r['depth']) else 0
            self.assertAlmostEqual(float(r['truth']), expected)

    def test_score_table(self):
        raw = read('results/scores.csv')
        summary = read('results/summary.csv')
        self.assertEqual((len(raw), len(summary)), (280, 14))
        for row in summary:
            values = [r for r in raw if (r['task'], r['model']) == (row['task'], row['model'])]
            self.assertEqual(sorted(int(r['seed']) for r in values), list(range(20)))
            for metric in ('brier', 'accuracy'):
                a = np.array([float(r[metric]) for r in values])
                self.assertTrue(((0 <= a) & (a <= 1)).all())
                self.assertAlmostEqual(float(row[metric]), a.mean())
                self.assertAlmostEqual(float(row['sd_' + metric]), a.std(ddof=1))

    def test_residual_and_referee(self):
        raw = read('results/residual.csv')
        self.assertEqual(len(raw), 120)
        derived = read('evals/results/referee_real.csv')
        self.assertEqual(len(derived), 40)
        for task, negatives in [('WDBC', 14), ('Parity', 1)]:
            rows = [r for r in raw if r['task'] == task and r['depth'] == '2']
            self.assertEqual(sum(float(r['test_gain']) < 0 for r in rows), negatives)
            self.assertTrue(all(float(r['empirical']) <= .03 < float(r['upper']) for r in rows))
            for col in ['original', 'fixed_depth', 'risk_hoeffding', 'risk_kl']:
                self.assertTrue(all(float(r[col]) > .03 for r in derived if r['task'] == task))
        for row, expected in zip(derived, real_rows(ROOT / 'results'), strict=True):
            self.assertEqual(row['task'], expected[0])
            np.testing.assert_allclose(list(map(float, list(row.values())[1:])), expected[1:])

    def test_monte_carlo_tables(self):
        for table, count, size, truth in [('stress', 270, 'per_cell', 'true_gain'),
                                         ('mixtures', 168, 'per_cell_each_split', 'convex_truth')]:
            rows = read('evals/results/' + table + '.csv')
            keys = {(float(r['a']), int(r[size]), r['method']) for r in rows}
            self.assertEqual((len(rows), len(keys)), (count, count))
            for r in rows:
                a = float(r['a'])
                target = max(0, round(.8*a-.16, 10)) if table == 'stress' else a*a
                self.assertAlmostEqual(float(r[truth]), target)
                for col in ('stop_rate', 'false_stop_rate', 'undercoverage'):
                    rate = float(r[col])
                    self.assertTrue(0 <= rate <= 1)
                    self.assertAlmostEqual(rate*5000, round(rate*5000))
                self.assertEqual(float(r['false_stop_rate']), float(r['stop_rate']) if target > .03 else 0)
        for r in read('evals/results/line_search.csv'):
            step = float(r['step'])
            self.assertAlmostEqual(float(r['population_gain']), .144*step - .16*step**2)

    def test_published_tables(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        review = (ROOT / "evals/REFEREE.md").read_text(encoding="utf-8")
        scores = read("results/summary.csv")
        def table(text, label):
            line, = [s for s in text.splitlines() if s.startswith("| " + label + " |")]
            return [float(x.strip().rstrip("%")) for x in line.strip("|").split("|")[1:]]

        for label, model in zip(["Prevalence", "Stump", "Logistic", "Boosting",
                                 "Depth 0", "Depth 1", "Depth 2"],
                                ["constant", "stump", "logistic", "boosting",
                                 "repair0", "repair1", "repair2"], strict=True):
            actual = []
            for task in ("WDBC", "Parity"):
                row, = [r for r in scores if r["model"] == model and r["task"] == task]
                actual.extend([round(float(row["brier"]), 4), round(100*float(row["accuracy"]), 2)])
            self.assertEqual(table(readme, label), actual)

        real = read("evals/results/referee_real.csv")
        for label, col in [("Original joint bound", "original"), ("Fixed depth, one-sided", "fixed_depth"),
                           ("Baseline loss only, Hoeffding", "risk_hoeffding"),
                           ("Baseline loss only, KL", "risk_kl")]:
            means = [np.mean([float(r[col]) for r in real if r["task"] == task])
                     for task in ("WDBC", "Parity")]
            self.assertEqual(table(review, label), [round(float(x), 4) for x in means])

        stress = read("evals/results/stress.csv")
        for line in review.splitlines():
            if not line.startswith(("| 0 |", "| .010 |", "| .032 |")):
                continue
            cells = [x.strip() for x in line.strip("|").split("|")]
            gain, n = float(cells[0]), int(cells[1].replace(",", ""))
            for col, method in zip(cells[2:], ["point", "cell_box", "union", "one_sided"], strict=True):
                subset = [r for r in stress if float(r["true_gain"]) == gain
                          and int(r["per_cell"]) == n and r["method"] == method]
                if gain == 0:
                    subset = [r for r in subset if float(r["a"]) == .18]
                row, = subset
                self.assertEqual(float(col.rstrip("%")), round(100*float(row["stop_rate"]), 2))

    def test_local_links(self):
        for file in [*ROOT.glob('*.md'), *(ROOT / 'evals').glob('*.md')]:
            for url in re.findall(r'\]\(([^)]+)\)', file.read_text(encoding='utf-8')):
                if not url.startswith(('https://', '#')):
                    self.assertTrue((file.parent / url.split('#')[0]).is_file(), (file, url))
