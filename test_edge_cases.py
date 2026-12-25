"""Regression tests for certificate inputs and the guide's numerical examples."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evals.evaluate import kl_upper, real_rows
from study import best, joint_interval, tree_counts


class TestCertificateEdges(unittest.TestCase):
    def test_depth_type_before_comparison(self):
        for k in (None, "1", True, False, np.bool_(True), 1.0, -1, np.int32(-1),
                  np.timedelta64(1, "D"), np.array([1, 2]), np.array(1)):
            with self.subTest(depth=k):
                with self.assertRaisesRegex(ValueError, "depth"):
                    best([[1]], [[True]], k)
                with self.assertRaisesRegex(ValueError, "depth"):
                    tree_counts(1, 1, k)

    def test_integer_scalars_and_empty_test_menu(self):
        for k in (0, np.int32(1), np.uint64(2)):
            self.assertEqual(best([[1, 0], [0, 1]], [[True], [False]], k)[0],
                             1 if k == 0 else 2)
            self.assertEqual(best([[1, 2]], np.empty((1, 0), dtype=bool), k), (2, 1))

    def test_invalid_scores(self):
        for v in (np.inf, None, "x", 1j, True):
            with self.assertRaises(ValueError):
                best([[v]], [[True]], 0)

    def test_counts_and_confidence_inputs(self):
        for n in (True, 0, -2, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                kl_upper(.1, n)
            with self.assertRaises(ValueError):
                joint_interval(.1, n, 4)
        for args in [(0, 2, 1), (3, -1, 0)]:
            with self.assertRaises(ValueError):
                tree_counts(*args)
        for args in [(np.nan, 10, 1), (.1, 10, 0), (.1, 10, 1, 0), (.1, 10, 1, 1)]:
            with self.assertRaises(ValueError):
                joint_interval(*args)

    def test_nonfinite_audit_fields(self):
        source = Path(__file__).resolve().parent / "results"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "audits.csv").write_bytes((source / "audits.csv").read_bytes())
            lines = (source / "residual.csv").read_text().splitlines()
            i = next(i for i, line in enumerate(lines) if line.startswith("WDBC,0,2,"))
            cells = lines[i].split(",")
            for field in ("empirical", "upper", "test_gain", "separate_risk_cap"):
                modified = cells.copy()
                modified[lines[0].split(",").index(field)] = "nan"
                lines[i] = ",".join(modified)
                (root / "residual.csv").write_text("\n".join(lines))
                with self.assertRaises(ValueError):
                    real_rows(root)

    def test_cutoff_and_possible_positive_decision(self):
        threshold = math.ceil(2 * math.log(6 * 8116 / .05) / .03**2)
        self.assertEqual(threshold, 30643)
        self.assertGreater(joint_interval(0, threshold - 1, 8116, .05/3)[1], .03)
        self.assertLessEqual(joint_interval(0, threshold, 8116, .05/3)[1], .03)
        for n in (142, 449):
            self.assertGreater(joint_interval(.5, n, 8116, .05/3)[0], .03)

    def test_one_sided_example(self):
        def gain(p):
            return .25 - (1 - p)
        self.assertAlmostEqual(gain(.4), -.35)
        self.assertAlmostEqual(gain(.5), -.25)
        self.assertAlmostEqual(abs(gain(.4) - gain(.5)), .1)
