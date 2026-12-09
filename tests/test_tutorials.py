"""Exercise the real tutorial entry points, not copied documentation snippets."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TutorialTests(unittest.TestCase):
    def run_script(self, name, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, str(ROOT / "examples" / name), *args],
                              env=env, cwd=ROOT, capture_output=True, text=True, check=True, timeout=60)

    def test_correlated_polynomial(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("tutorial_polynomial.py", "--output-dir", directory,
                                     "--n-samples", "2048", "--validation-samples", "512", "--no-plot")
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertIn("integration uncertainty only", result.stdout)
        self.assertLess(summary["prediction_rmse"], 1e-12)
        self.assertAlmostEqual(summary["exact_mean"], 3.56)
        self.assertAlmostEqual(summary["exact_variance"], 14.69)
        self.assertEqual(sum(summary["cell_counts"]), 2048)
        self.assertEqual(summary["model_evaluations_for_jets"], 8)

    def test_ishigami_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_script("tutorial_ishigami.py", "--output-dir", directory,
                            "--n-samples", "2048", "--validation-samples", "512", "--no-plot")
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertEqual([row["order"] for row in summary["orders"]], [2, 4, 6])
        self.assertEqual([row["coefficients_per_anchor"] for row in summary["orders"]], [10, 35, 84])
        self.assertEqual(summary["validation_samples"], 512)
        self.assertAlmostEqual(summary["exact_variance"], 13.844587940719254)
        # No assertion of monotone accuracy or successful convergence: those
        # would turn example observations into unjustified method guarantees.
        for row in summary["orders"]:
            self.assertGreaterEqual(row["rmse"], 0)
            self.assertEqual(row["model_evaluations_for_jets"], 32)

    def test_supplied_jets(self):
        result = self.run_script("tutorial_supplied_jets.py")
        self.assertIn("Predictions: [1.0, 8.0, 11.0]", result.stdout)
        self.assertIn("Squared distances: [0.0, 2.0, 5.0]", result.stdout)

    def test_directional_ridge(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_script("tutorial_directional.py", "--output-dir", directory,
                            "--n-samples", "2048", "--validation-samples", "512", "--no-plot")
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertEqual(summary['dimension'],20)
        self.assertEqual(summary['models']['full']['total_coefficients'],12*231)
        self.assertEqual(summary['models']['rank_two']['total_coefficients'],12*6)
        for name in ('full','rank_two'):
            self.assertLess(summary['models'][name]['rmse'],1e-11)
        self.assertGreater(summary['models']['rank_one']['rmse'],.1)
        self.assertEqual(sum(summary['cell_counts']),2048)
        for row in summary['models'].values():
            self.assertEqual(row['model_evaluations'],12)
            self.assertGreaterEqual(row['prediction_seconds_median'],0)

    def test_local_pca_response_counterexample(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_script("tutorial_local_pca.py", "--output-dir", directory,
                            "--n-samples", "2048", "--validation-samples", "512", "--no-plot")
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertEqual(summary['geometry']['model_evaluations'],0)
        self.assertEqual(sum(c['samples'] for c in summary['geometry']['cells']),summary['geometry']['samples'])
        self.assertEqual(len(summary['ranks']),8)
        for name in ('ordinary','sensitive'):
            self.assertLess(summary['results'][name]['full']['normalized_rmse'],1e-10)
            self.assertEqual(summary['results'][name]['pca']['model_evaluations'],8)
        self.assertLess(summary['results']['ordinary']['pca']['normalized_rmse'],.01)
        self.assertGreater(summary['results']['sensitive']['pca']['normalized_rmse'],.1)
        self.assertTrue(all(c['variance_target_reached'] for c in summary['geometry']['cells']))


if __name__ == "__main__":
    unittest.main()
