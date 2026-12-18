"""Exercise the real tutorial entry points, not copied documentation snippets."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TutorialTests(unittest.TestCase):
    def run_script(self, name, *args, timeout=60):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, str(ROOT / "examples" / name), *args],
                              env=env, cwd=ROOT, capture_output=True, text=True, check=True, timeout=timeout)

    def test_workflow(self):
        # The workflow itself always averages over 100,000 draws; only the statistics' samples shrink here.
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("tutorial_workflow.py", "--output-dir", directory, "--n-samples", "20000",
                                     "--no-plot", timeout=300)
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertEqual(len(result.stdout.splitlines()), 13)          # the page quotes output.txt by line
        self.assertEqual((summary["outcome"], summary["order"]), ("accepted", 3))
        self.assertEqual([b["K"] for b in summary["builds"]], [17, 28, 37, 38])
        self.assertAlmostEqual(summary["runs"], 42.2, delta=0.05)        # Tutorial 2 quotes it
        self.assertLessEqual(summary["builds"][-1]["estimate"], 1e-2)
        self.assertEqual(summary["narrow"]["outcome"], "go")
        self.assertEqual((summary["narrow_P4"]["outcome"], summary["narrow_P4"]["K"]), ("accepted", 16))
        mean, variance = summary["exact_mean"], summary["exact_variance"]
        self.assertAlmostEqual(mean, 0.454041, places=5)                  # exp(-2 pi^2 0.2^2)
        self.assertAlmostEqual(summary["mean"], mean, delta=5*summary["mean_standard_error"])

    def test_surrogate(self):
        # Pins the claims of docs/tutorials/surrogate.rst at the page's own draws: order 2 on 64 cells sits at the
        # target (1.01% here, without the cap), so fewer draws can move it across.
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("tutorial_surrogate.py", "--output-dir", directory, "--no-plot", timeout=300)
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertEqual(len(result.stdout.splitlines()), 18)          # the page quotes output.txt by line
        self.assertEqual(summary["anchor_mean"], [0.0, 0.0])
        self.assertEqual(max(summary["probabilities"]), summary["probabilities"][0])
        self.assertAlmostEqual(summary["error_order0"], 0.50, delta=0.03)
        self.assertAlmostEqual(summary["error_order3"], 0.03, delta=0.005)
        first_met = {}
        for row in summary["trade"]:
            if row["error"] <= 1e-2:
                first_met.setdefault(row["order"], (row["K"], round(row["runs"], 1)))
        self.assertEqual(first_met, {2: (128, 135.5), 3: (64, 70.8), 4: (16, 18.6), 5: (16, 19.8), 6: (8, 10.5)})
        mean, variance = summary["exact_mean"], summary["exact_variance"]
        self.assertAlmostEqual(summary["mean"], mean, delta=5*summary["mean_standard_error"])
        self.assertAlmostEqual(summary["variance"]/variance, 1, delta=0.01)
        self.assertAlmostEqual(sum(summary["sobol_first"]), 0.96, delta=0.02)
        self.assertAlmostEqual(summary["classical_variance"]/variance, 1.07, delta=0.005)
        self.assertGreater(summary["classical_cdf_gap"], 0.15)
        self.assertLess(summary["tse_cdf_gap"], 0.006)

    def test_files(self):
        # Pins the claims of docs/tutorials/files.rst.
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("tutorial_files.py", "--output-dir", directory, "--no-plot", timeout=400)
            summary = json.loads((Path(directory) / "summary.json").read_text())
        self.assertEqual(len(result.stdout.splitlines()), 19)          # the page quotes output.txt by line
        self.assertEqual([r["runs"] for r in summary["requests"]], [16, 16, 11, 9, 1])
        self.assertEqual(summary["requests"][1]["ids"], [f"s1-{k:03d}" for k in range(2, 17)] + ["s2-001"])
        self.assertEqual(summary["requests"][1]["orders"], [3])
        self.assertEqual((summary["outcome"], summary["order"], summary["builds"]), ("accepted", 3, [17, 28, 37, 38]))
        self.assertEqual(summary["builds"], summary["drive_builds"])
        self.assertAlmostEqual(summary["runs"], 42.2, delta=0.05)
        self.assertTrue(summary["equals_drive"] and summary["saved_equals_study"])
        self.assertEqual((summary["rough_outcome"], summary["rough_order"]), ("accepted", 3))
        self.assertEqual(summary["rough_builds"], [17, 27, 37, 39])
        self.assertAlmostEqual(summary["rough_runs"], 44.4, delta=0.05)
        self.assertEqual(len(summary["rough_failed"]), 1)
        self.assertIn("did not converge", summary["rough_failed"][0])

    @unittest.skipUnless(os.environ.get("SPARROW_ROOT") and shutil.which("cmake")
                         and (os.environ.get("CXX") or shutil.which("c++")), "needs SPARROW_ROOT, CMake and a C++ compiler")
    def test_cpp_model(self):
        # Pins the claims of Tutorial 4: the reader's CMake build, the checks, and the two outcomes at the tie.
        with tempfile.TemporaryDirectory() as directory:
            out = self.run_script("tutorial_cpp_model.py", "--output-dir", directory, "--no-plot", timeout=600).stdout
        self.assertIn("a model in Python: accepted", out)
        self.assertIn("cpp:libcolebrook.so takes 2 inputs, TSEs of orders 0 to 6", out)
        self.assertIn("value check: 0 of 2000 values differ from the plain runs", out)
        gaps = [float(line.split()[-1]) for line in out.splitlines() if line.startswith("derivative check")]
        self.assertEqual(len(gaps), 2)
        self.assertLess(max(gaps), 1e-6)
        self.assertIn("outcome: accepted, at order 2\nbuild:  16 cells, estimate 0.0034", out)
        self.assertIn("true error against 200000 fresh plain runs: 0.0041", out)
        self.assertIn("with c(2) = 1.9: order 1, 40 cells, estimate 0.0099, true error 0.0131", out)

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
