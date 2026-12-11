"""Automatic backend policy, optional dependencies, and bounded fallback."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal
import honeycomb_uq as ss
from honeycomb_uq.optimizer import _auto_objective_backend


class DispatchTests(unittest.TestCase):
    def law(self):
        return ss.MultivariateNormal(np.zeros(3), np.eye(3))

    def test_workload_policy(self):
        for k, weights, expected in ((64, (1, 1, 1), "numpy"),
                                     (256, (1, 1, 1), "torch-cuda"),
                                     (1200, (1, 1, 1), "torch-cuda"),
                                     (1200, (1, 0, 0), "torch-cuda"),
                                     (1200, (0, 1, 0), "numpy")):
            obj = SimpleNamespace(m=k, d=120, grid=np.empty((120, 17)), orders=(1, 2),
                                  weights=dict(zip(("cdf", "moments", "cross"), weights)))
            self.assertEqual(_auto_objective_backend(obj, True, 150, 500, None)[0], expected)
            for moving, iterations, evaluations, seconds in ((False, 150, 500, None),
                    (True, 1, 500, None), (True, 150, 1, None), (True, 150, 500, 5.)):
                self.assertEqual(_auto_objective_backend(obj, moving, iterations, evaluations, seconds)[0],
                                 "numpy")

    def test_small_and_explicit_cpu_fits_do_not_probe_gpu(self):
        with patch("honeycomb_uq.optimizer._make_torch_objective", side_effect=AssertionError("GPU probe")):
            small = ss.optimize_input_srom(self.law(), 7, max_iterations=10)
            cpu = ss.optimize_input_srom(self.law(), 7, objective_backend="numpy", max_iterations=10)
        self.assertEqual(small.diagnostics["requested_objective_backend"], "auto")
        self.assertEqual(small.diagnostics["objective_backend"], "numpy")
        self.assertEqual(cpu.diagnostics["objective_backend_selection_reason"], "explicit_request")
        assert_array_equal(cpu.support, small.support)
        assert_array_equal(cpu.probabilities, small.probabilities)

    def test_missing_runtime_compiler_and_device_failures_fall_back(self):
        reference = ss.optimize_input_srom(self.law(), 7, objective_backend="numpy", max_iterations=10)
        for error in (ImportError("no torch"), RuntimeError("CUDA unavailable"),
                      OSError("compiler unavailable")):
            with patch("honeycomb_uq.optimizer._auto_objective_backend", return_value=("torch-cuda", "test")), \
                    patch("honeycomb_uq.optimizer._make_torch_objective", side_effect=error) as make:
                fit = ss.optimize_input_srom(self.law(), 7, max_iterations=10)
            self.assertEqual(make.call_count, 1)
            self.assertEqual(fit.diagnostics["objective_backend"], "numpy")
            self.assertIn(str(error), fit.diagnostics["objective_backend_fallback"])
            self.assertEqual(fit.diagnostics["evaluations"], reference.diagnostics["evaluations"]+1)
            assert_array_equal(reference.support, fit.support)
            assert_array_equal(reference.probabilities, fit.probabilities)

    def test_runtime_failure_and_nonfinite_gpu_results_fall_back(self):
        for nonfinite in (False, True):
            calls = []
            def make(obj):
                def evaluate(z):
                    calls.append(1)
                    if len(calls) == 3:
                        if nonfinite:
                            return np.nan, np.full(z.shape, np.nan)
                        raise RuntimeError("device failure after setup")
                    return obj.evaluate(z)
                return SimpleNamespace(evaluate=evaluate)
            with patch("honeycomb_uq.optimizer._auto_objective_backend", return_value=("torch-cuda", "test")), \
                    patch("honeycomb_uq.optimizer._make_torch_objective", side_effect=make):
                fit = ss.optimize_input_srom(self.law(), 7, max_iterations=10)
            self.assertEqual(len(calls), 3)
            self.assertEqual(fit.diagnostics["objective_backend"], "numpy")
            self.assertIsNotNone(fit.diagnostics["objective_backend_fallback"])
            self.assertLessEqual(fit.diagnostics["objective"], fit.diagnostics["initial_objective"])
            self.assertTrue(np.isfinite(fit.support).all())

    def test_fallback_obeys_remaining_evaluation_budget(self):
        def make(obj):
            calls = []
            def evaluate(z):
                calls.append(1)
                if len(calls) == 3:
                    raise RuntimeError("device failed")
                return obj.evaluate(z)
            return SimpleNamespace(evaluate=evaluate)
        with patch("honeycomb_uq.optimizer._auto_objective_backend", return_value=("torch-cuda", "test")), \
                patch("honeycomb_uq.optimizer._make_torch_objective", side_effect=make):
            fit = ss.optimize_input_srom(self.law(), 7, max_evaluations=3)
        self.assertEqual(fit.diagnostics["status"], "evaluation_budget_exhausted")
        self.assertEqual(fit.diagnostics["evaluations"], 3)
        self.assertFalse(fit.diagnostics["converged"])

    def test_explicit_gpu_failure_propagates(self):
        with patch("honeycomb_uq.optimizer._make_torch_objective", side_effect=RuntimeError("GPU unavailable")):
            with self.assertRaisesRegex(RuntimeError, "GPU unavailable"):
                ss.optimize_input_srom(self.law(), 7, objective_backend="torch-cuda")

    def test_fallback_honors_time_and_cancellation(self):
        for cancelling in (False, True):
            state = {"failed": False, "calls": 0}
            def make(obj):
                def evaluate(z):
                    state["calls"] += 1
                    if state["calls"] == 3:
                        state["failed"] = True
                        raise RuntimeError("device failed")
                    return obj.evaluate(z)
                return SimpleNamespace(evaluate=evaluate)
            with patch("honeycomb_uq.optimizer._auto_objective_backend", return_value=("torch-cuda", "test")), \
                    patch("honeycomb_uq.optimizer._make_torch_objective", side_effect=make), \
                    patch("honeycomb_uq.optimizer.perf_counter",
                          side_effect=lambda: 10. if state["failed"] else 0.):
                fit = ss.optimize_input_srom(self.law(), 7, max_seconds=5.,
                    cancellation=(lambda: state["failed"]) if cancelling else None)
            self.assertEqual(fit.diagnostics["status"], "cancelled" if cancelling else "time_budget_exhausted")
            self.assertEqual(fit.diagnostics["evaluations"], 3)
            self.assertFalse(fit.diagnostics["converged"])

    def test_large_probability_solver_uses_spg_with_override(self):
        law = ss.Independent([ss.Normal(0, 1)])
        for moving in (False, True):
            for requested, selected in (("auto", "spg"), ("slsqp", "slsqp"), ("spg", "spg")):
                fit = ss.optimize_input_srom(law, 256, optimize_locations=moving,
                                             probability_method=requested, max_evaluations=1)
                self.assertEqual(fit.diagnostics["probability_method"], selected)
                self.assertEqual(fit.diagnostics["objective_backend"], "numpy")


if __name__ == "__main__":
    unittest.main()
