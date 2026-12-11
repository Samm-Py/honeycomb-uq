"""Objective equivalence, solver scaling, and feasible budget exits."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize
import honeycomb_uq as ss
from honeycomb_uq.optimizer import _SmoothObjective, _ProbabilityObjective, _simplex_spg, _project_simplex


spec = importlib.util.spec_from_file_location(
    "optimizer_reference", Path(__file__).resolve().parents[1] /
    "benchmarks/input_optimizer/reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class ObjectiveTests(unittest.TestCase):
    def test_reference_equivalence_with_scales_weights_and_zero_probabilities(self):
        rng = np.random.default_rng(17)
        for d in (1, 3, 20, 120):
            law = ss.MultivariateNormal(np.linspace(-.2, .3, d), np.eye(d))
            k = 7
            scales = {"cdf": rng.uniform(.5, 2, (d, 9)),
                      "moments": rng.uniform(.5, 2, (d, 4)),
                      "cross": rng.uniform(.5, 2, d*(d-1)//2)}
            x = rng.normal(size=(k, d))*.5
            p = np.r_[0., rng.dirichlet(np.ones(k-1))]
            z = np.r_[x.ravel(), p]
            for weights in ((.7, .2, 1.3), (0., 1., 0.), (1., 0., 1.)):
                with self.subTest(d=d, weights=weights):
                    args = (law, k, (1, 2, 3, 5), law.quantiles(np.linspace(.01, .99, 9)),
                            np.full(d, .2), weights, scales)
                    old, new = reference.ReferenceObjective(*args), _SmoothObjective(*args)
                    expected, gradient = old.evaluate(z)
                    actual, actual_gradient = new.evaluate(z)
                    assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
                    assert_allclose(actual_gradient, gradient, rtol=2e-12, atol=2e-12)
                    cached = _ProbabilityObjective(new, x)
                    value, gp = cached.evaluate(p)
                    assert_allclose(value, actual, rtol=2e-13, atol=2e-13)
                    assert_allclose(gp, actual_gradient[-k:], rtol=2e-12, atol=2e-12)
                    for discrete in (True, False):
                        a, b = old.residual_summary(z, discrete), new.residual_summary(z, discrete)
                        for name in a:
                            assert_allclose(list(a[name].values()), list(b[name].values()),
                                            rtol=2e-12, atol=2e-12)

    def test_zero_weight_cross_statistics_do_not_overflow_objective(self):
        law = ss.Independent([ss.Normal(0, 1), ss.Normal(0, 1)])
        obj = _SmoothObjective(law, 2, (1,), np.zeros((2, 2)), np.ones(2), (0., 1., 0.))
        x = np.array([[1e160, 1e160], [-1e160, -1e160]])
        z = np.r_[x.ravel(), .5, .5]
        with np.errstate(over="raise", invalid="raise"):
            value, gradient = obj.evaluate(z)
            self.assertEqual(value, 0.)
            assert_array_equal(gradient, 0.)


class SolverTests(unittest.TestCase):
    def law(self, d=3):
        return ss.MultivariateNormal(np.zeros(d), .5**abs(np.arange(d)[:, None]-np.arange(d)))

    def test_alternating_moves_locations_and_improves_fit_reproducibly(self):
        law = self.law()
        initial = law.sample(8, 11)*.5
        options = dict(initial_support=initial, method="alternating", max_iterations=100)
        a = ss.optimize_input_srom(law, 8, **options)
        b = ss.optimize_input_srom(law, 8, **options)
        assert_array_equal(a.support, b.support)
        assert_array_equal(a.probabilities, b.probabilities)
        self.assertGreater(np.max(abs(a.support-initial)), .1)
        self.assertLess(a.diagnostics["objective"], a.diagnostics["initial_objective"]*.1)
        self.assertGreater(a.diagnostics["location_iterations"], 0)
        self.assertGreater(a.diagnostics["probability_iterations"], 0)
        self.assertLessEqual(a.diagnostics["iterations"], 100)
        self.assertAlmostEqual(a.probabilities.sum(), 1., places=8)
        self.assertTrue((a.probabilities >= 0).all())
        self.assertTrue(law.contains(a.support).all())
        self.assertFalse(a.support.flags.writeable)

    def test_auto_avoids_large_joint_workspace(self):
        with patch("honeycomb_uq.optimizer.minimize", wraps=minimize) as solver:
            fit = ss.optimize_input_srom(self.law(120), 16, max_iterations=5)
        diag = fit.diagnostics
        self.assertEqual(diag["method"], "alternating-L-BFGS-B/SLSQP")
        self.assertGreater(diag["joint_slsqp_workspace_bytes_estimate"], 64*1024**2)
        self.assertLess(diag["solver_workspace_bytes_estimate"], 1024**2)
        for call in solver.call_args_list:
            if call.kwargs["method"] == "SLSQP":
                self.assertEqual(len(call.args[1]), 16)

    def test_resource_failure_before_sampling_or_solver(self):
        law = self.law(120)
        with patch.object(law, "sample", side_effect=AssertionError("sampled")), \
                patch("honeycomb_uq.optimizer.minimize", side_effect=AssertionError("solved")):
            with self.assertRaisesRegex(ValueError, "workspace"):
                ss.optimize_input_srom(law, 64, method="slsqp")
            with self.assertRaisesRegex(ValueError, "workspace"):
                ss.optimize_input_srom(law, 64, method="alternating", max_solver_bytes=1)

    def test_fixed_support_solves_only_probabilities_including_boundary_solution(self):
        law = ss.Independent([ss.Normal(2., 1.)])
        fit = ss.optimize_input_srom(law, 2, initial_support=[[-1.], [1.]],
                                    optimize_locations=False, moment_orders=(1,),
                                    objective_weights=(0., 1., 0.))
        assert_array_equal(fit.support, [[-1.], [1.]])
        assert_allclose(fit.probabilities, [0., 1.], atol=1e-12)
        self.assertEqual(fit.diagnostics["method"], "SLSQP-probabilities")
        self.assertLess(fit.diagnostics["projected_gradient_norm"], 1e-8)

    def test_work_limits_preserve_feasibility_for_all_backends(self):
        for method, moving in (("slsqp", True), ("alternating", True), ("auto", False)):
            for limit in (1, 2, 5):
                with self.subTest(method=method, moving=moving, limit=limit):
                    fit = ss.optimize_input_srom(self.law(), 8, method=method,
                                                optimize_locations=moving, max_evaluations=limit)
                    diag = fit.diagnostics
                    self.assertEqual(diag["status"], "evaluation_budget_exhausted")
                    self.assertEqual(diag["evaluations"], limit)
                    self.assertEqual(diag["full_evaluations"]+diag["probability_evaluations"], limit)
                    self.assertLessEqual(diag["objective"], diag["initial_objective"])
                    self.assertAlmostEqual(fit.probabilities.sum(), 1., places=8)
                    self.assertTrue((fit.probabilities >= 0).all())

    def test_cancellation_and_time_limit_return_best_alternating_fit(self):
        calls = []
        def cancel():
            calls.append(1)
            return len(calls) > 8
        fit = ss.optimize_input_srom(self.law(), 8, method="alternating", cancellation=cancel)
        self.assertEqual(fit.diagnostics["status"], "cancelled")
        self.assertFalse(fit.diagnostics["converged"])
        with patch("honeycomb_uq.optimizer.perf_counter", side_effect=np.arange(0., 10., .01)):
            fit = ss.optimize_input_srom(self.law(), 8, method="alternating", max_seconds=.05)
        self.assertEqual(fit.diagnostics["status"], "time_budget_exhausted")
        self.assertTrue(np.isfinite(fit.support).all())

    def test_alternating_convergence_requires_joint_stationarity(self):
        law = ss.Independent([ss.Normal(.4, 1.)])
        fit = ss.optimize_input_srom(law, 2, method="alternating", moment_orders=(1,),
                                    objective_weights=(0., 1., 0.), initial_support=[[-.5], [.5]])
        self.assertEqual(fit.diagnostics["status"], "converged")
        self.assertLessEqual(fit.diagnostics["projected_gradient_norm"], 1e-5)
        assert_allclose(fit.probabilities @ fit.support, [.4], atol=1e-6)

    def test_scaled_location_coordinates_preserve_units(self):
        rng = np.random.default_rng(15)
        initial = rng.uniform(-1, 1, (6, 2))
        scale = np.array([.001, 1000.])
        law = ss.Independent([ss.Uniform(-1, 1)]*2)
        scaled_law = ss.Independent([ss.Uniform(-s, s) for s in scale])
        a = ss.optimize_input_srom(law, 6, initial_support=initial, method="alternating", max_iterations=60,
                                  statistic_scales="absolute")
        b = ss.optimize_input_srom(scaled_law, 6, initial_support=initial*scale,
                                  method="alternating", max_iterations=60,
                                  statistic_scales={"moments": scale[:, None]**np.array([1, 2]),
                                                    "cross": np.prod(scale)})
        assert_allclose(a.diagnostics["objective"], b.diagnostics["objective"], rtol=1e-7, atol=1e-10)
        assert_allclose(a.support, b.support/scale, atol=2e-6)
        # The default natural scales (E|X_a|^q, sqrt(E[X_a^2] E[X_b^2])) follow each input's units,
        # so the default fit is unit invariant without explicit scales.
        c = ss.optimize_input_srom(law, 6, initial_support=initial, method="alternating", max_iterations=60)
        e = ss.optimize_input_srom(scaled_law, 6, initial_support=initial*scale, method="alternating",
                                  max_iterations=60)
        assert_allclose(c.diagnostics["objective"], e.diagnostics["objective"], rtol=1e-7, atol=1e-10)
        assert_allclose(c.support, e.support/scale, atol=2e-6)

    def test_invalid_backend_options(self):
        for options in ({"method": "unknown"}, {"max_solver_bytes": 0},
                        {"probability_method": "unknown"},
                        {"method": "slsqp", "probability_method": "spg"},
                        {"gradient_tolerance": 0}, {"gradient_tolerance": np.nan}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ss.optimize_input_srom(self.law(), 3, **options)


class ProbabilitySolverTests(unittest.TestCase):
    def test_spg_matches_reference_on_simplex_quadratics(self):
        rng = np.random.default_rng(41)
        for singular in (False, True):
            matrix = rng.normal(size=(15, 8))
            if singular:
                matrix[:, 1] = matrix[:, 0]  # Duplicate support features.
            target = rng.normal(size=15)
            def fun(p):
                residual = matrix @ p-target
                return .5*float(residual @ residual), matrix.T @ residual
            p0 = np.full(8, 1/8)
            visited = []
            actual = _simplex_spg(fun, p0, max_iterations=3000, gradient_tolerance=1e-7,
                                  callback=lambda p: visited.append(p.copy()))
            expected = minimize(fun, p0, jac=True, method="SLSQP", bounds=[(0., 1.)]*8,
                                constraints=[{"type": "eq", "fun": lambda p: p.sum()-1.,
                                              "jac": lambda p: np.ones(8)}],
                                options={"ftol": 1e-13, "maxiter": 3000})
            self.assertTrue(actual.success, actual.message)
            assert_allclose(actual.fun, expected.fun, atol=2e-10, rtol=2e-10)
            self.assertLessEqual(np.max(abs(actual.x-_project_simplex(actual.x-actual.jac))), 1e-7)
            for p in visited:
                self.assertTrue((p >= 0.).all())
                assert_allclose(p.sum(), 1., atol=1e-14)

    def test_spg_exact_boundary_flat_and_single_anchor(self):
        assert_array_equal(_project_simplex(np.array([1e300, -1e300, 0.])), [1., 0., 0.])
        for k in (1, 4):
            gradient = np.arange(k, dtype=float)
            for flat in (True, False):
                g = np.zeros(k) if flat else gradient
                result = _simplex_spg(lambda p: (float(g @ p), g), np.full(k, 1/k),
                                      max_iterations=30, gradient_tolerance=1e-10, callback=lambda p: None)
                self.assertTrue(result.success)
                if not flat:
                    assert_allclose(result.x, np.eye(k)[0], atol=1e-12)

    def test_fixed_support_scaled_and_boundary_fits(self):
        law = ss.Independent([ss.Normal(2., 1.)])
        fit = ss.optimize_input_srom(law, 2, initial_support=[[-1.], [1.]],
                                    optimize_locations=False, probability_method="spg", moment_orders=(1,),
                                    objective_weights=(0., 1., 0.))
        assert_array_equal(fit.support, [[-1.], [1.]])
        assert_allclose(fit.probabilities, [0., 1.], atol=1e-12)
        self.assertEqual(fit.diagnostics["method"], "SPG-probabilities")
        self.assertTrue(fit.diagnostics["converged"])
        self.assertLessEqual(fit.diagnostics["projected_gradient_norm"], 1e-5)
        for scale in (1e-3, 1e3):
            fit = ss.optimize_input_srom(ss.Independent([ss.Normal(.4*scale, scale)]), 2,
                                        initial_support=[[-scale], [scale]], optimize_locations=False,
                                        probability_method="spg", moment_orders=(1,),
                                        objective_weights=(0., 1., 0.), statistic_scales={"moments": scale})
            assert_allclose(fit.probabilities, [.3, .7], atol=1e-8)
            self.assertTrue(fit.diagnostics["converged"])

    def test_large_auto_fits_without_probability_slsqp(self):
        d, k = 120, 1200
        law = ss.MultivariateNormal(np.zeros(d), np.eye(d))
        with patch("honeycomb_uq.optimizer.minimize", wraps=minimize) as solver:
            fit = ss.optimize_input_srom(law, k, max_iterations=21, max_evaluations=100)
        diag = fit.diagnostics
        self.assertEqual(diag["probability_method"], "spg")
        self.assertGreater(diag["probability_iterations"], 0)
        self.assertGreater(diag["probability_slsqp_workspace_bytes_estimate"], 64*1024**2)
        self.assertLess(diag["solver_workspace_bytes_estimate"], 64*1024**2)
        self.assertLess(diag["probability_solver_workspace_bytes_estimate"], 1024**2)
        self.assertTrue(all(c.kwargs['method'] == 'L-BFGS-B' for c in solver.call_args_list))
        self.assertLess(diag["objective"], diag["initial_objective"])
        self.assertTrue((fit.probabilities >= 0).all())
        assert_allclose(fit.probabilities.sum(), 1., atol=1e-8)
        with patch.object(law, "sample", side_effect=AssertionError("sampled")):
            with self.assertRaisesRegex(ValueError, "workspace"):
                ss.optimize_input_srom(law, k, probability_method="slsqp")

    def test_spg_budget_and_cancellation_preserve_best_candidate(self):
        law = ss.MultivariateNormal(np.zeros(3), np.eye(3))
        for moving in (True, False):
            for budget in (1, 2, 5):
                fit = ss.optimize_input_srom(law, 9, probability_method="spg",
                                             optimize_locations=moving, max_evaluations=budget)
                self.assertEqual(fit.diagnostics["status"], "evaluation_budget_exhausted")
                self.assertEqual(fit.diagnostics["evaluations"], budget)
                self.assertLessEqual(fit.diagnostics["objective"], fit.diagnostics["initial_objective"])
                self.assertTrue((fit.probabilities >= 0).all())
                assert_allclose(fit.probabilities.sum(), 1., atol=1e-8)
        calls = []
        def cancel():
            calls.append(1)
            return len(calls) > 8
        fit = ss.optimize_input_srom(law, 9, probability_method="spg", optimize_locations=False,
                                     cancellation=cancel)
        self.assertEqual(fit.diagnostics["status"], "cancelled")
        self.assertFalse(fit.diagnostics["converged"])
        with patch("honeycomb_uq.optimizer.perf_counter", side_effect=np.arange(0., 10., .01)):
            fit = ss.optimize_input_srom(law, 9, probability_method="spg", optimize_locations=False,
                                         max_seconds=.08)
        self.assertEqual(fit.diagnostics["status"], "time_budget_exhausted")
        self.assertFalse(fit.diagnostics["converged"])

    def test_spg_iteration_limit_is_not_convergence(self):
        law = ss.MultivariateNormal(np.zeros(3), np.eye(3))
        fit = ss.optimize_input_srom(law, 9, probability_method="spg", optimize_locations=False,
                                     max_iterations=1, gradient_tolerance=1e-12)
        self.assertEqual(fit.diagnostics["status"], "iteration_budget_exhausted")
        self.assertEqual(fit.diagnostics["probability_iterations"], 1)
        self.assertGreater(fit.diagnostics["projected_gradient_norm"], 1e-12)


if __name__ == "__main__":
    unittest.main()
