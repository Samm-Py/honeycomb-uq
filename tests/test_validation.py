"""Original-model validation: value sources, budgets and failures, targeted cells, metrics, tolerance."""
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats
import honeycomb_uq as ss


def linear_cells():
    """Order-1 cells of the response x^2 on U(-2, 2): known, deterministic errors."""
    law = ss.Independent([ss.Uniform(-2., 2.)])
    anchors = np.array([[-1.5], [-0.5], [0.5], [1.5]])
    s = ss.SROM.from_jets(ss.InputSROM(anchors, np.full(4, .25)), [[a*a, 2*a] for a in anchors[:, 0]], order=1,
                          distribution=law)
    return s, (lambda x: x[:, 0]**2)


class CountingModel:
    """Records every point it is sent; values are the surrogate plus a chosen error function."""

    def __init__(self, surrogate, error):
        self.surrogate, self.error, self.sent = surrogate, error, 0

    def values(self, x):
        self.sent += len(x)
        return self.surrogate.predict(x)-self.error(x)


class ValidationTests(unittest.TestCase):
    def test_exact_surrogate_and_value_sources(self):
        law = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        inp = ss.optimize_input_srom(law, 6, seed=1, max_seconds=None)
        model = ss.SparrowModel('polynomial')
        s = ss.SROM.build(inp, model, order=2, distribution=law)
        r = s.validate(model, max_model_evaluations=50, seed=3)          # order-0 jets give the values
        self.assertEqual((r.status, r.scope, r.model, r.attempted, r.successful), ("completed", "global",
                                                                                   "SPARROW:polynomial", 50, 50))
        self.assertLess(r.rmse, 1e-10)
        self.assertAlmostEqual(r.q2, 1.0, places=12)
        a, b = r.points.T
        assert_allclose(r.model_values, 1+a+2*b+a*a+a*b+2*b*b, atol=1e-12)
        # A plain callable, a values() method, and a directional-only provider agree.
        exact = lambda x: 1+x[:, 0]+2*x[:, 1]+x[:, 0]**2+x[:, 0]*x[:, 1]+2*x[:, 1]**2

        class Values:
            def values(self, x):
                return exact(x)

        class Directional:
            def directional_jets(self, x, bases, order):
                assert order == 0 and bases.shape == (len(x), 2, 1)
                return exact(x)[:, None]
        for source in (exact, Values(), Directional()):
            other = s.validate(source, max_model_evaluations=50, seed=3)
            assert_array_equal(other.points, r.points)
            assert_allclose(other.model_values, r.model_values, atol=1e-12)
        with self.assertRaises(TypeError):
            s.validate(object(), max_model_evaluations=10)

    def test_metrics_match_direct_computation(self):
        s, f = linear_cells()
        r = s.validate(f, max_model_evaluations=400, seed=5, orders=(1, 3))
        x, y, truth = r.points, r.predictions, r.model_values
        assert_array_equal(y, s.predict(x))
        assert_array_equal(r.cell_ids, s.assign(x))
        e = y-truth
        self.assertAlmostEqual(r.bias, e.mean())
        self.assertAlmostEqual(r.rmse, np.sqrt(np.mean(e*e)))
        self.assertTrue(r.rmse_interval[0] < r.rmse < r.rmse_interval[1])
        self.assertAlmostEqual(r.q2, 1-np.sum(e*e)/np.sum((truth-truth.mean())**2))
        self.assertAlmostEqual(r.normalized_rmse, r.rmse/np.std(truth, ddof=1))
        self.assertAlmostEqual(r.max_abs_error, np.abs(e).max())
        self.assertAlmostEqual(r.largest_error_share, np.max(e*e)/np.sum(e*e))
        median, interval = r.abs_error_quantiles[0.5]
        self.assertEqual(median, np.sort(np.abs(e))[199])                      # X_(200) of 400
        self.assertTrue(interval[0] <= median <= interval[1])
        self.assertAlmostEqual(r.moments["variance"]["difference"], np.var(y)-np.var(truth))
        self.assertAlmostEqual(r.moments["raw"][3]["difference"], np.mean(y**3-truth**3))
        # Truncation table: order 0 uses the anchor values, order 1 the full linear cells.
        T = s.predict_truncations(x)
        assert_allclose(r.order_rmse, np.sqrt(np.mean((T-truth[:, None])**2, axis=0)))
        self.assertGreater(r.order_rmse[0], r.order_rmse[1])
        # A tangent line lies below x^2, so every error f_hat - f = -(x - a)^2 is nonpositive.
        self.assertTrue(np.all(e <= 1e-15))
        cells = {c["cell"]: c for c in r.per_cell}
        self.assertEqual(sum(c["count"] for c in r.per_cell), 400)
        shares = [c["share_of_squared_error"] for c in r.per_cell]
        self.assertEqual(shares, sorted(shares, reverse=True))
        self.assertAlmostEqual(sum(shares), 1.0)
        k = 2
        inside = r.cell_ids == k
        self.assertAlmostEqual(cells[k]["rmse"], np.sqrt(np.mean(e[inside]**2)))
        self.assertEqual(len(cells[k]["rmse_by_order"]), 2)

    def test_budget_failures_and_no_replacement(self):
        s, f = linear_cells()
        calls = []

        def flaky(x):
            calls.append(len(x))
            if np.any(x[:, 0] > 1.9):
                raise RuntimeError("solver diverged")
            out = f(x)
            out[x[:, 0] < -1.9] = np.nan
            return out
        r = s.validate(flaky, max_model_evaluations=200, seed=2, batch_size=16)
        self.assertEqual(sum(calls), 200)                         # never more than the budget
        self.assertEqual(r.attempted, 200)
        self.assertEqual(len(r.points), 200)                       # failed points are not replaced
        self.assertEqual(r.status, "incomplete")
        failed = set(r.diagnostics["failed_points"])
        self.assertEqual(r.successful, 200-len(failed))
        self.assertTrue(np.all(np.isnan(r.model_values[sorted(failed)])))
        errors = {item["error"] for item in r.failures}
        self.assertIn("nonfinite value", errors)
        self.assertTrue(any("solver diverged" in e for e in errors))
        self.assertEqual(sum(r.diagnostics["failed_cells"].values()), len(failed))
        with self.assertRaisesRegex(ValueError, "returned 1 values"):
            s.validate(lambda x: np.zeros(1), max_model_evaluations=10)
        with self.assertRaises(RuntimeError):
            s.validate(lambda x: np.full(len(x), np.nan), max_model_evaluations=10)

    def test_targeted_cells(self):
        s, f = linear_cells()
        r = s.validate(f, max_model_evaluations=300, seed=4, cells=[0, 3])
        self.assertEqual((r.scope, r.cells), ("cells", (0, 3)))
        self.assertTrue(set(np.unique(r.cell_ids)) <= {0, 3})
        self.assertAlmostEqual(r.diagnostics["estimated_mass"], 0.5, delta=0.02)
        self.assertFalse(r.diagnostics["rejection_cap_reached"])
        short = s.validate(f, max_model_evaluations=300, seed=4, cells=[3], max_rejection_draws=40)
        self.assertTrue(short.diagnostics["rejection_cap_reached"])
        self.assertLess(short.attempted, 300)
        with self.assertRaisesRegex(ValueError, "reached cells"):
            s.validate(f, max_model_evaluations=300, cells=[3], max_rejection_draws=1)
        with self.assertRaises(ValueError):
            s.validate(f, max_model_evaluations=10, cells=[4])

    def test_tolerance_and_dominance(self):
        s, _ = linear_cells()
        # Errors 0.5e-3 except within a chosen fraction of the input range, where they are 5e-3.
        def model_with_bad_fraction(fraction):
            return CountingModel(s, lambda x: np.where(np.abs(x[:, 0]) > 2*(1-fraction), 5e-3, 0.5e-3))
        cases = {0.01: "met", 0.15: "not_met", 0.05: "inconclusive"}
        for fraction, status in cases.items():
            r = s.validate(model_with_bad_fraction(fraction), max_model_evaluations=400, seed=6, tolerance=1e-3)
            self.assertEqual(r.tolerance["status"], status, (fraction, r.tolerance))
            k = int(np.sum(np.abs(r.predictions-r.model_values) <= 1e-3))
            low, high = r.tolerance["fraction_interval"]
            self.assertAlmostEqual(low, stats.beta.ppf(.025, k, 400-k+1))
            self.assertAlmostEqual(high, stats.beta.ppf(.975, k+1, 400-k))
            self.assertEqual(r.tolerance["successful_points_needed"] is None, status != "inconclusive")
        relative = s.validate(model_with_bad_fraction(0.01), max_model_evaluations=400, seed=6, tolerance=1e-3,
                              relative=True)
        self.assertAlmostEqual(relative.tolerance["absolute_target"], 1e-3*np.std(relative.model_values, ddof=1))
        # One large error dominates the squared error; spread errors do not.
        target = relative.points[17, 0]                  # the same seed draws the same points
        spike = s.validate(CountingModel(s, lambda x: np.where(x[:, 0] == target, 0.1, 1e-3)),
                           max_model_evaluations=400, seed=6)
        self.assertTrue(spike.rmse_dominated)
        self.assertAlmostEqual(spike.largest_error_share, 0.01/(0.01+399e-6))
        spread = s.validate(CountingModel(s, lambda x: 1e-3*np.sin(7*x[:, 0])), max_model_evaluations=400, seed=6)
        self.assertFalse(spread.rmse_dominated)

    def test_reproducibility_fit_option_and_invalid_requests(self):
        s, f = linear_cells()
        a = s.validate(f, max_model_evaluations=100, seed=9)
        b = s.validate(f, max_model_evaluations=100, seed=9, batch_size=7, threads=0)
        assert_array_equal(a.points, b.points)
        self.assertEqual(a.rmse, b.rmse)
        self.assertFalse(np.array_equal(a.points, s.validate(f, max_model_evaluations=100, seed=10).points))
        law = ss.Independent([ss.Normal(0, 1)])
        model = ss.SparrowModel('exp')
        fitted = ss.SROM.fit(law, size=6, model=model, order=3, optimizer_options={"seed": 1},
                             validation={"max_model_evaluations": 60, "seed": 2})
        self.assertIsInstance(fitted.validation, ss.ValidationReport)
        self.assertEqual(fitted.validation.attempted, 60)
        plain = ss.SROM.fit(law, size=6, model=model, order=3, optimizer_options={"seed": 1})
        self.assertIsNone(plain.validation)
        with self.assertRaisesRegex(ValueError, "max_model_evaluations"):
            ss.SROM.fit(law, size=6, model=model, order=3, validation={"seed": 2})
        for kwargs in (dict(max_model_evaluations=1), dict(tolerance=0.), dict(tolerance_level=1.),
                       dict(confidence=0.), dict(cells=[])):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                s.validate(f, **{"max_model_evaluations": 20, **kwargs})
        bare = ss.SROM.from_jets(ss.InputSROM([[0.], [1.]], [.5, .5]), [[1.], [2.]], order=0)
        with self.assertRaisesRegex(ValueError, "distribution"):
            bare.validate(f, max_model_evaluations=10)


if __name__ == "__main__":
    unittest.main()
