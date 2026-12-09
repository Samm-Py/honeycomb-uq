"""Coverage-based anchor placement: objective, defaults, spread, fixed anchors, and use in fit."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import sparrow_srom as ss
from sparrow_srom.anchors import _nearest


class CoverageAnchorTests(unittest.TestCase):
    def test_defaults_monotone_objective_and_true_law_masses(self):
        law = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        a = ss.coverage_anchors(law, 8, seed=1)
        info = a.diagnostics
        self.assertEqual((info["power"], info["fixed_anchors"], info["spread"]), (4., 1, 1.))
        assert_allclose(a.support[0], [.2, -.3])                          # the mean anchor stays fixed
        self.assertTrue(info["converged"])
        history = np.array(info["history"])
        self.assertTrue(np.all(np.diff(history) <= 1e-12*history[:-1]))   # Lloyd steps never increase the cost
        x = law.sample(400000, 3)
        cells = ss.SROM.from_jets(a, [[0.]]*8, order=0, distribution=law)        # same (standardized) metric
        shares = np.bincount(cells.assign(x).astype(int), minlength=8)/len(x)
        assert_allclose(a.probabilities, shares, atol=5e-3)               # probabilities are cell masses
        again = ss.coverage_anchors(law, 8, seed=1)
        assert_array_equal(again.support, a.support)

    def test_power_two_is_k_means_and_higher_powers_spread_out(self):
        law = ss.Independent([ss.Normal(0, 1)])
        plain = ss.coverage_anchors(law, 6, power=2, fixed=None, seed=2, n_samples=20000, tolerance=1e-14,
                                    max_iterations=2000, importance=False, cap=None)
        x = ss.output._iid_rows(law, np.random.default_rng(np.random.SeedSequence([2, 9])), 20000)
        ids = _nearest(x, plain.support)[0]
        centroids = np.array([x[ids == k].mean(axis=0) for k in range(6)])
        assert_allclose(plain.support, centroids, atol=1e-6)            # a centroidal Voronoi configuration
        reach = [np.abs(ss.coverage_anchors(law, 6, power=p, fixed=None, seed=2).support).max() for p in (2, 4, 8)]
        self.assertTrue(reach[0] < reach[1] < reach[2], reach)

    def test_importance_draws_are_weighted_back_to_the_law(self):
        # Unbounded coordinates are drawn sqrt(1 + q/d) wider and weighted by the density ratio, so power 2 still
        # gives the law's own centroids (here of the weighted draws).
        law = ss.Independent([ss.Normal(0, 1)])
        a = ss.coverage_anchors(law, 6, power=2, fixed=None, seed=2, n_samples=20000, tolerance=1e-14,
                                max_iterations=2000, cap=None)
        width = np.sqrt(3.)
        self.assertAlmostEqual(a.diagnostics["importance_widths"][0], width)
        g = np.random.default_rng(np.random.SeedSequence([2, 9])).standard_normal((20000, 1))
        x, w = width*g, np.exp(-(width**2-1)*g[:, 0]**2/2)
        ids = _nearest(x, a.support)[0]
        centroids = np.array([w[ids == k] @ x[ids == k]/w[ids == k].sum() for k in range(6)])
        assert_allclose(a.support, centroids, atol=1e-6)
        self.assertLess(a.diagnostics["effective_draws"], 20000)

    def test_importance_draws_lower_the_true_objective_in_the_tails(self):
        law = ss.Independent([ss.Normal(0, 1)])
        new = ss.coverage_anchors(law, 32, power=6, seed=4, n_samples=20000, cap=None)
        old = ss.coverage_anchors(law, 32, power=6, seed=4, n_samples=20000, importance=False, cap=None)
        grid = np.linspace(-9, 9, 100001)
        density = np.exp(-grid**2/2)/np.sqrt(2*np.pi)

        def objective(a):       # E min_k |X - a_k|^6 under the law, by quadrature
            return np.trapezoid(np.min(np.abs(grid[:, None]-a.support[:, 0])**6, axis=1)*density, grid)
        self.assertLess(objective(new), objective(old))

    def test_cap_keeps_anchors_inside_and_the_surrogate_clamps_beyond(self):
        from scipy import stats
        law = ss.Independent([ss.Lognormal.from_mean_cv(.5, .6), ss.Uniform(0., 1.)])
        a = ss.coverage_anchors(law, 16, power=6, seed=0)
        self.assertEqual(a.diagnostics["cap"], 1e-4)
        radius = a.diagnostics["cap_radius"]
        self.assertAlmostEqual(radius, stats.chi(1).isf(1e-4))            # one unbounded coordinate
        self.assertTrue(np.all(np.abs(law.normal_scores(a.support, [0])) <= radius))
        uncapped = ss.coverage_anchors(law, 16, power=6, seed=0, cap=None)
        self.assertGreater(uncapped.support[:, 0].max(), a.support[:, 0].max())
        with self.assertRaises(ValueError):
            ss.coverage_anchors(law, 8, fixed=[[30., .5]])                 # a fixed anchor beyond the cap
        # A linear response: exact inside the cap, evaluated at the nearest point on the cap beyond it.
        gradient = np.array([2., -1.])
        f = lambda x: 1+x @ gradient
        s = ss.SROM.from_jets(a, [np.r_[f(p[None])[0], gradient] for p in a.support], order=1, distribution=law)
        inside, far = law.sample(200, 1), np.array([[40., .3], [1e-7, .6]])
        inside = inside[np.abs(law.normal_scores(inside, [0]))[:, 0] < radius]
        assert_allclose(s.predict(inside), f(inside), atol=1e-12)
        clamped = far.copy()
        clamped[:, 0] = law.from_normal_scores(np.clip(law.normal_scores(far, [0]), -radius, radius), [0])[:, 0]
        assert_allclose(s.predict(far), f(clamped), atol=1e-12)
        assert_allclose(s.predict_truncations(far)[:, -1], s.predict(far))
        assert_allclose(s.prepare(far).predict(s), s.predict(far))
        with self.assertRaises(ValueError):
            ss.SROM.from_jets(a, [np.r_[0., gradient]]*16, order=1)        # clamping needs the law

    def test_clamping_is_consistent_across_statistics_paths(self):
        law = ss.Independent([ss.Lognormal.from_mean_cv(.5, .6), ss.Normal(0., 1.)])
        a = ss.coverage_anchors(law, 12, seed=2, cap=.05)                    # a wide cap, so many points clamp
        rng = np.random.default_rng(0)
        s = ss.SROM.from_jets(a, rng.standard_normal((12, 6)), order=2, distribution=law)
        full = s.sobol_indices(n_samples=1024, seed=3, lookup="full", batch_rows=300)
        column = s.sobol_indices(n_samples=1024, seed=3, lookup="column", batch_rows=300)
        assert_array_equal(column.first_order, full.first_order)           # update lookups clamp like full ones
        assert_array_equal(column.total, full.total)
        x = law.sample(20000, 5)
        self.assertGreater(np.mean(np.any(s.prepare(x).points != x, axis=1)), .02)
        stratified = s.moments(n_samples=40000, sampler="stratified", seed=1)
        iid = s.moments(n_samples=400000, seed=2)
        self.assertLess(abs(stratified.mean-iid.mean), 4*np.hypot(stratified.mean_standard_error, iid.mean_standard_error))
        with tempfile.TemporaryDirectory() as folder:
            s.save(Path(folder)/"capped.npz")
            loaded = ss.SROM.load(Path(folder)/"capped.npz")
            self.assertEqual(loaded.cap, .05)
            assert_array_equal(loaded.predict(x[:500]), s.predict(x[:500]))
            with self.assertRaises(ValueError):
                s.save(Path(folder)/"lawless.npz", include_distribution=False)

    def test_bounded_coordinates_are_drawn_as_before(self):
        box = ss.Independent([ss.Uniform(0., 1.)]*2)
        a = ss.coverage_anchors(box, 8, seed=1)
        assert_array_equal(a.support, ss.coverage_anchors(box, 8, seed=1, importance=False).support)
        self.assertIsNone(a.diagnostics["importance_widths"])
        self.assertIsNone(a.diagnostics["cap"])                            # nothing to cap
        mixed = ss.Independent([ss.Lognormal.from_mean_cv(7.1, .2), ss.Uniform(-1., 2.)])
        assert_allclose(ss.coverage_anchors(mixed, 8, seed=1).diagnostics["importance_widths"], [np.sqrt(3.), 1.])

    def test_spread_and_supports(self):
        law = ss.Independent([ss.Lognormal.from_mean_cv(7.1, .2), ss.Uniform(-1., 2.)])
        narrow = ss.coverage_anchors(law, 10, seed=3)
        wide = ss.coverage_anchors(law, 10, seed=3, spread=1.5)
        for a in (narrow, wide):
            self.assertTrue(np.all(law.contains(a.support)))
            self.assertAlmostEqual(a.probabilities.sum(), 1.)
        self.assertGreater(np.ptp(wide.support[:, 0]), np.ptp(narrow.support[:, 0]))
        x = law.sample(400000, 4)                                         # masses still under the true law
        cells = ss.SROM.from_jets(wide, [[0.]]*10, order=0, distribution=law)
        assert_allclose(wide.probabilities, np.bincount(cells.assign(x).astype(int), minlength=10)/len(x), atol=5e-3)
        single = ss.coverage_anchors(law, 1)
        assert_allclose(single.support[0], law.raw_moments([1])[:, 0])
        self.assertEqual(single.probabilities.tolist(), [1.])
        given = ss.coverage_anchors(law, 4, fixed=[[7., 0.], [6., 1.]], seed=5)
        assert_allclose(given.support[:2], [[7., 0.], [6., 1.]])

    def test_invalid_requests(self):
        law = ss.Independent([ss.Uniform(0., 1.)]*2)
        for kwargs in (dict(power=.5), dict(spread=.9), dict(n_samples=3), dict(fixed="median"),
                       dict(fixed=[[2., 2.]]), dict(fixed=[[.5, .5, .5]]), dict(fixed=np.full((5, 2), .5))):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ss.coverage_anchors(law, 4, **kwargs)

    def test_surrogates_and_fit(self):
        # Ishigami at order 3 with 12 anchors: coverage anchors gave about 0.4x the SROM optimizer's RMSE.
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        model = ss.SparrowModel("ishigami")
        x = law.sample(20000, 5)
        truth = model.jets(x, 0)[:, 0]
        rmse = lambda inp: np.sqrt(np.mean((ss.SROM.build(inp, model, order=3, distribution=law).predict(x)-truth)**2))
        self.assertLess(rmse(ss.coverage_anchors(law, 12, seed=0)), rmse(ss.optimize_input_srom(law, 12, seed=0)))
        fitted = ss.SROM.fit(law, size=12, model=model, order=3, anchors="coverage", optimizer_options={"seed": 4})
        assert_array_equal(fitted.input_srom.support, ss.coverage_anchors(law, 12, seed=4).support)
        self.assertEqual(fitted.input_srom.diagnostics["method"], "coverage")
        with self.assertRaises(ValueError):
            ss.SROM.fit(law, size=12, model=model, order=3, anchors="kmeans")
        default = ss.SROM.fit(law, size=12, model=model, order=3, optimizer_options={"seed": 4})
        assert_array_equal(default.input_srom.support, fitted.input_srom.support)   # coverage is the default
        # The coverage power follows a single fixed order (q = p+1, at least 2); explicit powers win.
        powers = {p: ss.SROM.fit(law, size=6, model=model, order=p, optimizer_options={"seed": 4}
                                 ).input_srom.diagnostics["power"] for p in (0, 1, 3, 5)}
        self.assertEqual(powers, {0: 2., 1: 2., 3: 4., 5: 6.})
        same = ss.SROM.fit(law, size=4, model=model, order=[5]*4, optimizer_options={"seed": 4})
        mixed = ss.SROM.fit(law, size=4, model=model, order=[1, 2, 3, 5], optimizer_options={"seed": 4})
        explicit = ss.SROM.fit(law, size=6, model=model, order=5, optimizer_options={"seed": 4, "power": 3.})
        staged = ss.SROM.fit(law, size=6, model=model, order=ss.StagedOrder(max_order=4, atol=1e-2),
                             optimizer_options={"seed": 4})
        self.assertEqual([s.input_srom.diagnostics["power"] for s in (same, mixed, explicit, staged)], [6., 4., 3., 4.])
        with self.assertRaisesRegex(ValueError, "max_seconds.*anchors='srom'"):
            ss.SROM.fit(law, size=12, model=model, order=3, optimizer_options={"seed": 4, "max_seconds": 5.})


if __name__ == "__main__":
    unittest.main()


class LocalityAndBudgetTests(unittest.TestCase):
    def test_anchors_along_directions_stay_in_a_bounded_support(self):
        # Projections of the box onto the line through the center along (1, 2) leave the box
        # where |x + 2y| > 2.5; anchors must still lie on the line and inside the box.
        box = ss.Independent([ss.Uniform(-1., 1.)]*2)
        line = np.array([[1.], [2.]])
        for K in (6, 12):
            a = ss.coverage_anchors(box, K, seed=1, directions=line, metric="physical", locality_warning=None)
            self.assertTrue(np.all(box.contains(a.support)))
            assert_allclose(a.support[:, 1], 2*a.support[:, 0], atol=1e-12)        # on the line
            self.assertGreater(a.diagnostics["projected_outside_fraction"], 0.)
            self.assertGreater(np.abs(a.support).max(), .4)                      # anchors still spread out
        with self.assertRaisesRegex(ValueError, "barely meets"):
            corner = ss.Independent([ss.Uniform(0., 1.), ss.Uniform(0., 1e-3)])
            ss.coverage_anchors(corner, 4, directions=np.array([[1.], [1.]]), metric="physical", fixed=None,
                                n_samples=200, locality_warning=None)

    def test_planner_recovers_effective_dimension(self):
        planar = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        b = ss.anchor_budget(planar, order=3, gain=10)
        self.assertTrue(1.5 < b.effective_dimension < 3., b.effective_dimension)
        self.assertTrue(b.feasible)
        self.assertAlmostEqual(b.target_locality, 10**(-2/4))
        self.assertLess(ss.anchor_budget(planar, order=3, gain=10).recommended_anchors,
                        ss.anchor_budget(planar, order=3, gain=100).recommended_anchors)
        self.assertGreaterEqual(ss.anchor_budget(planar, order=1, gain=10).recommended_anchors,
                                ss.anchor_budget(planar, order=5, gain=10).recommended_anchors)
        cube = ss.anchor_budget(ss.Independent([ss.Uniform(-np.pi, np.pi)]*3))
        self.assertTrue(2. < cube.effective_dimension < 4., cube.effective_dimension)
        self.assertIsNone(cube.recommended_anchors)
        iso = ss.anchor_budget(ss.Independent([ss.Normal(0, 1)]*20), order=1, gain=10)
        self.assertGreater(iso.effective_dimension, 10.)
        self.assertFalse(iso.feasible)
        self.assertIn("Reduce the dimension", iso.message)
        for kwargs in (dict(gain=10), dict(gain=10, order=1, locality=.1), dict(locality=1.), dict(counts=(4,))):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ss.anchor_budget(planar, **kwargs)

    def test_locality_and_warning(self):
        planar = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        self.assertLess(ss.coverage_anchors(planar, 8, seed=1).diagnostics["locality"], .3)
        iso = ss.Independent([ss.Normal(0, 1)]*20)
        with self.assertWarnsRegex(UserWarning, "effective dimension"):
            a = ss.coverage_anchors(iso, 8, seed=1)
        self.assertGreater(a.diagnostics["locality"], .8)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ss.coverage_anchors(iso, 8, seed=1, locality_warning=None)

    def test_anchors_along_directions(self):
        model = ss.SparrowModel("ridge_polynomial")
        iso = ss.Independent([ss.Normal(0, s) for s in np.geomspace(.5, 2, 20)])
        selection = ss.ActiveSubspace(gradient_samples=100, min_directions=2).select(
            ss.InputSROM(np.zeros((1, 20)), [1.]), iso, model)
        a = ss.coverage_anchors(iso, 8, seed=1, directions=selection)
        w = ss.surrogate.lookup_weights("standardized", iso, 20)[0]
        q = np.linalg.qr(selection.bases[0]*w[:, None])[0]
        offsets = a.support*w                                  # metric coordinates; the mean is zero
        assert_allclose(offsets-offsets @ q @ q.T, 0., atol=1e-10)      # every anchor lies in the subspace
        assert_allclose(a.support[0], 0.)                                # the mean anchor
        self.assertLess(a.diagnostics["subspace_locality"], .5)
        self.assertEqual(a.diagnostics["directions_rank"], 2)
        # Full-space cells are slabs: the nearest anchor follows from the projection alone.
        x = iso.sample(3000, 2)
        cells = ss.SROM.from_jets(a, [[0.]]*8, order=0, distribution=iso).assign(x).astype(int)
        projected = (x*w) @ q
        assert_array_equal(cells, np.argmin(((projected[:, None, :]-(offsets @ q)[None])**2).sum(-1), axis=1))
        # Along the active subspace, 8 anchors localize where full-space anchors cannot.
        truth = model.jets(x, 0)[:, 0]
        error = lambda inp: np.sqrt(np.mean((ss.SROM.build(inp, model, order=1, distribution=iso,
                                                            directions=[selection.bases[0]]*8).predict(x)-truth)**2))
        self.assertLess(error(a), .5*error(ss.coverage_anchors(iso, 8, seed=1, locality_warning=None)))
        with self.assertRaisesRegex(ValueError, "span of directions"):
            ss.coverage_anchors(iso, 4, directions=selection, fixed=np.ones((1, 20)))
        self.assertEqual(a.diagnostics["projected_outside_fraction"], 0.)   # unbounded law: nothing dropped
        per_cell = ss.LocalPCA(variance_fraction=.9, max_directions=2, geometry_samples=4096,
                               max_geometry_samples=2**16, seed=1).select(a, iso)
        if len({b.tobytes() for b in per_cell.bases}) > 1:
            with self.assertRaisesRegex(ValueError, "one common basis"):
                ss.coverage_anchors(iso, 4, directions=per_cell)


class RestartTests(unittest.TestCase):
    """Further starts on the same draws (2026-11-25): in 1-D the fixed mean anchor is a wall Lloyd never
    crosses, so the start decides how the free anchors split between its sides; a restart replaces a poor split, and
    wherever the first start is kept nothing changes."""

    law = ss.Independent([ss.Uniform(0., 1.)])

    @staticmethod
    def split(a):
        x, m = np.asarray(a.support)[1:, 0], a.support[0, 0]
        return int((x < m).sum()), int((x > m).sum())

    def test_restarts_replace_a_poor_split_and_change_nothing_else(self):
        plain = {s: ss.coverage_anchors(self.law, 16, seed=s) for s in range(12)}
        poor = [s for s, a in plain.items() if abs(np.subtract(*self.split(a))) > 1]
        kept = [s for s, a in plain.items() if abs(np.subtract(*self.split(a))) == 1]
        self.assertTrue(poor and kept)                                     # both layouts occur among 12 seeds
        s = poor[0]
        fixed_up = ss.coverage_anchors(self.law, 16, seed=s, restarts=4)
        info = fixed_up.diagnostics
        self.assertGreater(info["restart_replaced"], 0)
        self.assertEqual(abs(np.subtract(*self.split(fixed_up))), 1)      # the balanced split, 7/8 or 8/7
        self.assertLess(info["coverage"], 0.9*plain[s].diagnostics["coverage"])
        self.assertEqual(info["restart_objectives"][info["restart_replaced"]], min(info["restart_objectives"]))
        never = ss.coverage_anchors(self.law, 16, seed=s, restarts=4, restart_threshold=np.inf)
        assert_array_equal(never.support, plain[s].support)               # the first start kept: bit for bit
        assert_array_equal(never.probabilities, plain[s].probabilities)
        self.assertEqual(never.diagnostics["restart_replaced"], 0)
        for s in kept:
            again = ss.coverage_anchors(self.law, 16, seed=s, restarts=4)
            if again.diagnostics["restart_replaced"] == 0:
                assert_array_equal(again.support, plain[s].support)
                assert_array_equal(again.probabilities, plain[s].probabilities)

    def test_module_default_and_validation(self):
        from sparrow_srom import anchors
        self.assertEqual((anchors.DEFAULT_RESTARTS, anchors.DEFAULT_RESTART_THRESHOLD), (0, 0.1))
        self.assertIsNone(ss.coverage_anchors(self.law, 8, seed=0).diagnostics["restart_objectives"])
        try:
            anchors.DEFAULT_RESTARTS = 2
            self.assertEqual(len(ss.coverage_anchors(self.law, 8, seed=0).diagnostics["restart_objectives"]), 3)
        finally:
            anchors.DEFAULT_RESTARTS = 0
        for bad in ({"restarts": -1}, {"restarts": 1.5}, {"restart_threshold": -0.1}, {"restart_threshold": np.nan}):
            with self.assertRaises(ValueError):
                ss.coverage_anchors(self.law, 8, **bad)
