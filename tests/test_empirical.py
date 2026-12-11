"""The Empirical distribution (2026-11-24): the points are the law, and every average over it is an exact
average over them."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import honeycomb_uq as ss
from honeycomb_uq.sampling import cell_sampler
from honeycomb_uq.sensitivity import dependence_scheme
from honeycomb_uq.surrogate import lookup_weights


def two_modes(n, seed=0):
    rng = np.random.default_rng(seed)
    first = rng.random(n) < 0.6
    a = rng.multivariate_normal([-1.6, -0.6], [[0.55, 0.25], [0.25, 0.45]], n)
    b = rng.multivariate_normal([1.5, 1.1], [[0.30, -0.12], [-0.12, 0.60]], n)
    return np.where(first[:, None], a, b)


class EmpiricalLaw(unittest.TestCase):
    def setUp(self):
        self.x = two_modes(3000)
        self.law = ss.Empirical(self.x)

    def test_statistics_are_those_of_the_points(self):
        law, x = self.law, self.x
        self.assertEqual((law.size, law.dimension), x.shape)
        assert_allclose(law.mean, x.mean(axis=0), rtol=1e-14)
        assert_allclose(law.covariance, np.cov(x.T, bias=True), rtol=1e-12)
        assert_allclose(law.raw_moments([1, 2, 3]), np.array([[np.mean(c**q) for q in (1, 2, 3)] for c in x.T]),
                        rtol=1e-12)
        assert_allclose(law.absolute_moments([1, 3]), np.array([[np.mean(np.abs(c)**q) for q in (1, 3)]
                                                                for c in x.T]), rtol=1e-12)
        assert_allclose(law.cross_moments(), x.T @ x/len(x), rtol=1e-12)
        assert_array_equal(law.bounds, np.c_[x.min(axis=0), x.max(axis=0)])
        self.assertFalse(law.unbounded.any())
        self.assertTrue(law.contains(x).all())
        self.assertFalse(law.contains(x.max(axis=0)+1.))
        grid = np.array([[-1., 0., 1.], [0., .5, 2.]])
        assert_allclose(law.cdf(grid), [[np.mean(x[:, a] <= g) for g in row] for a, row in enumerate(grid)])
        assert_allclose(law.quantiles([.1, .5, .9]), np.quantile(x, [.1, .5, .9], axis=0, method="inverted_cdf").T)

    def test_points_are_copied_and_read_only(self):
        x = self.x.copy()
        law = ss.Empirical(x)
        x[0, 0] = 99.
        self.assertNotEqual(law.points[0, 0], 99.)
        with self.assertRaises(ValueError):
            law.points[0, 0] = 1.

    def test_sample_resamples_the_points(self):
        draws = self.law.sample(500, 3)
        self.assertEqual(draws.shape, (500, 2))
        rows = {tuple(r) for r in self.x}
        self.assertTrue(all(tuple(r) in rows for r in draws))
        assert_array_equal(self.law.sample(50, 4), self.law.sample(50, 4))
        one = ss.Empirical(np.linspace(0., 1., 11))                   # a 1-D array is one input
        self.assertEqual(one.dimension, 1)

    def test_bad_points_are_refused(self):
        for bad in (np.ones((1, 2)), np.array([[0., np.nan], [1., 2.]]), np.c_[np.arange(5.), np.ones(5)],
                    np.zeros((3, 0))):
            with self.assertRaises(ValueError):
                ss.Empirical(bad)

    def test_refusals_name_the_way_out(self):
        law = self.law
        for call in (lambda: law.transform_uniform(np.full((2, 2), .5)), lambda: law.normal_scores(self.x[:2]),
                     lambda: law.from_normal_scores(np.zeros((2, 2)))):
            with self.assertRaisesRegex(ValueError, "Empirical distribution"):
                call()
        with self.assertRaisesRegex(ValueError, "Empirical"):
            dependence_scheme(law)


class EmpiricalWorkflow(unittest.TestCase):
    """Placement, the surrogate's statistics and save/load on an Empirical law."""

    @classmethod
    def setUpClass(cls):
        cls.x = two_modes(20000, seed=1)
        cls.law = ss.Empirical(cls.x)
        cls.inp = ss.coverage_anchors(cls.law, 12, seed=0, n_samples=5000)   # N > n_samples: a subset places
        cls.srom = ss.SROM.build(cls.inp, ss.SparrowModel('polynomial'), order=3, distribution=cls.law)

    def test_placement_has_no_cap_and_exact_probabilities(self):
        inp = self.inp
        self.assertIsNone(inp.diagnostics["cap"])
        w = lookup_weights("standardized", self.law, 2)[0]
        w = np.ones(2) if w is None else w
        nearest = self.x[np.argmin((((self.x-self.law.mean)*w)**2).sum(axis=1))]
        assert_array_equal(inp.support[0], nearest)               # the fixed anchor: the data point nearest the mean
        own = np.argmin((((self.x[:, None, :]-inp.support[None, :, :])*w)**2).sum(axis=2), axis=1)
        assert_allclose(inp.probabilities, np.bincount(own, minlength=12)/len(self.x), rtol=0, atol=1e-15)
        self.assertTrue(self.law.contains(inp.support).all())
        with self.assertRaises(ValueError):
            ss.coverage_anchors(ss.Empirical(self.x[:8]), 9, seed=0)                 # more anchors than points

    def test_the_fixed_anchor_is_a_data_point(self):
        """Decision 6: on a ring the mean is no input the data produce; the default fixes the data point nearest
        it (the medoid under squared distances), 'mean' still means the mean, and 'medoid' needs data."""
        t = np.random.default_rng(3).uniform(0, 2*np.pi, 4000)
        ring = np.c_[np.cos(t), np.sin(t)]*np.random.default_rng(4).normal(1, .05, 4000)[:, None]
        law = ss.Empirical(ring)
        w = lookup_weights("standardized", law, 2)[0]
        w = np.ones(2) if w is None else w
        medoid = ring[np.argmin((((ring-law.mean)*w)**2).sum(axis=1))]
        self.assertGreater(np.linalg.norm(medoid-law.mean), .5)                  # far from the ring's mean
        for fixed in ("auto", "medoid"):
            assert_array_equal(ss.coverage_anchors(law, 6, seed=0, fixed=fixed).support[0], medoid)
        assert_allclose(ss.coverage_anchors(law, 6, seed=0, fixed="mean").support[0], law.mean, rtol=0, atol=1e-12)
        normal = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        assert_allclose(ss.coverage_anchors(normal, 6, seed=0).support[0], [.2, -.3], rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "fixed='mean'"):
            ss.coverage_anchors(normal, 6, seed=0, fixed="medoid")
        with self.assertRaises(ValueError):
            ss.coverage_anchors(law, 6, seed=0, fixed="centre")

    def test_statistics_are_exact_averages_over_the_points(self):
        y = self.srom.predict(self.x)
        m = self.srom.moments()
        self.assertEqual((m.n_samples, m.sampler), (len(self.x), "points"))
        assert_allclose(m.mean, y.mean(), rtol=1e-12)
        assert_allclose(m.variance, y.var(), rtol=1e-10)
        assert_allclose(m.mean_standard_error, y.std(ddof=1)/np.sqrt(len(y)), rtol=1e-10)
        self.assertEqual(self.srom.moments(n_samples=10, seed=3).mean, m.mean)      # n_samples and seed unused
        out = self.srom.output_distribution(thresholds=[0.])
        self.assertEqual((out.n_samples, out.sampler), (len(self.x), "points"))
        assert_allclose(out.mean, y.mean(), rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "Empirical"):
            self.srom.output_distribution(n_samples=1024, sampler="rqmc")
        with self.assertRaisesRegex(ValueError, "Empirical"):
            self.srom.moments(sampler="stratified")
        with self.assertRaisesRegex(ValueError, "Empirical"):
            cell_sampler(self.srom, "stratified")

    def test_round_trip_keeps_the_points(self):
        path = Path(tempfile.mkdtemp())/"empirical.srom"
        self.srom.save(path)
        loaded = ss.SROM.load(path)
        self.assertIsInstance(loaded.distribution, ss.Empirical)
        assert_array_equal(loaded.distribution.points, self.x)
        assert_array_equal(loaded.predict(self.x[:500]), self.srom.predict(self.x[:500]))
        self.assertEqual(loaded.moments().mean, self.srom.moments().mean)


if __name__ == "__main__":
    unittest.main()


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"benchmarks"), str(ROOT/"benchmarks"/"vlse")]
try:
    from common import method as M
    from vlse import SECTION4
    SpringMass, spring_mass_law = SECTION4["spring-mass"]
    SpringMass(threads=1)
except Exception:                                    # the compiled benchmark models are not built in this environment
    SpringMass = None


@unittest.skipIf(SpringMass is None, "the compiled benchmark models (benchmarks/vlse) are not built here")
class ExpansionPoint(unittest.TestCase):
    """Decision 6 in the workflow (method.go_no_go): the pilot expands the model at the fixed anchor, which for data
    is the point nearest the mean, never at the mean itself (the bug the empirical battery caught, 2026-11-24)."""

    def test_the_pilot_expands_at_its_own_anchor(self):
        model, law = SpringMass(threads=1), spring_mass_law()
        draws = law.sample(20_000, 3)
        z = (draws-draws.mean(axis=0))/draws.std(axis=0)
        data = ss.Empirical(draws[np.linalg.norm(z, axis=1) > 1.])               # a hole where the mean is
        for distribution in (law, data):
            with self.subTest(law=type(distribution).__name__):
                problem = M.Problem(model=model, law=distribution, eps=1., costs=M.measured_costs(law.dimension, 6),
                                    d_eff=2., P=6, B=16, budget=256, seed=0)
                gng = M.go_no_go(problem, M.law_draws(distribution, 20_000, 7))
                centre = gng["anchors"][gng["k_mean"]]
                assert_allclose(gng["jet"][0], M.values(model, centre[None, :])[0], rtol=1e-12)
                if distribution is data:
                    self.assertTrue((data.points == centre).all(axis=1).any())      # a data point, not the mean
                    self.assertGreater(np.linalg.norm((centre-data.mean)/draws.std(axis=0)), .5)
                else:
                    assert_array_equal(centre, np.asarray(law.raw_moments([1]))[:, 0])   # parametric: the mean
