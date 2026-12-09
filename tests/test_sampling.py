"""Joint log densities and cell samplers (stratified defensive importance sampling, IID)."""
import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats
import sparrow_srom as ss
from sparrow_srom.sampling import CellStratifiedSampler, IIDSampler


def nearest(anchors):
    anchors = np.asarray(anchors, dtype=float)
    return lambda x: np.argmin(((x[:, None, :]-anchors[None])**2).sum(-1), axis=1)


ANCHORS_1D = np.array([[-2.5], [-0.5], [0.3], [1.0], [3.2]])
EDGES = np.r_[-np.inf, (ANCHORS_1D[1:, 0]+ANCHORS_1D[:-1, 0])/2, np.inf]
EXACT_MASS = np.diff(stats.norm.cdf(EDGES))


class LogDensityTests(unittest.TestCase):
    def test_independent_product(self):
        law = ss.Independent([ss.Uniform(-1, 2), ss.Normal(3, 2)])
        x = np.array([[0., 3.], [1.5, -1.], [3., 3.]])
        expected = stats.uniform(-1, 3).logpdf(x[:, 0]) + stats.norm(3, 2).logpdf(x[:, 1])
        assert_allclose(law.logpdf(x), expected)
        self.assertEqual(law.logpdf(x[2]), -np.inf)
        self.assertEqual(law.logpdf(np.zeros((4, 5, 2))).shape, (4, 5))
        with self.assertRaises(ValueError):
            law.logpdf([[np.nan, 0.]])
        with self.assertRaises(ValueError):
            law.logpdf([[0., 0., 0.]])

    def test_correlated_gaussian_uses_joint_density(self):
        mean, cov = np.array([.7, -.4]), np.array([[1., .6], [.6, 2.]])
        law = ss.MultivariateNormal(mean, cov)
        x = np.random.default_rng(1).normal(size=(50, 2))
        assert_allclose(law.logpdf(x), stats.multivariate_normal(mean, cov).logpdf(x), rtol=0, atol=1e-12)
        product = ss.Independent(law.marginals).logpdf(x)
        self.assertGreater(np.max(np.abs(law.logpdf(x)-product)), 0.1)


class StratifiedSamplerTests(unittest.TestCase):
    def test_nearest_other_gaps_across_blocks_and_large_offsets(self):
        from sparrow_srom.sampling import _nearest_other_distances
        rng = np.random.default_rng(91)
        # Include partial blocks, metric scaling and offsets where the
        # squared-norm identity would lose small inter-anchor distances.
        for n, d, offset in ((2, 1, 0.), (64, 3, 0.), (65, 7, 1e12), (129, 120, 0.)):
            with self.subTest(anchors=n, dimension=d):
                anchors = (offset+rng.normal(size=(n, d)))*np.geomspace(.2, 5., d)
                # Independent per-anchor reference, avoiding a K*K*D tensor.
                expected = [min(np.linalg.norm(row-other) for j, other in enumerate(anchors) if i != j)
                            for i, row in enumerate(anchors)]
                assert_allclose(_nearest_other_distances(anchors), expected, rtol=2e-15, atol=0)

    def test_weighted_proposals_match_previous_spacing_and_draws(self):
        from sparrow_srom import sampling
        rng = np.random.default_rng(32)
        law = ss.MultivariateNormal([0., 0., 0.], np.diag([.04, 1., 25.]))
        anchors = rng.normal(size=(65, 3))*[.2, 1., 5.]
        surrogate = ss.SROM.from_jets(ss.InputSROM(anchors, np.full(65, 1/65)),
                                      np.ones((65, 1)), order=0, distribution=law)
        def previous_gaps(points):
            gaps = np.sqrt(((points[:, None, :]-points[None, :, :])**2).sum(-1))
            np.fill_diagonal(gaps, np.inf)
            return gaps.min(axis=1)
        current = ss.cell_sampler(surrogate, 'stratified', seed=17)
        with patch.object(sampling, '_nearest_other_distances', previous_gaps):
            previous = ss.cell_sampler(surrogate, 'stratified', seed=17)
        assert_allclose(current.sigma, previous.sigma, rtol=2e-15, atol=0)
        current.grow([0, 63, 64], 2000)
        previous.grow([0, 63, 64], 2000)
        for k in (0, 63, 64):
            assert_allclose(current.points(k), previous.points(k), rtol=2e-14, atol=1e-14)
            assert_allclose(current.weights(k), previous.weights(k), rtol=2e-14, atol=1e-14)
            self.assertEqual(current.draws(k), previous.draws(k))

    def test_cell_masses_are_unbiased_with_bounded_weights(self):
        law = ss.Independent([ss.Normal(0, 1)])
        s = CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), defensive_fraction=0.2, seed=3)
        s.grow(range(5), 20000)
        for k in range(5):
            mass, se = s.mass(k)
            self.assertLess(abs(mass-EXACT_MASS[k]), 4*se)
            self.assertLessEqual(s.weights(k).max(), 1/0.2)
            self.assertEqual(s.draws(k), 20000)
            self.assertTrue(np.all(nearest(ANCHORS_1D)(s.points(k)) == k))
        d = s.diagnostics()
        self.assertLess(abs(d["mass_sum_minus_one"]), 4*d["mass_sum_standard_error"])
        self.assertEqual(d["total_draws"], 5*20000)

    def test_rare_cells_get_draws(self):
        law = ss.Independent([ss.Normal(0, 1)])
        s = CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), seed=1)
        s.grow([4], 2000)                     # mass about 0.018
        i = IIDSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), seed=1)
        i.grow(None, 2000)
        # Same draw count: about 6x the effective sample size and 2.5x smaller standard error.
        self.assertGreater(s.ess(4), 4*i.ess(4))
        self.assertLess(s.mass(4)[1], 0.5*i.mass(4)[1])

    def test_streams_are_per_cell_and_reproducible(self):
        law = ss.Independent([ss.Normal(0, 1)])
        a = CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), seed=7)
        b = CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), seed=7)
        a.grow([0], 500)
        b.grow([2], 900)
        b.grow([0], 500)
        assert_array_equal(a.points(0), b.points(0))
        assert_array_equal(a.weights(0), b.weights(0))
        c = CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), seed=8)
        c.grow([0], 500)
        self.assertFalse(np.array_equal(a.points(0), c.points(0)))

    def test_correlated_cross_moment(self):
        mean, cov = np.array([.3, -.2]), np.array([[1., .7], [.7, 1.5]])
        law = ss.MultivariateNormal(mean, cov)
        anchors = np.array([[0., 0.], [1.2, .8], [-1., -1.4], [.5, -1.], [-.8, 1.]])
        s = CellStratifiedSampler(law, anchors, nearest(anchors), seed=4)
        s.grow(range(5), 20000)
        parts = [s.estimate(k, s.points(k)[:, 0]*s.points(k)[:, 1]) for k in range(5)]
        estimate = sum(p[0] for p in parts)
        se = np.sqrt(sum(p[1]**2 for p in parts))
        self.assertLess(abs(estimate-(cov[0, 1]+mean[0]*mean[1])), 4*se)

    def test_bounded_product_law_with_truncated_proposals(self):
        law = ss.Independent([ss.Uniform(-1, 2), ss.Normal(0, 1)])
        anchors = np.array([[-.8, 0.], [1.9, .5], [.5, -1.]])
        s = CellStratifiedSampler(law, anchors, nearest(anchors), seed=2)
        s.grow(range(3), 20000)
        reference = nearest(anchors)(law.sample(400000, 9))
        for k in range(3):
            mass, se = s.mass(k)
            self.assertLess(abs(mass-np.mean(reference == k)), 4*np.hypot(se, 0.001))
            self.assertTrue(np.all(law.contains(s.points(k))))

    def test_single_cell_and_estimator_arithmetic(self):
        law = ss.Independent([ss.Normal(0, 1)])
        s = CellStratifiedSampler(law, [[0.]], nearest([[0.]]), seed=0)
        s.grow([0], 1000)
        assert_array_equal(s.weights(0), 1.0)    # one cell covers the support: rho itself
        values = s.points(0)[:, 0]**2
        mean, se = s.estimate(0, values)
        self.assertAlmostEqual(mean, values.mean())
        self.assertAlmostEqual(se, values.std(ddof=1)/np.sqrt(1000))
        empty = CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D))
        self.assertEqual(empty.mass(0)[1], np.inf)
        with self.assertRaises(ValueError):
            CellStratifiedSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), defensive_fraction=0)


class IIDSamplerTests(unittest.TestCase):
    def test_shared_sample(self):
        law = ss.Independent([ss.Normal(0, 1)])
        s = IIDSampler(law, ANCHORS_1D, nearest(ANCHORS_1D), seed=5)
        s.grow(None, 50000)
        self.assertEqual(sum(len(s.points(k)) for k in range(5)), 50000)
        for k in range(5):
            self.assertEqual(s.draws(k), 50000)
            self.assertEqual(s.ess(k), len(s.points(k)))
            mass, se = s.mass(k)
            self.assertLess(abs(mass-EXACT_MASS[k]), 4*se)


class SurrogateSamplerTests(unittest.TestCase):
    def test_uses_surrogate_lookup_and_truncations(self):
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        inp = ss.InputSROM([[-1., .2, .3], [.5, -.4, .1], [1.2, .8, -.6]], [1/3]*3)
        s = ss.SROM.build(inp, ss.SparrowModel('ishigami'), order=[1, 4, 2], distribution=law)
        sampler = ss.cell_sampler(s, "stratified", seed=1)
        sampler.grow(range(3), 300)
        for k in range(3):
            truncations, cells = s.predict_truncations(sampler.points(k), return_cells=True)
            assert_array_equal(cells, k)
            for p in range(5):
                direct = ss.SROM.build(inp, ss.SparrowModel('ishigami'), order=[min(p, 1), min(p, 4), min(p, 2)])
                assert_array_equal(truncations[:, p], direct.predict(sampler.points(k)))
        with self.assertRaises(ValueError):
            ss.cell_sampler(s, "sobol")


if __name__ == "__main__":
    unittest.main()
