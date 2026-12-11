"""Cell-geometry metric: standardized by default, physical or user scales on request (UQ_DESIGN.md)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import honeycomb_uq as ss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_distributions import fin_case_2  # noqa: E402

try:
    import cupy  # noqa: F401
    cupy.cuda.runtime.getDeviceCount()
    CUDA = True
except Exception:
    CUDA = False


def linear_jets(anchors, gradient):
    """Order-1 jets of an affine response, so predictions are exact in every cell."""
    return [np.r_[a @ gradient, gradient] for a in anchors]


class MetricTests(unittest.TestCase):
    def test_stored_marginal_statistics_match_all_families_without_refreezing(self):
        from contextlib import ExitStack
        from honeycomb_uq.surrogate import lookup_weights
        from honeycomb_uq.directions import _poincare_constant
        from honeycomb_uq.distributions import MARGINALS
        law = ss.Independent([ss.Normal(2., .3), ss.Uniform(-1., 4.), ss.Lognormal(.5, .2),
                              ss.Gamma(3., 2.), ss.Exponential(1.5), ss.Beta(2., 5.),
                              ss.Triangular(-2., .1, 3.)])
        scales = np.array([m.scipy.std() for m in law.marginals])
        expected, description = lookup_weights(scales, law, law.dimension)
        description['kind'] = 'standardized'
        variance = np.array([m.scipy.var() for m in law.marginals])
        with ExitStack() as stack:
            for family in MARGINALS:
                stack.enter_context(mock.patch.object(family, 'scipy', new_callable=mock.PropertyMock,
                                                       side_effect=AssertionError('refroze a marginal')))
            weights, actual = lookup_weights('standardized', law, law.dimension)
            assert_array_equal(weights, expected)
            self.assertEqual(actual, description)
            bound, kind = _poincare_constant(law, weights)
        self.assertEqual(bound, float(np.max(variance*weights**2)))
        self.assertEqual(kind, 'indicative')

    def test_metric_setup_keeps_custom_distribution_fallbacks(self):
        from types import SimpleNamespace
        from honeycomb_uq.surrogate import lookup_weights
        from honeycomb_uq.directions import _poincare_constant
        # A third-party law need not inherit Independent or store scipy laws.
        custom = SimpleNamespace(dimension=2, marginals=(ss.Normal(2., .5), ss.Normal(-1., 3.)))
        expected, description = lookup_weights([.5, 3.], custom, 2)
        description['kind'] = 'standardized'
        actual, info = lookup_weights('standardized', custom, 2)
        assert_array_equal(actual, expected)
        self.assertEqual(info, description)
        self.assertEqual(_poincare_constant(custom, None), (9., 'rigorous'))
        moments_only = SimpleNamespace(dimension=2, raw_moments=lambda orders: np.array([[2., 4.25], [-1., 10.]]))
        assert_array_equal(lookup_weights('standardized', moments_only, 2)[0], expected)
        self.assertEqual(_poincare_constant(moments_only, None), (9., 'indicative'))

    @classmethod
    def setUpClass(cls):
        cls.law = fin_case_2()
        cls.sd = np.array([m.scipy.std() for m in cls.law.marginals])
        cls.anchors = ss.coverage_anchors(cls.law, 24, seed=3, cap=None)   # uncapped: exact everywhere
        cls.gradient = 1/cls.sd

    def surrogate(self, metric="standardized"):
        return ss.SROM.from_jets(self.anchors, linear_jets(self.anchors.support, self.gradient), order=1,
                                 distribution=self.law, metric=metric)

    def test_weights_and_equal_scale_laws(self):
        weights, info = ss.surrogate.lookup_weights("standardized", self.law, 7)
        assert_allclose(weights, np.exp(np.mean(np.log(self.sd)))/self.sd)
        self.assertEqual(info["kind"], "standardized")
        for law in (ss.Independent([ss.Uniform(-np.pi, np.pi)]*3), ss.MultivariateNormal(np.zeros(4), .05**2*np.eye(4))):
            self.assertIsNone(ss.surrogate.lookup_weights("standardized", law, law.dimension)[0])
        self.assertIsNone(ss.surrogate.lookup_weights("standardized", None, 3)[0])
        assert_allclose(ss.surrogate.lookup_weights([1., 2., 4.], None, 3)[0], [2., 1., .5])
        for bad in ("whitened", [1., -1., 1.], [1., 2.]):
            with self.subTest(metric=bad), self.assertRaises(ValueError):
                ss.surrogate.lookup_weights(bad, None, 3)
        # Equal scales take the unweighted path: identical cells and predictions to "physical".
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        inp = ss.coverage_anchors(law, 10, seed=1)
        jets = linear_jets(inp.support, np.array([1., -2., .5]))
        a = ss.SROM.from_jets(inp, jets, order=1, distribution=law)
        b = ss.SROM.from_jets(inp, jets, order=1, distribution=law, metric="physical")
        x = law.sample(5000, 2)
        assert_array_equal(a.assign(x), b.assign(x))
        assert_array_equal(a.predict(x), b.predict(x))
        self.assertEqual(a._geometry_key, b._geometry_key)

    def test_standardized_cells_resolve_every_input(self):
        x = self.law.sample(100000, 4)
        z = x/self.sd
        within = {}
        for metric in ("standardized", "physical"):
            s = self.surrogate(metric)
            ids = s.assign(x).astype(int)
            within[metric] = np.array([np.mean([np.var(x[ids == k, j]) for k in np.unique(ids)])/self.sd[j]**2
                                       for j in range(7)])
        # Physically, rho dominates and the small-unit inputs stay unresolved (within-cell variance ~1).
        self.assertGreater(within["physical"][[0, 3, 4, 6]].min(), .95)
        self.assertLess(within["standardized"].max(), .9)
        # Assignment is the weighted nearest anchor, and Taylor terms use physical offsets.
        s = self.surrogate()
        w = s._lookup_weights
        ids = s.assign(x[:3000]).astype(int)
        brute = np.argmin(((x[:3000, None, :]-self.anchors.support[None])*w)**2 @ np.ones(7), axis=1)
        assert_array_equal(ids, brute)
        assert_allclose(s.predict(x[:3000]), x[:3000] @ self.gradient, rtol=1e-12, atol=1e-9)
        self.assertEqual(s.lookup_metric["kind"], "standardized")
        self.assertEqual(s.construction_diagnostics["lookup_metric"]["kind"], "standardized")
        user = self.surrogate(metric=self.sd)            # user scales equal to the standard deviations
        assert_array_equal(user.assign(x[:3000]), ids)

    def test_every_path_uses_the_metric(self):
        s = self.surrogate()
        x = self.law.sample(4000, 5)
        ids = s.assign(x)
        assert_array_equal(s.prepare(x).cell_ids, ids)
        values, cells = s.predict(x, return_cells=True)
        assert_array_equal(cells, ids)
        truncations, cells = s.predict_truncations(x, return_cells=True)
        assert_array_equal(cells, ids)
        # Sobol update lookups reproduce full lookup bit for bit under the weighted metric.
        full = s.sobol_indices(n_samples=1024, seed=3, lookup="full", batch_rows=300)
        column = s.sobol_indices(n_samples=1024, seed=3, lookup="column", batch_rows=300)
        assert_array_equal(column.first_order, full.first_order)
        assert_array_equal(column.total, full.total)
        # Refinement keeps the metric; samplers share the surrogate's geometry key.
        refined = s.refine(orders={0: 0}, jets=None)
        assert_array_equal(refined._lookup_weights, s._lookup_weights)
        assert_array_equal(refined.assign(x), ids)
        sampler = ss.cell_sampler(s, "iid", seed=1)
        self.assertEqual(sampler._geometry_key, s._geometry_key)

    def test_persistence_and_format_one_files(self):
        s = self.surrogate()
        path = Path(tempfile.mkdtemp())/"fin.srom"
        s.save(path)
        loaded = ss.SROM.load(path)
        x = self.law.sample(2000, 6)
        assert_array_equal(loaded._lookup_weights, s._lookup_weights)
        assert_array_equal(loaded.assign(x), s.assign(x))
        assert_array_equal(loaded.predict(x), s.predict(x))
        # A format-1 file (written before the metric existed) loads with physical cells, as it was built.
        physical = self.surrogate("physical")
        from honeycomb_uq import persistence
        with mock.patch.object(persistence, "FORMAT_VERSION", 1):
            physical.save(path)
        old = ss.SROM.load(path)
        self.assertIsNone(old._lookup_weights)
        assert_array_equal(old.assign(x), physical.assign(x))

    @unittest.skipUnless(CUDA, "CuPy/CUDA device unavailable")
    def test_cuda_assignment_uses_the_metric(self):
        s = self.surrogate()
        x = self.law.sample(4000, 7)
        gpu = s.to_gpu()
        points = gpu.prepare(x)
        assert_array_equal(cupy.asnumpy(points.cell_ids), s.assign(x))
        assert_allclose(cupy.asnumpy(gpu.predict(points)), s.predict(x), rtol=1e-12, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
