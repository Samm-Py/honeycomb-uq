"""Assignment semantics, cache lifetime, threading and sampler reuse."""
import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import honeycomb_uq as ss
from honeycomb_uq import _core


def exact_ids(x, anchors):
    # Same arithmetic ordering as the legacy C++ reference, independently coded.
    distances = np.zeros((len(x), len(anchors)), dtype=np.longdouble)
    for a in range(x.shape[1]):
        dx = x[:, a, None].astype(np.longdouble)-anchors[None, :, a].astype(np.longdouble)
        distances += dx*dx
    return np.argmin(distances, axis=1)


class PreparedTests(unittest.TestCase):
    def setUp(self):
        self.input = ss.InputSROM([[-1., 0.], [1., 0.], [0., 2.]], [.3, .3, .4])
        self.s = ss.SROM.build(self.input, ss.SparrowModel('polynomial'), order=2)
        self.x = np.random.default_rng(18).normal(size=(2049, 2))

    def test_filtered_assignment_matches_long_double(self):
        rng = np.random.default_rng(35)
        for d in (1, 3, 20, 120):
            for scale, offset in ((1., 0.), (1e-300, 0.), (1e200, 0.), (1e135, 1e150)):
                anchors = rng.normal(size=(17, d))*scale+offset
                anchors = np.unique(anchors, axis=0)
                x = rng.normal(size=(257, d))*scale+offset
                s = ss.SROM.from_jets(ss.InputSROM(anchors, np.ones(len(anchors))/len(anchors)),
                                      np.zeros((len(anchors), 1)), order=0)
                assert_array_equal(s.assign(x, threads=4), exact_ids(x, anchors))
        a = np.array([[-1., 0.], [1., 0.]])
        s = ss.SROM.from_jets(ss.InputSROM(a, [.5, .5]), [[1], [2]], order=0)
        x = np.array([[0., 0.], [np.nextafter(0., 1.), 0.], [1e-16, 1e8], [-1e-16, 1e8]])
        assert_array_equal(s.assign(x), exact_ids(x, a))
        self.assertEqual(s.assign([[0, 0]])[0], 0)

    def test_prepare_copies_and_reuses_without_lookup(self):
        x = self.x.copy()
        prepared = self.s.prepare(x, threads=4)
        expected = self.s.predict(x)
        x[:] = 999
        with self.assertRaises(ValueError): prepared.points.setflags(write=True)
        with self.assertRaises(ValueError): prepared.cell_ids.setflags(write=True)
        with patch.object(_core, 'assign_into', side_effect=AssertionError('lookup repeated')), \
             patch.object(_core, 'predict_into', side_effect=AssertionError('fused path used')):
            assert_array_equal(self.s.predict(prepared, threads=4), expected)
            output = np.empty(len(x))
            self.s.predict_into(prepared, output, threads=0)
            assert_array_equal(output, expected)
        assert_array_equal(self.s.predict_truncations(prepared, threads=4), self.s.predict_truncations(self.x))
        self.assertIs(self.s.predict(prepared, return_cells=True)[1], prepared.cell_ids)

    def test_reuse_across_orders_coefficients_bases_and_geometry_guard(self):
        p = self.s.prepare(self.x)
        model = ss.SparrowModel('polynomial')
        for orders, bases in (([0, 1, 2], None), ([2, 1, 3], np.array([[2., 1.], [.4, 3.]]))):
            s = ss.SROM.build(self.input, model, order=orders, directions=bases)
            assert_array_equal(s.predict(p), s.predict(self.x))
            assert_array_equal(s.predict_truncations(p), s.predict_truncations(self.x))
        refined = self.s.refine(orders={0: 3}, model=model)
        assert_array_equal(refined.predict(p), refined.predict(self.x))
        for anchors in (self.input.support[::-1], self.input.support+.01,
                        np.r_[self.input.support, [[5., 5.]]]):
            s = ss.SROM.from_jets(ss.InputSROM(anchors, np.ones(len(anchors))/len(anchors)),
                                 np.zeros((len(anchors), 1)), order=0)
            with self.assertRaisesRegex(ValueError, 'ordered anchors'): s.predict(p)

    def test_parallel_outputs_errors_and_buffer_validation(self):
        base, ids = self.s.predict(self.x, return_cells=True)
        for threads in (0, 1, 2, 4):
            out, found = self.s.predict(self.x, threads=threads, return_cells=True)
            assert_array_equal(out, base); assert_array_equal(found, ids)
            distances = np.empty(len(out))
            self.s.predict_into(self.x, out, squared_distances=distances, threads=threads)
            reference = np.zeros(len(out), dtype=np.longdouble)
            for a in range(2):
                dx = self.x[:, a].astype(np.longdouble)-self.input.support[ids, a].astype(np.longdouble)
                reference += dx*dx
            assert_array_equal(distances, reference.astype(float))
        x = self.x.copy(); x[1500, 0] = np.nan
        with self.assertRaises(ValueError): self.s.predict(x, threads=4)
        explosive = ss.SROM.from_jets(ss.InputSROM([[0.]], [1]), [[0., 1e308]], order=1)
        with self.assertRaises(FloatingPointError): explosive.predict(np.full((2048, 1), 2.), threads=4)
        for bad in (-1, True, 1.5, 1025):
            with self.assertRaises(ValueError): self.s.prepare(self.x, threads=bad)
        work, output = self.s.make_scratch(), np.empty(len(self.x))
        bad_ids = np.full(len(output), 1000, dtype=np.uintp)
        with self.assertRaises(ValueError):
            _core.predict_assigned_into(self.s._atlas, self.x, output, work, bad_ids, None, 4)
        with self.assertRaises(ValueError):
            _core.assign_into(self.s._atlas, self.x, self.x.ravel().view(np.uintp)[:len(self.x)])
        with self.assertRaises(ValueError):
            _core.predict_assigned_into(self.s._atlas, self.x, output, work, output.view(np.uintp))

    def test_empty_and_declared_support_and_prepared_moments(self):
        p = self.s.prepare(np.empty((0, 2)))
        self.assertEqual(self.s.predict(p).shape, (0,))
        self.assertEqual(self.s.predict_truncations(p).shape, (0, 3))
        with self.assertRaises(ValueError): p.moments(self.s)
        p = self.s.prepare(self.x)
        values = self.s.predict(self.x)
        moments = p.moments(self.s, orders=(0, 1, 2, 3), threads=4)
        self.assertAlmostEqual(moments.mean, values.mean())
        self.assertAlmostEqual(moments.variance, values.var())
        for q in (0, 1, 2, 3): self.assertAlmostEqual(moments.raw_moments[q], np.mean(values**q))
        assert_array_equal(moments.cell_counts, np.bincount(p.cell_ids.astype(int), minlength=3))
        limited = ss.SROM.build(self.input, ss.SparrowModel('polynomial'), order=2,
                               distribution=ss.Independent([ss.Uniform(-2, 2), ss.Uniform(-2, 2)]))
        with self.assertRaisesRegex(ValueError, 'support'): limited.predict(p)
        with self.assertRaisesRegex(ValueError, 'support'): limited.prepare([[3., 0.]])

    def test_sampler_assignment_does_not_evaluate_and_moments_use_known_cells(self):
        law = ss.MultivariateNormal([0., 0.], np.eye(2))
        s = ss.SROM.build(self.input, ss.SparrowModel('polynomial'), order=2, distribution=law)
        with patch.object(s, 'predict', side_effect=AssertionError('fused lookup repeated')), \
             patch.object(s, 'predict_truncations', side_effect=AssertionError('fused lookup repeated')):
            sampler = ss.cell_sampler(s, 'iid', seed=3, threads=2)
            sampler.grow(None, 1024)
            self.assertEqual(sum(len(sampler.points(k)) for k in range(3)), 1024)
            result = s.moments(sampler='stratified', n_samples=300, pilot_samples=96, threads=2)
            self.assertTrue(np.isfinite(result.mean))


if __name__ == '__main__': unittest.main()
