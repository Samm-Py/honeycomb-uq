"""Optional real-device tests; set SROM_REQUIRE_CUDA=1 to forbid skips."""
import os
import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import honeycomb_uq as ss


def available():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('no CUDA devices')
        return True
    except Exception:
        if os.environ.get('SROM_REQUIRE_CUDA') == '1':
            raise
        return False


@unittest.skipUnless(available(), 'CuPy/CUDA device unavailable')
class CudaTests(unittest.TestCase):
    def setUp(self):
        import cupy as cp
        self.cp = cp
        self.inp = ss.InputSROM([[-1., 0.], [1., 0.], [0., 2.]], [.3, .3, .4])
        self.x = np.random.default_rng(122).normal(size=(1041, 2))

    def test_full_directional_ragged_and_tiled_workspace(self):
        for order, basis in ((0, None), (3, None), ([0, 1, 3], None),
                             ([0, 1, 3], [np.ones((2, 1)), np.eye(2), np.array([[2.], [1.]])]),
                             (3, np.array([[2., .3], [.5, 1.]]))):
            with self.subTest(order=order, basis=basis):
                s = ss.SROM.build(self.inp, ss.SparrowModel('polynomial'), order=order, directions=basis)
                gpu = s.to_gpu()
                p = gpu.prepare(self.x)
                assert_array_equal(p.cell_ids.get(), s.assign(self.x))
                budget = 8*int(max(s.coefficient_counts))*17  # many partial batches
                assert_allclose(gpu.predict(p, max_workspace_bytes=budget).get(), s.predict(self.x), rtol=1e-13, atol=2e-13)
                assert_allclose(gpu.predict_truncations(p, max_workspace_bytes=budget).get(),
                                s.predict_truncations(self.x), rtol=1e-13, atol=2e-13)
                with self.assertRaises(ValueError): gpu.predict(p, max_workspace_bytes=1)
                empty = gpu.prepare(np.empty((0, 2)))
                self.assertEqual(gpu.predict(empty).shape, (0,))

    def test_boundary_extreme_scale_and_high_dimension_assignments(self):
        rng = np.random.default_rng(222)
        for scale in (1., 1e-300, 1e200):
            anchors = rng.normal(size=(259, 120))*scale
            x = rng.normal(size=(129, 120))*scale
            s = ss.SROM.from_jets(ss.InputSROM(anchors, np.ones(259)/259), np.zeros((259, 1)), order=0)
            gpu = s.to_gpu(); p = gpu.prepare(x)
            assert_array_equal(p.cell_ids.get(), s.assign(x))
            assert_array_equal(gpu.predict(p).get(), np.zeros(len(x)))
            if scale != 1.: self.assertEqual(p.assignment_fallback_count, len(x))
        s = ss.SROM.from_jets(ss.InputSROM([[-1.], [1.]], [.5, .5]), [[3], [7]], order=0)
        x = np.array([[0.], [1e-17], [-1e-17], [np.nextafter(0., 1.)]])
        gpu = s.to_gpu(); p = gpu.prepare(x)
        self.assertEqual(p.assignment_fallback_count, len(x))
        assert_array_equal(p.cell_ids.get(), s.assign(x))
        assert_array_equal(gpu.predict(p).get(), s.predict(x))

    def test_nonzero_high_order_mixed_terms_in_120_dimensions(self):
        rng = np.random.default_rng(141)
        anchors = rng.normal(size=(7, 120))
        basis, _ = np.linalg.qr(rng.normal(size=(120, 3)))
        orders = [0, 1, 2, 3, 4, 5, 6]
        coefficients = [rng.normal(size=len(ss.multi_indices(3, p))) for p in orders]
        s = ss.SROM.from_jets(ss.InputSROM(anchors, np.ones(7)/7), coefficients,
                             order=orders, directions=basis)
        x = rng.normal(size=(1057, 120))
        gpu = s.to_gpu(); prepared = gpu.prepare(x)
        assert_allclose(gpu.predict_truncations(prepared, max_workspace_bytes=8*84*19).get(),
                        s.predict_truncations(x), rtol=2e-12, atol=2e-10)

    def test_full_120_dimension_quadratic(self):
        rng = np.random.default_rng(142)
        anchors = rng.normal(size=(2, 120))*.01
        coefficients = rng.normal(size=(2, len(ss.multi_indices(120, 2))))
        s = ss.SROM.from_jets(ss.InputSROM(anchors, [.5, .5]), coefficients, order=2)
        x = rng.normal(size=(33, 120))*.01
        gpu = s.to_gpu(); prepared = gpu.prepare(x)
        assert_allclose(gpu.predict_truncations(prepared, max_workspace_bytes=8*coefficients.shape[1]*7).get(),
                        s.predict_truncations(x), rtol=2e-12, atol=2e-12)

    def test_snapshot_reuse_refinement_and_changed_basis(self):
        model = ss.SparrowModel('polynomial')
        s = ss.SROM.build(self.inp, model, order=1)
        gpu = s.to_gpu(); p = gpu.prepare(self.x)
        self.assertIs(gpu.prepare(p), p)
        # Public arrays are copies; mutation cannot invalidate the cache.
        p.points[:] = 99; p.cell_ids[:] = 99
        assert_allclose(gpu.predict(p).get(), s.predict(self.x), atol=1e-13)
        refined = s.refine(model, orders={0: 2, 1: 2, 2: 2})
        new_gpu = refined.to_gpu()
        with patch.object(new_gpu, '_assign_kernel', side_effect=AssertionError('lookup repeated')):
            assert_allclose(new_gpu.predict(p).get(), refined.predict(self.x), atol=1e-13)
        directional = ss.SROM.build(self.inp, model, order=2, directions=np.array([[2.], [1.]]))
        new_gpu = directional.to_gpu()
        with patch.object(new_gpu, '_assign_kernel', side_effect=AssertionError('lookup repeated')):
            new_p = new_gpu.prepare(p)
            assert_allclose(new_gpu.predict(new_p).get(), directional.predict(self.x), atol=1e-13)
        changed = ss.SROM.from_jets(ss.InputSROM(self.inp.support+.01, [.3, .3, .4]), [[1], [2], [3]], order=0).to_gpu()
        with self.assertRaisesRegex(ValueError, 'ordered anchors'): changed.predict(p)
        host_prepared = s.prepare(self.x)
        with patch.object(gpu, '_assign_kernel', side_effect=AssertionError('lookup repeated')):
            assert_allclose(gpu.predict(gpu.prepare(host_prepared)).get(), s.predict(self.x), atol=1e-13)

    def test_moments_device_inputs_support_and_failures(self):
        s = ss.SROM.build(self.inp, ss.SparrowModel('polynomial'), order=2)
        gpu = s.to_gpu(); p = gpu.prepare(self.cp.asarray(self.x))
        expected = s.prepare(self.x).moments(s, orders=(0, 1, 2, 3))
        actual = gpu.moments(p, orders=(0, 1, 2, 3))
        assert_allclose(list(actual.raw_moments.values()), list(expected.raw_moments.values()), rtol=2e-13)
        assert_allclose([actual.mean, actual.variance, actual.mean_standard_error],
                        [expected.mean, expected.variance, expected.mean_standard_error], rtol=2e-13)
        assert_array_equal(actual.cell_counts, expected.cell_counts)
        with self.assertRaises(ValueError): gpu.prepare(self.cp.array([[np.nan, 0.]]))
        law = ss.Independent([ss.Uniform(-2, 2), ss.Uniform(-2, 2)])
        bounded = ss.SROM.build(self.inp, ss.SparrowModel('polynomial'), order=2, distribution=law).to_gpu()
        with self.assertRaisesRegex(ValueError, 'support'): bounded.prepare(p)
        with self.assertRaisesRegex(ValueError, 'support'): bounded.prepare(self.cp.array([[3., 0.]]))
        explosive = ss.SROM.from_jets(ss.InputSROM([[0.]], [1]), [[0., 1e308]], order=1).to_gpu()
        with self.assertRaises(FloatingPointError): explosive.predict([[2.]])
        huge = ss.SROM.from_jets(ss.InputSROM([[0.]], [1]), [[1e200]], order=0).to_gpu()
        with self.assertRaises(FloatingPointError): huge.moments([[0.], [1.]], orders=(2,))


if __name__ == '__main__': unittest.main()
