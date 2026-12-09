"""Structural sharing, snapshot lifetime and compact schedule export contracts."""
from concurrent.futures import ThreadPoolExecutor
import gc
import unittest
from unittest.mock import patch
import weakref
import numpy as np
from numpy.testing import assert_array_equal
import sparrow_srom as ss
from sparrow_srom import _core


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.inp = ss.InputSROM([[-1., 0.], [1., 0.], [0., 2.]], [.3, .3, .4])
        self.model = ss.SparrowModel('polynomial')
        self.x = np.random.default_rng(25).normal(size=(100, 2))

    def test_unchanged_rows_reused_without_packing_or_geometry_rebuild(self):
        s = ss.SROM.build(self.inp, self.model, order=1, directions=np.eye(2))
        rows = s.coefficient_rows
        old = s.predict(self.x)
        def packed_access(_):
            raise AssertionError('packed matrix accessed')
        with patch.object(_core, 'make_cell_atlas_rows', side_effect=AssertionError('whole rebuild')), \
             patch.object(ss.SROM, 'coefficients', property(packed_access)):
            refined = s.refine(self.model, orders={1: 2})
        self.assertIs(refined.coefficient_rows[0], rows[0])
        self.assertIs(refined.coefficient_rows[2], rows[2])
        self.assertIs(refined.coordinate_maps, s.coordinate_maps)
        self.assertIs(refined.directions, s.directions)
        assert_array_equal(s.predict(self.x), old)
        direct = ss.SROM.build(self.inp, self.model, order=[1, 2, 1], directions=np.eye(2))
        assert_array_equal(refined.predict(self.x), direct.predict(self.x))
        storage = refined.construction_diagnostics['atlas_storage']
        self.assertTrue(storage['shared_geometry'])
        self.assertEqual(storage['new_coefficient_bytes'], 6*8)
        self.assertEqual(storage['new_schedule_bytes'], 6*16)
        self.assertEqual(storage['reused_cells'], 2)
        # The next cell reuses the already-active order-two schedule.
        twice = refined.refine(self.model, orders={0: 2})
        self.assertEqual(twice.construction_diagnostics['atlas_storage']['new_schedule_bytes'], 0)

    def test_truncation_noop_limits_and_schedule_lifetime(self):
        s = ss.SROM.build(self.inp, self.model, order=3)
        low = s.refine(orders={0: 0})
        self.assertTrue(np.shares_memory(low.coefficient_rows[0], s.coefficient_rows[0]))
        with self.assertRaises(ValueError): low.coefficient_rows[0].setflags(write=True)
        info = low.construction_diagnostics['atlas_storage']
        self.assertEqual(info['new_coefficient_bytes'], 0)
        self.assertEqual(info['retained_coefficient_bytes'], 3*10*8)
        self.assertEqual(info['coefficient_bytes'], (1+10+10)*8)
        same = low.refine(orders={0: 0})
        self.assertEqual(same.construction_diagnostics['atlas_storage']['reused_cells'], 3)
        self.assertEqual(same.construction_diagnostics['atlas_storage']['new_schedule_bytes'], 0)
        with self.assertRaises(ValueError): same.refine(orders={0: 0}, max_coefficients_per_cell=2)
        # All cells lowered: inactive high-order schedules leave the new snapshot.
        small = s.refine(orders={0: 0, 1: 0, 2: 0})
        self.assertEqual(small.construction_diagnostics['atlas_storage']['schedule_bytes'], 16)
        prepared = s.prepare(self.x)
        expected = small.predict(prepared)
        ancestor = weakref.ref(s)
        del s, low, same
        gc.collect()
        self.assertIsNone(ancestor())
        assert_array_equal(small.predict(prepared), expected)

    def test_repeated_replacement_does_not_keep_ancestor_rows(self):
        s = ss.SROM.build(self.inp, self.model, order=1)
        original_row = weakref.ref(s.coefficient_rows[0])
        original = weakref.ref(s)
        raised = s.refine(self.model, orders={0: 2})
        del s
        gc.collect()
        self.assertIsNone(original())
        self.assertIsNone(original_row())
        prepared = raised.prepare(self.x)
        for p in (3, 0, 4, 1, 5, 2):
            raised = raised.refine(self.model, orders={0: p})
            direct = ss.SROM.build(self.inp, self.model, order=[p, 1, 1])
            assert_array_equal(raised.predict(prepared), direct.predict(self.x))
        # Old coefficient rows can be reclaimed cell by cell, without having to
        # replace every cell that originally shared a packed matrix.

    def test_public_matrix_is_lazy_compatible_and_isolated(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        self.assertIsNone(s._coefficients_cache)
        expected = s.predict(self.x)
        matrix = s.coefficients
        self.assertEqual(matrix.shape, (3, 6))
        self.assertIs(matrix, s.coefficients)
        self.assertFalse(matrix.flags.writeable)
        assert_array_equal(matrix, self.model.jets(self.inp.support, 2))
        # Even callers deliberately overriding the compatibility snapshot's flag
        # cannot corrupt internal rows or a later refinement.
        matrix.setflags(write=True); matrix[:] = 0
        assert_array_equal(s.predict(self.x), expected)
        refined = s.refine(self.model, orders={0: 3})
        assert_array_equal(refined.predict(self.x), expected)
        self.assertIs(refined.coefficient_rows[1], s.coefficient_rows[1])
        self.assertIsNone(refined._coefficients_cache)

    def test_branching_concurrent_refinement_and_prepared_queries(self):
        s = ss.SROM.build(self.inp, self.model, order=1)
        prepared = s.prepare(self.x)
        def refine(k):
            r = s.refine(self.model, orders={k: 2})
            direct = ss.SROM.build(self.inp, self.model, order=[2 if j==k else 1 for j in range(3)])
            assert_array_equal(r.predict(prepared), direct.predict(self.x))
            return r
        with ThreadPoolExecutor(4) as pool:
            branches = list(pool.map(refine, [0, 1, 2]*4))
        assert_array_equal(s.orders, [1, 1, 1])
        for r in branches: self.assertEqual(r.construction_diagnostics['atlas_storage']['reused_cells'], 2)

    def test_schedule_export_against_exponents_and_validation(self):
        s = ss.SROM.build(self.inp, self.model, order=4)
        m = int(s.coefficient_counts[0])
        parent, variable, degree = [np.empty(m, dtype=np.uintp) for _ in range(3)]
        _core.copy_schedule_into(s._atlas, 0, parent, variable, degree)
        indices = ss.multi_indices(2, 4)
        assert_array_equal(degree, indices.sum(1))
        for j in range(1, m):
            expected = indices[j].copy(); expected[variable[j]] -= 1
            assert_array_equal(indices[parent[j]], expected)
        with self.assertRaises(ValueError): _core.copy_schedule_into(s._atlas, 3, parent, variable, degree)
        with self.assertRaises(ValueError): _core.copy_schedule_into(s._atlas, 0, parent, parent, degree)
        ids, orders = np.array([0], dtype=np.uintp), np.array([5], dtype=np.uintp)
        with self.assertRaises(ValueError): _core.refine_atlas(s._atlas, ids, orders, [None], 1000000)
        with self.assertRaises(ValueError): _core.refine_atlas(s._atlas, ids, orders, [], 1000000)
        with self.assertRaises(ValueError): _core.refine_atlas(s._atlas, ids, orders, [np.zeros(1)], 1000000)


if __name__ == '__main__': unittest.main()
