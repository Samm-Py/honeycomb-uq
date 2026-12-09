"""Coordinate-cache invalidation, grouped arithmetic, budgets and concurrency."""
from concurrent.futures import ThreadPoolExecutor
import gc
from math import comb
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from numpy.testing import assert_array_equal
import sparrow_srom as ss
from sparrow_srom import _core


class PreparedEvaluationTests(unittest.TestCase):
    def model(self, d=20, ranks=(1, 3, 2, 3), orders=(0, 2, 6, 3), n=1057):
        rng = np.random.default_rng(491)
        anchors = rng.normal(size=(len(ranks), d))
        inp = ss.InputSROM(anchors, np.full(len(ranks), 1/len(ranks)))
        bases = [np.linalg.qr(rng.normal(size=(d, r)))[0]*np.arange(1, r+1) for r in ranks]
        rows = [rng.normal(size=comb(r+p, p)) for r, p in zip(ranks, orders)]
        s = ss.SROM.from_jets(inp, rows, order=list(orders), directions=bases)
        return s, rng.normal(size=(n, d))

    def test_all_modes_mixed_ranks_orders_and_threads(self):
        s, x = self.model()
        expected, ids = s.predict(x, return_cells=True)
        prefixes = s.predict_truncations(x)
        for cache in (False, True):
            for group in (False, True):
                p = s.prepare(x, cache_coordinates=cache, group_by_cell=group)
                self.assertEqual(p.cache_info['coordinates_cached'], cache)
                self.assertEqual(p.cache_info['grouped'], group)
                for threads in (1, 4, 0):
                    assert_array_equal(s.predict(p, threads=threads), expected)
                    assert_array_equal(s.predict_truncations(p, threads=threads), prefixes)
                    assert_array_equal(p.cell_ids, ids)
                if cache:
                    entries = sum(int(s.ranks[k]) for k in ids) if group else len(x)*max(s.ranks)
                    self.assertEqual(p.cache_info['coordinate_bytes'], entries*8)

    def test_full_rank_high_dimension_and_scalar_workspace_fallback(self):
        rng = np.random.default_rng(85)
        for d, order, n in ((120, 1, 513), (120, 2, 37), (120, 3, 3), (20, 3, 129)):
            inp = ss.InputSROM(rng.normal(size=(2, d)), [.5, .5])
            s = ss.SROM.from_jets(inp, rng.normal(size=(2, comb(d+order, order))), order=order)
            x = rng.normal(size=(n, d))*.1
            expected = s.predict_truncations(x)
            for cache in (False, True):
                p = s.prepare(x, cache_coordinates=cache)
                assert_array_equal(s.predict_truncations(p), expected)
                assert_array_equal(s.predict(p), expected[:, -1])
        s, x = self.model(d=3, ranks=(3,), orders=(60,), n=33)
        for cache in (False, True):
            assert_array_equal(s.predict_truncations(s.prepare(x, cache_coordinates=cache)),
                               s.predict_truncations(x))

    def test_budget_fallbacks_and_validation(self):
        s, x = self.model()
        p = s.prepare(x)
        info = p.cache_info
        for budget in (0, 1, info['grouping_bytes']-1, info['grouping_bytes'],
                       info['cache_bytes']-1, info['cache_bytes']):
            q = s.prepare(p, max_cache_bytes=budget)
            self.assertLessEqual(q.cache_info['cache_bytes'], budget)
            assert_array_equal(s.predict(q), s.predict(p))
        q = s.prepare(p, max_cache_bytes=info['grouping_bytes'])
        self.assertTrue(q.cache_info['grouped'])
        self.assertFalse(q.cache_info['coordinates_cached'])
        q.cache_info['grouped'] = False
        self.assertTrue(q.cache_info['grouped'])
        for settings in ({'max_cache_bytes': -1}, {'max_cache_bytes': True},
                         {'max_cache_bytes': 2.5}, {'max_cache_bytes': 2**100},
                         {'cache_coordinates': 'yes'}, {'group_by_cell': 1}):
            with self.assertRaises(ValueError): s.prepare(x, **settings)

    def test_basis_change_refresh_reuses_points_and_assignments(self):
        s, x = self.model()
        for cached in (False, True):
            for grouped in (False, True):
                p = s.prepare(x, cache_coordinates=cached, group_by_cell=grouped)
                other = ss.SROM.from_jets(s.input_srom, np.ones((4, 3)), order=1,
                                          directions=np.eye(s.dimension)[:, :2])
                assert_array_equal(other.predict(p), other.predict(x))
                assert_array_equal(other.predict_truncations(p), other.predict_truncations(x))
                with patch.object(_core, 'assign_into', side_effect=AssertionError('reassignment')):
                    q = other.prepare(p)
                self.assertIs(q.points, p.points)
                self.assertIs(q.cell_ids, p.cell_ids)
                assert_array_equal(other.predict(q), other.predict(x))
        # Also exercise a transition from directional to full coordinates.
        full = ss.SROM.from_jets(s.input_srom, np.ones((4, s.dimension+1)), order=1)
        assert_array_equal(full.predict(p), full.predict(x))

    def test_refinement_lifetime_concurrent_readers_and_single_cell(self):
        s, x = self.model(ranks=(3,), orders=(2,), n=4097)
        p = s.prepare(x)
        child = s.refine(orders={0: 6}, jets={0: np.arange(84, dtype=float)/84})
        expected = child.predict_truncations(x)
        ref = weakref.ref(s)
        del s
        gc.collect()
        self.assertIsNone(ref())
        with patch.object(_core, 'prepare_evaluation', side_effect=AssertionError('cache rebuilt')):
            with ThreadPoolExecutor(max_workers=3) as pool:
                outputs = list(pool.map(lambda _: child.predict_truncations(p, threads=4), range(6)))
        for result in outputs: assert_array_equal(result, expected)

    def test_empty_cells_ties_and_original_output_order(self):
        inp = ss.InputSROM([[-1.], [1.], [100.]], [.4, .4, .2])
        s = ss.SROM.from_jets(inp, [[5., 2.], [7., 3.], [11., 4.]], order=1)
        for x in (np.empty((0, 1)), np.array([[0.], [1.], [-1.], [0.], [1.]])):
            p = s.prepare(x)
            assert_array_equal(s.predict(p), s.predict(x))
            assert_array_equal(s.predict_truncations(p), s.predict_truncations(x))
            assert_array_equal(p.cell_ids, s.assign(x))

    def test_overflow_constants_and_native_buffer_checks(self):
        inp = ss.InputSROM([[0.]], [1.])
        s = ss.SROM.from_jets(inp, [[0., 1e308]], order=1)
        for cache in (False, True):
            for group in (False, True):
                p = s.prepare(np.full((1025, 1), 2.), cache_coordinates=cache, group_by_cell=group)
                with self.assertRaises(FloatingPointError): s.predict(p, threads=4)
                with self.assertRaises(FloatingPointError): s.predict_truncations(p, threads=4)
        const = ss.SROM.from_jets(ss.InputSROM([[-1e308]], [1]), [[7.]], order=0)
        p = const.prepare([[1e308]])
        assert_array_equal(const.predict(p), [7.])
        s, x = self.model()
        p = s.prepare(x)
        output, scratch = np.empty(len(x)), s.make_scratch()
        for out, work in ((output[:-1], scratch), (output, scratch[:-1]),
                          (x.ravel()[:len(x)], scratch), (p.points.ravel()[:len(x)], scratch)):
            with self.assertRaises(ValueError):
                _core.predict_prepared_into(s._atlas, p._plan, x, p.cell_ids, out, work)
        with self.assertRaises(ValueError):
            _core.prepare_evaluation(s._atlas, x, np.full(len(x), 999, dtype=np.uintp), True, True, 1000)
        with self.assertRaises(ValueError):
            _core.predict_prepared_into(s._atlas, p._plan, x[:-1], p.cell_ids, output, scratch)


if __name__ == '__main__': unittest.main()
