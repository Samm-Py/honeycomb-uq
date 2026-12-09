"""SPARROW-SROM driving the implicit benchmark application through the incremental interface.

The application (benchmarks/implicit_system) implements the residual method itself
and keeps states in its own memory; its lifting is tested by its own C++ checks.
"""
import sys
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import sparrow_srom as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"/"implicit_system"))
try:
    from implicit_system import ImplicitSystemModel, N_PARAM
except ImportError:  # the benchmark module is built by CMake (SROM_BUILD_BENCHMARKS)
    ImplicitSystemModel = None


def orthonormal(rng, rank):
    q, _ = np.linalg.qr(rng.normal(size=(N_PARAM, rank)))
    return q


@unittest.skipIf(ImplicitSystemModel is None, "benchmarks/implicit_system module not built")
class ImplicitBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.model = ImplicitSystemModel()
        rng = np.random.default_rng(17)
        t = np.linspace(0, 1, 120)
        self.anchors = np.array([0.2*np.sin(2*np.pi*(t+s)) + 0.1*s for s in (0., .25, .5, .75)])
        self.bases = [orthonormal(rng, r) for r in (1, 2, 3, 2)]
        self.inp = ss.InputSROM(self.anchors, [.25]*4)
        self.opened = []

    def tearDown(self):
        for s in self.opened:
            s.release_states(self.model)

    def build(self, **kwargs):
        s = ss.SROM.build(self.inp, self.model, directions=self.bases, **kwargs)
        self.opened.append(s)
        return s

    def test_provider_interface(self):
        key = ("provider-test", 0)
        basis = self.bases[2][None]
        self.model.reset_counters()
        low = self.model.open([key], self.anchors[:1], basis, 2)
        high = self.model.extend([key], 4)
        work = self.model.counters()
        self.assertEqual((work["base_solves"], work["factorizations"], work["residual_evaluations"]), (1, 1, 4))
        self.assertEqual(work["linear_solves"], 35-1)     # one per new rank-3 coefficient vector
        self.assertGreater(work["jet_seconds"], 0.0)
        self.assertEqual((low.shape, high.shape), ((1, 10), (1, 35)))
        assert_array_equal(high[0, :10], low[0])
        info = self.model.state_info(key)
        self.assertEqual((info["rank"], info["order"]), (3, 4))
        self.assertLess(info["residual_coefficient_norm"], 1e-11)
        self.assertLessEqual(info["nbytes"], self.model.estimate_state_nbytes(3, 4))
        assert_allclose(self.model.values(self.anchors[:1]), low[:, 0], rtol=0, atol=1e-13)
        self.model.release([key, ("never-opened", 3)])
        with self.assertRaises(KeyError):
            self.model.extend([key], 4)

    def test_build_and_refine_extend_saved_states(self):
        before = self.model.state_count()
        s = self.build(order=2)
        self.assertEqual(self.model.state_count(), before+4)
        d = s.construction_diagnostics
        self.assertTrue(d["provider_states"])
        self.assertEqual(d["state_bytes_estimate"],
                         sum(self.model.estimate_state_nbytes(r, 2) for r in (1, 2, 3, 2)))
        r = s.refine(self.model, orders={0: 4, 2: 5, 3: 1})
        entry = r.construction_diagnostics["refinements"][0]
        self.assertEqual(entry["extended"], [[0, 2, 4], [2, 2, 5]])
        self.assertEqual(entry["reruns"], [])
        self.assertEqual(self.model.state_info((s.construction_id, 2))["order"], 5)
        # Extending saved states gives exactly the jets of a from-scratch build.
        direct = ss.SROM.build(self.inp, self.model, order=[4, 2, 5, 1], directions=self.bases,
                               release_states=True)
        for k in range(4):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])

    def test_surrogate_matches_fresh_nonlinear_solves(self):
        s = self.build(order=2).refine(self.model, orders={k: 5 for k in range(4)})
        rng = np.random.default_rng(3)
        for k, basis in enumerate(self.bases):
            points = self.anchors[k] + (rng.uniform(-.05, .05, size=(20, basis.shape[1])) @ basis.T)
            predicted, cells = s.predict(points, return_cells=True)
            assert_array_equal(cells, k)
            assert_allclose(predicted, self.model.values(points), rtol=0, atol=1e-9)

    def test_release_and_rerun(self):
        s = self.build(order=1)
        before = self.model.state_count()
        s.release_states(self.model)
        self.assertEqual(self.model.state_count(), before-4)
        r = s.refine(self.model, orders={1: 3})
        self.assertEqual(r.construction_diagnostics["refinements"][0]["reruns"], [[1, 1, 3]])
        self.assertIsNotNone(self.model.state_info((s.construction_id, 1)))

    def test_limits_and_unsupported_shapes(self):
        before = self.model.state_count()
        with self.assertRaisesRegex(ValueError, "max_state_bytes"):
            self.build(order=2, max_state_bytes=1000)
        with self.assertRaisesRegex(ValueError, "directional jets only"):
            ss.SROM.build(self.inp, self.model, order=1)
        with self.assertRaises(ValueError):
            self.build(order=7)
        self.assertEqual(self.model.state_count(), before)


if __name__ == "__main__":
    unittest.main()
