"""Failed runs in the workflow (benchmarks/common/method.py, step 9; 2026-11-14).

A run fails when the model raises or returns a non-finite value or derivative. A failed run at the mean stops the
workflow; a failed pilot node, new anchor or raise is dropped, its cell taken over by its neighbours, and charged.
These tests wrap the spring-mass model of Section 4 so that it fails at chosen points.
"""
import sys
import unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch
from numpy.testing import assert_allclose, assert_array_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"benchmarks"), str(ROOT/"benchmarks"/"vlse")]
try:
    import sparrow_srom as ss
    from common import method as M
    from vlse import SECTION4
    SpringMass, spring_mass_law = SECTION4["spring-mass"]
    SpringMass(threads=1)
except Exception:                                    # the compiled benchmark models are not built in this environment
    SpringMass = None


class Failing:
    """The model, failing at the points `bad(x)` marks: by raising (`mode` "raise", the whole batch, as a crashed
    solver would), by returning NaN there ("nan"), or with a programming mistake ("bug": a TypeError)."""

    def __init__(self, inner, bad, mode="raise", bad_directional=None):
        self.inner, self.bad, self.mode = inner, bad, mode
        self.bad_directional = bad if bad_directional is None else bad_directional
        self.dimension, self.max_order = inner.dimension, inner.max_order
        self.calls = 0

    def _run(self, x, method, *args):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        self.calls += 1
        bad = np.asarray((self.bad_directional if method == "directional_jets" else self.bad)(x), dtype=bool)
        if bad.any() and self.mode == "raise":
            raise RuntimeError("the solver did not converge")
        if bad.any() and self.mode == "bug":
            raise TypeError("a programming mistake, not a failed simulation")
        out = np.array(getattr(self.inner, method)(x, *args), dtype=float)
        out[bad] = np.nan
        return out

    def values(self, x):
        return self._run(x, "values")

    def jets(self, x, order):
        return self._run(x, "jets", order)

    def directional_jets(self, x, bases, order):
        return self._run(x, "directional_jets", bases, order)


class RankOne:
    """The model with rank-1 directional jets from its full jets, c_n = sum over |alpha| = n of c_alpha b^alpha (the
    spring-mass model has none of its own; checked against its values along a direction: 1.5e-12 at a step of 0.01)."""

    def __init__(self, inner):
        self.inner, self.dimension, self.max_order = inner, inner.dimension, inner.max_order

    def values(self, x):
        return self.inner.values(x)

    def jets(self, x, order):
        return self.inner.jets(x, order)

    def directional_jets(self, x, bases, order):
        alphas = ss.multi_indices(self.dimension, order)
        rows = self.inner.jets(x, order)
        return np.array([[sum(r[i]*np.prod(b[:, 0]**a) for i, a in enumerate(alphas) if a.sum() == n)
                          for n in range(order+1)] for r, b in zip(rows, np.asarray(bases))])


def at(points, tol=1e-12):
    """A `bad` predicate: true at the given points."""
    points = np.atleast_2d(points)
    return lambda x: np.any(np.all(np.abs(x[:, None, :]-points[None, :, :]) <= tol, axis=2), axis=1)


@unittest.skipIf(SpringMass is None, "the compiled benchmark models (benchmarks/vlse) are not built here")
class FailedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inner, cls.law = SpringMass(threads=1), spring_mass_law()
        cls.d_eff = float(ss.anchor_budget(cls.law, seed=0).effective_dimension)
        cls.costs = M.measured_costs(cls.law.dimension, 6)
        cls.x = cls.law.sample(20_000, 7)

    def problem(self, model, eps=1e-4, budget=256):
        return M.Problem(model=model, law=self.law, eps=eps, costs=self.costs, d_eff=self.d_eff, P=6, B=16,
                         budget=budget, seed=0)

    def pilot(self, model):
        return M.go_no_go(self.problem(model, eps=1.), self.x)

    def test_nothing_fails_nothing_changes(self):
        plain = self.pilot(self.inner)
        wrapped = self.pilot(Failing(self.inner, lambda x: np.zeros(len(x), bool)))
        assert_array_equal(plain["anchors"], wrapped["anchors"])
        self.assertEqual(plain["e"], wrapped["e"])
        self.assertNotIn("failed", wrapped)
        out_a, _ = M.run(self.problem(self.inner), n=20_000, gng=plain)
        out_b, _ = M.run(self.problem(Failing(self.inner, lambda x: np.zeros(len(x), bool))), n=20_000, gng=wrapped)
        self.assertEqual(out_a, out_b)

    def test_failed_pilot_node_is_dropped_and_charged(self):
        plain = self.pilot(self.inner)
        node = plain["anchors"][(plain["k_mean"]+1) % len(plain["anchors"])]
        for mode in ("raise", "nan"):
            with self.subTest(mode=mode):
                with self.assertWarnsRegex(M.FailedRunWarning, "pilot node"):          # every drop is said
                    gng = self.pilot(Failing(self.inner, at(node), mode))
                K0 = len(plain["anchors"])
                self.assertEqual(len(gng["anchors"]), K0-1)
                self.assertFalse(np.any(np.all(gng["anchors"] == node, axis=1)))
                self.assertEqual(len(gng["failed"]), 1)
                assert_allclose(gng["failed"][0]["x"], node)
                self.assertEqual(gng["attempted"], K0)
                assert_allclose(gng["anchors"][gng["k_mean"]], plain["anchors"][plain["k_mean"]])
                self.assertAlmostEqual(float(np.sum(gng["inp"].probabilities)), 1.)
                self.assertEqual(M.first_runs(self.problem(self.inner), gng), M.first_runs(self.problem(self.inner), plain))
                self.assertTrue(np.all(np.isfinite(gng["values"])) and np.all(np.isfinite(gng["e"])))
                out, state = M.run(self.problem(Failing(self.inner, at(node), mode)), n=20_000, gng=gng)
                self.assertIn(out["outcome"], ("accepted", "budget", "floor reported"))
                self.assertEqual(len(out["first_failed"]), 1)

    def test_code_bugs_are_not_dropped(self):
        """A programming mistake must stop the workflow as before, not pass for a failed simulation (a review
        note, 2026-11-14): at a pilot node, at a new anchor and at the mean."""
        plain = self.pilot(self.inner)
        node = plain["anchors"][(plain["k_mean"]+1) % len(plain["anchors"])]
        with self.assertRaisesRegex(TypeError, "programming mistake"):
            self.pilot(Failing(self.inner, at(node), "bug"))
        out0, state0 = M.run(self.problem(self.inner), n=20_000, gng=plain)
        new = state0["anchors"][len(plain["anchors"])]
        with self.assertRaisesRegex(TypeError, "programming mistake"):
            M.run(self.problem(Failing(self.inner, at(new), "bug")), n=20_000, gng=plain)
        mean = np.asarray(self.law.raw_moments([1]))[:, 0]
        with self.assertRaisesRegex(TypeError, "programming mistake"):
            self.pilot(Failing(self.inner, at(mean), "bug"))

    def test_failed_run_at_the_mean_stops(self):
        mean = np.asarray(self.law.raw_moments([1]))[:, 0]
        for mode in ("raise", "nan"):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "at the expansion point"):
                self.pilot(Failing(self.inner, at(mean), mode))

    def test_failed_new_anchor_is_dropped_and_charged(self):
        gng = self.pilot(self.inner)
        out0, state0 = M.run(self.problem(self.inner), n=20_000, gng=gng)
        self.assertGreaterEqual(len(out0["builds"]), 2, "the target must ask for a refinement")
        K0 = len(gng["anchors"])
        new = state0["anchors"][K0]                                     # the first anchor the refinement added
        model = Failing(self.inner, at(new))
        out, state = M.run(self.problem(model), n=20_000, gng=gng)
        second = out["builds"][1]
        self.assertEqual(second["K"], out0["builds"][1]["K"]-1)
        self.assertEqual(len(second["failed"]), 1)
        assert_allclose(second["failed"][0]["x"], new)
        self.assertEqual(second["new_runs"], out0["builds"][1]["new_runs"])     # the failed run is charged
        self.assertTrue(np.isfinite(second["check"]))
        self.assertFalse(np.any(np.all(state["anchors"] == new, axis=1)))
        self.assertAlmostEqual(float(np.sum(state["inp"].probabilities)), 1.)
        self.assertNotIn("failed", out["builds"][0])

    def test_every_new_anchor_failing_ends_at_the_budget(self):
        """A check that can fail: if no new run ever succeeds, the cells never grow, and the budget must end it."""
        gng = self.pilot(self.inner)
        nodes = gng["anchors"]
        model = Failing(self.inner, lambda x: ~at(nodes)(x))            # everything but the pilot's nodes fails
        builds, build = [], M.build

        def counted(*args, **kwargs):           # without step 9's budget count this loops forever: fail, not hang
            builds.append(1)
            self.assertLess(len(builds), 50, "the workflow kept building: failures do not count against the budget")
            return build(*args, **kwargs)
        with patch.object(M, "build", counted):
            out, state = M.run(self.problem(model, budget=64), n=20_000, gng=gng)
        self.assertEqual(out["outcome"], "budget")
        self.assertTrue(all(b["K"] == len(nodes) for b in out["builds"]))
        tried = sum(len(b.get("failed", [])) for b in out["builds"])
        self.assertGreater(tried, 0)
        self.assertEqual(len(state["anchors"]), len(nodes))

    def test_failed_floor_steps_are_dropped(self):
        """Reduced cells (rank 1) measure the reduction floor from TSE steps at the pilot's nodes. Every step at one
        node fails: the floor must equal the one computed by hand from the other steps, the node's weight left to the
        other nodes; and if every step fails, the workflow stops."""
        reduced = lambda model: M.Problem(model=model, law=self.law, eps=1., costs=self.costs, d_eff=self.d_eff, P=6,
                                          rank=1, floor_tse=4, seed=0)
        inner = RankOne(self.inner)
        plain = M.go_no_go(reduced(inner), self.x)
        node = plain["anchors"][(plain["k_mean"]+1) % len(plain["anchors"])]
        failing = Failing(inner, lambda x: np.zeros(len(x), bool), bad_directional=at(node))
        gng = M.go_no_go(reduced(failing), self.x)
        self.assertTrue(np.isfinite(gng["floor_red"]) and gng["floor_red"] > 0)
        assert_array_equal(gng["anchors"], plain["anchors"])                # the node's own run did not fail
        w, mu = M.metric(self.law), np.asarray(self.law.raw_moments([1]))[:, 0]
        basis = M.local_pca(ss.InputSROM(mu[None, :], [1.]), self.law, 1, w, 100, fraction=1.)[0][0]
        args = (self.law, mu, basis, w, plain["anchors"], plain["inp"].probabilities, 4, 4, 500)
        _, _, change, _ = M.reduction_floor_tse(inner, *args, steps=True)
        floor, _, change_f, wts = M.reduction_floor_tse(failing, *args, steps=True)
        ok = ~np.all(np.isclose(np.repeat(plain["anchors"], 4, axis=0), node), axis=1)
        assert_array_equal(np.isfinite(change_f), ok)
        assert_allclose(wts, M.step_weights(plain["inp"].probabilities, 4, ok))
        self.assertAlmostEqual(float(wts.sum()), 1.)
        self.assertEqual(floor, float(np.sqrt(wts @ np.where(ok, change, 0.)**2)))
        with self.assertRaisesRegex(RuntimeError, "every TSE step"):
            M.reduction_floor_tse(Failing(inner, lambda x: np.zeros(len(x), bool),
                                          bad_directional=lambda x: np.ones(len(x), bool)), *args)

    def test_every_pilot_node_failing_stops_plainly(self):
        mean = np.asarray(self.law.raw_moments([1]))[:, 0]
        model = Failing(self.inner, lambda x: ~at(mean)(x))
        with self.assertRaisesRegex(ValueError, "no spread"):
            self.pilot(model)


if __name__ == "__main__":
    unittest.main()
