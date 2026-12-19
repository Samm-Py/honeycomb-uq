"""Supplied directions (hc.problem(..., directions=B)): every cell along B, anchors on the plane through the mean, the
cap and the clamp in that plane, for Gaussian inputs exactly, for other unbounded inputs from draws, and for an
Empirical law (no cap) from its projected points.

The gate: 20 inputs whose response is a function of two of their combinations, those two supplied, reproduce the
two-input problem in their plane (Tutorial 1's); anchors lie on the plane inside its cap and the surrogate clamps there
(also after saving); the reduction floor matches its closed form on a response that varies off the plane; for
non-Gaussian inputs the sampled cap radius matches the exact one on Gaussian inputs and leaves its probability beyond it
on lognormal ones, and the workflow runs with lognormal (capped), uniform and Empirical (uncapped) inputs; hc.problem
refuses what it cannot do (rank and directions together, dependent directions)."""
import os
import tempfile
import unittest
import warnings

import numpy as np
from scipy import stats

import honeycomb_uq as hc
from honeycomb_uq import workflow
from honeycomb_uq.anchors import _Plane
from honeycomb_uq.prepared import _clamp

D, SIGMA = 20, 0.2
_i = np.arange(D)
W = np.stack([np.ones(D)/np.sqrt(D), (_i-(D-1)/2)/np.sqrt(D*(D*D-1)/12)], axis=1)   # honeycomb_ridge's plane
LAW = hc.Independent([hc.Normal(0., SIGMA)]*D)
LOGNORMAL = hc.Independent([hc.Lognormal.from_mean_std(1., SIGMA)]*D)
UNIFORM = hc.Independent([hc.Uniform(-SIGMA*np.sqrt(3), SIGMA*np.sqrt(3))]*D)
EMPIRICAL = hc.Empirical(LOGNORMAL.sample(20_000, 6))


class Lifted:
    """f(x) = h(W^T x), h the two-input honeycomb function: along W its TSE is h's own at W^T x, and along a direction
    orthogonal to W it is constant. Nothing else is asked for when W is supplied."""
    plane = hc.SparrowModel("honeycomb")

    def values(self, x):
        return self.plane.jets(np.atleast_2d(x) @ W, 0)[:, 0]

    def jets(self, x, order):
        if order:
            raise ValueError("full TSEs are not asked for")
        return self.plane.jets(np.atleast_2d(x) @ W, 0)

    def directional_jets(self, x, bases, order):
        bases = np.asarray(bases)
        if bases.shape[2] == 2:
            assert np.array_equal(bases, np.broadcast_to(W, bases.shape)), "TSEs along the supplied directions only"
            return self.plane.jets(np.atleast_2d(x) @ W, order)
        assert bases.shape[2] == 1 and np.max(np.abs(np.einsum("nd,ndr->nr", np.tile(W[:, 0], (len(x), 1)), bases))) < 1e-12
        rows = np.zeros((len(x), order+1))
        rows[:, 0] = self.values(x)
        return rows


def drive(problem, model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", workflow.FailedRunWarning)
        study = hc.Study(problem, n=20_000)
        report, state = study.drive(model)
    return study, report, state


class SuppliedDirectionsTests(unittest.TestCase):

    def test_twenty_inputs_along_the_plane_reproduce_the_two_input_problem(self):
        two = hc.problem(hc.Independent([hc.Normal(0., SIGMA)]*2), eps=3e-2, P=4, costs=workflow.measured_costs(2, 4))
        lifted = hc.problem(LAW, eps=3e-2, P=4, costs=workflow.measured_costs(2, 4), directions=W)
        self.assertAlmostEqual(lifted.d_eff, two.d_eff, delta=0.1)
        _, a, _ = drive(two, hc.SparrowModel("honeycomb"))
        study, b, state = drive(lifted, Lifted())
        self.assertEqual((a["outcome"], a["final_order"]), (b["outcome"], b["final_order"]))
        self.assertEqual([r["K"] for r in a["builds"]], [r["K"] for r in b["builds"]])
        self.assertAlmostEqual(a["builds"][-1]["combined"], b["builds"][-1]["combined"], delta=0.05*a["builds"][-1]["combined"])
        self.assertEqual(b["floor_red"] < 1e-12, True)                          # nothing varies off the plane
        anchors = state["anchors"]
        self.assertLess(np.max(np.abs(anchors-(anchors @ W) @ W.T)), 1e-12)     # on the plane through the mean
        x = LAW.sample(20000, 5)
        np.testing.assert_allclose(study.surrogate.predict(x), study.surrogate.predict((x @ W) @ W.T), rtol=0, atol=1e-12)

    def test_anchors_and_clamp_in_the_plane(self):
        inp = hc.coverage_anchors(LAW, 40, power=4., seed=0, directions=W, cap_in_plane=True, locality_warning=None)
        radius = stats.chi(2).isf(1e-4)
        self.assertAlmostEqual(inp.diagnostics["cap_radius"], radius)
        self.assertLessEqual(np.max(np.linalg.norm(inp.support @ W, axis=1))/SIGMA, radius)
        self.assertLess(np.max(np.abs(inp.support-(inp.support @ W) @ W.T)), 1e-12)
        default = hc.coverage_anchors(LAW, 40, power=4., seed=0, directions=W, locality_warning=None)
        self.assertAlmostEqual(default.diagnostics["cap_radius"], stats.chi(D).isf(1e-4))    # the default is unchanged
        self.assertIsNone(default.diagnostics["cap_plane"])
        model = hc.SparrowModel("honeycomb_ridge")
        s = hc.SROM.from_jets(inp, model.directional_jets(inp.support, np.repeat(W[None], 40, axis=0), 3), order=3,
                              directions=[W]*40, distribution=LAW)
        rng = np.random.default_rng(5)
        far = rng.normal(0, SIGMA, (3, D))+(np.array([[6., 0.], [0., 8.], [3., 3.]])*SIGMA) @ W.T
        near = rng.normal(0, SIGMA, (4, D))
        moved = _clamp(s, np.vstack([far, near]))
        np.testing.assert_allclose(np.linalg.norm(moved[:3] @ W, axis=1)/SIGMA, radius, rtol=1e-12)
        np.testing.assert_array_equal(moved[3:], near)                           # inside the cap: untouched
        off = lambda z: z-(z @ W) @ W.T
        np.testing.assert_allclose(off(moved), off(np.vstack([far, near])), atol=1e-15)   # the part off the plane kept
        path = os.path.join(tempfile.mkdtemp(), "s.npz")
        s.save(path)
        np.testing.assert_array_equal(hc.SROM.load(path).predict(far), s.predict(far))
        with self.assertRaisesRegex(ValueError, "spread"):
            hc.coverage_anchors(LAW, 8, directions=W, cap_in_plane=True, spread=2.)

    def test_floor_matches_its_closed_form(self):
        # honeycomb_ridge adds 0.003 |x|^2: frozen at the plane, f(x) - f(Px) = 0.003 |x - Px|^2, whose RMS is
        # 0.003 sigma^2 sqrt(18 (18 + 2)) (a chi-square of 18 degrees); the TSE steps estimate it from 64 steps.
        model = hc.SparrowModel("honeycomb_ridge")
        problem = hc.problem(LAW, eps=3e-2, P=4, costs=workflow.measured_costs(20, 4, rank=2), directions=W)
        _, report, _ = drive(problem, model)
        x = LAW.sample(200000, 2)
        sd = np.std(model.jets(x, 0)[:, 0])
        exact = .003*SIGMA**2*np.sqrt(18*20)/sd
        self.assertAlmostEqual(report["floor_red"], exact, delta=0.2*exact)
        self.assertEqual(report["outcome"], "accepted")

    def test_problem_refuses_what_it_cannot_do(self):
        costs = workflow.measured_costs(20, 2, rank=2)
        with self.assertRaises(ValueError):
            hc.problem(LAW, eps=1e-2, P=2, costs=costs, directions=W, rank=2)
        with self.assertRaises(ValueError):
            hc.problem(LAW, eps=1e-2, P=2, costs=costs, directions=np.stack([W[:, 0], 2*W[:, 0]], axis=1))
        correlated = hc.MultivariateNormal(np.zeros(D), .04*(.5*np.eye(D)+.5))
        hc.problem(correlated, eps=1e-2, P=2, costs=costs, directions=W)          # a correlated Gaussian is fine
        hc.problem(UNIFORM, eps=1e-2, P=2, costs=costs, directions=W)            # so are independent uniforms
        hc.problem(EMPIRICAL, eps=1e-2, P=2, costs=costs, directions=W,         # and an Empirical law (whose
                   directions_kind="gradient")                                    # spreads differ a little)


class NonGaussianTests(unittest.TestCase):
    """Independent inputs of other kinds: the plane's scores have no closed-form law, so the cap's radius, its tail and
    the draws reaching it come from the inputs' normal scores, widened along the plane and projected."""

    def test_the_sampled_radius(self):
        plane = _Plane(LAW, W)                                  # Gaussian inputs forced through the sampled path
        plane.gaussian, plane.Q = False, np.linalg.qr((plane.A*SIGMA).T)[0]
        for cap in (1e-2, 1e-4):
            self.assertAlmostEqual(plane.radius(cap)/stats.chi(2).isf(cap), 1., delta=5e-3)
        plane = _Plane(LOGNORMAL, W)
        self.assertFalse(plane.gaussian)
        radius = plane.radius(1e-2)
        self.assertGreater(radius, stats.chi(2).isf(1e-2))      # a heavier tail than the Gaussian reference
        s = np.linalg.norm(plane.scores(LOGNORMAL.sample(500_000, 3)), axis=1)
        self.assertAlmostEqual(np.mean(s > radius)/1e-2, 1., delta=0.05)
        self.assertEqual(_Plane(LOGNORMAL, W).radius(1e-2), radius)     # a fixed seed: every plane agrees
        tail = plane.tail(1e-2, 500, 4)
        self.assertTrue(np.all(np.linalg.norm(plane.scores(tail), axis=1) > radius))
        x, wts, inside = plane.importance(1e-2, 20_000, 5)
        self.assertAlmostEqual(wts.sum(), 1.)
        self.assertAlmostEqual(wts[~inside].sum()/1e-2, 1., delta=0.25)  # weighted draws beyond the cap: about its share

    def test_lognormal_inputs_through_the_workflow(self):
        model = hc.SparrowModel("honeycomb_ridge")
        problem = hc.problem(LOGNORMAL, eps=3e-2, P=4, costs=workflow.measured_costs(20, 4, rank=2), directions=W)
        study, report, state = drive(problem, model)
        self.assertEqual(report["outcome"], "accepted")
        mu = np.ones(D)
        anchors = state["anchors"]-mu
        self.assertLess(np.max(np.abs(anchors-(anchors @ W) @ W.T)), 1e-12)     # on the plane through the mean
        plane = _Plane(LOGNORMAL, W, workflow.metric(LOGNORMAL))
        radius = plane.radius(report["alpha"])
        self.assertLessEqual(np.max(np.linalg.norm(plane.scores(state["anchors"]), axis=1)), radius*(1+1e-12))
        far = mu+(np.array([[12., 0.], [0., 8.]])*SIGMA) @ W.T          # beyond the cap in the plane, inside the support
        self.assertTrue(np.all(LOGNORMAL.contains(far)))
        np.testing.assert_allclose(np.linalg.norm(plane.scores(_clamp(study.surrogate, far)), axis=1), radius,
                                   rtol=1e-10)
        path = os.path.join(tempfile.mkdtemp(), "s.npz")
        study.surrogate.save(path)
        np.testing.assert_array_equal(hc.SROM.load(path).predict(far), study.surrogate.predict(far))

    def test_empirical_inputs_through_the_workflow(self):
        problem = hc.problem(EMPIRICAL, eps=3e-2, P=4, costs=workflow.measured_costs(20, 4, rank=2), directions=W,
                             directions_kind="gradient")
        study, report, state = drive(problem, hc.SparrowModel("honeycomb_ridge"))
        self.assertEqual(report["outcome"], "accepted")
        self.assertIsNone(report["alpha"])                                       # bounded: no cap
        mu = EMPIRICAL.points.mean(axis=0)
        Q = np.linalg.qr(np.asarray(problem.directions))[0]                     # the plane: W scaled by the variances
        anchors = state["anchors"]-mu
        self.assertLess(np.max(np.abs(anchors-(anchors @ Q) @ Q.T)), 1e-12)     # on the plane through the mean
        self.assertTrue(np.all(EMPIRICAL.contains(state["anchors"])))            # inside the points' box
        self.assertTrue(np.all(np.isfinite(study.surrogate.predict(EMPIRICAL.points))))

    def test_uniform_inputs_have_no_cap(self):
        model = hc.SparrowModel("honeycomb_ridge")
        problem = hc.problem(UNIFORM, eps=3e-2, P=4, costs=workflow.measured_costs(20, 4, rank=2), directions=W)
        study, report, state = drive(problem, model)
        self.assertEqual(report["outcome"], "accepted")
        self.assertIsNone(report["alpha"])
        anchors = state["anchors"]
        self.assertLess(np.max(np.abs(anchors-(anchors @ W) @ W.T)), 1e-12)


class DirectionsKindTests(unittest.TestCase):
    """What supplied directions are, when the inputs' spreads differ: the workflow projects in standard deviations, so
    the directions a response depends on span the plane with each input's component scaled by its variance."""

    law = hc.Independent([hc.Normal(0., 1.), hc.Normal(0., 10.)])
    costs = workflow.measured_costs(2, 2, rank=1)
    b = np.array([[1.], [1.]])

    def test_unequal_spreads_need_the_kind(self):
        with self.assertRaisesRegex(ValueError, "directions_kind='gradient'"):
            hc.problem(self.law, eps=1e-2, P=2, costs=self.costs, directions=self.b)
        plane = hc.problem(self.law, eps=1e-2, P=2, costs=self.costs, directions=self.b, directions_kind="plane")
        gradient = hc.problem(self.law, eps=1e-2, P=2, costs=self.costs, directions=self.b,
                              directions_kind="gradient")
        np.testing.assert_array_equal(plane.directions, self.b)
        np.testing.assert_allclose(gradient.directions/gradient.directions[0], [[1.], [100.]])
        f = lambda x: np.sin(.3*(x[:, 0]+x[:, 1]))                              # depends only on x1 + x2
        x = self.law.sample(20_000, 1)
        lost = {}
        for kind, problem in (("plane", plane), ("gradient", gradient)):
            g = workflow.plane(problem)
            lost[kind] = np.sqrt(np.mean((f(x)-f(g.embed(g.scores(x))))**2))/f(x).std()
        self.assertLess(lost["gradient"], 1e-10)        # the plane of the gradient kind discards only x1 - x2
        self.assertGreater(lost["plane"], 0.5)          # taken as a plane, (1, 1) loses the response

    def test_when_no_kind_is_needed(self):
        same = hc.Independent([hc.Normal(0., 2.)]*2)
        a = hc.problem(same, eps=1e-2, P=2, costs=self.costs, directions=self.b)
        b = hc.problem(same, eps=1e-2, P=2, costs=self.costs, directions=self.b, directions_kind="gradient")
        np.testing.assert_allclose(np.linalg.qr(a.directions)[0], np.linalg.qr(b.directions)[0])   # the same plane
        selection = hc.ActiveSubspace(gradient_samples=20, seed=0).select(hc.InputSROM(np.zeros((1, 2)), [1.]),
                                                                       self.law, hc.SparrowModel("honeycomb"))
        hc.problem(self.law, eps=1e-2, P=2, costs=self.costs, directions=selection)    # already a plane
        with self.assertRaisesRegex(ValueError, "already spans the plane"):
            hc.problem(self.law, eps=1e-2, P=2, costs=self.costs, directions=selection, directions_kind="gradient")
        with self.assertRaisesRegex(ValueError, "give directions too"):
            hc.problem(self.law, eps=1e-2, P=2, costs=self.costs, directions_kind="plane")


if __name__ == "__main__":
    unittest.main()
