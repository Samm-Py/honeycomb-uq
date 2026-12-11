"""The workflow's draws and the surrogate's cap (2026-12-11).

The cap is a ball in the normal scores of the unbounded coordinates only (anchors._cap_geometry; the paper's cap
equation), and the surrogate clamps beyond it. The workflow's importance and tail draws took a ball over all d scores
until 2026-12-11, which differs where bounded coordinates sit beside unbounded ones: an input inside the workflow's ball
could lie beyond the surrogate's cap, and the workflow's check that its cell polynomials are the surrogate failed.
"""
import dataclasses
import math
import unittest
import unittest.mock
import numpy as np
from scipy import stats

import honeycomb_uq as ss
from honeycomb_uq import workflow as W
from honeycomb_uq.anchors import _cap_geometry


def mixed_2d():
    return ss.Independent([ss.Normal(1., .3), ss.Uniform(0., 2.)])


def mixed_5d():
    return ss.Independent([ss.Lognormal.from_mean_cv(2., .2), ss.Normal(0., 1.), ss.Triangular.symmetric(283., 2.83),
                           ss.Uniform(.5, 1.5), ss.Beta(3., 2., 1., 3.5)])


def unbounded_9d():
    return ss.Independent([ss.Lognormal.from_mean_std(400., 35.), ss.Normal(5e5, 5e4), ss.Gumbel.from_mean_std(6e5, 9e4),
                           ss.Gumbel.from_mean_std(6e5, 9e4), ss.Lognormal.from_mean_std(300., 3.),
                           ss.Lognormal.from_mean_std(20., 2.), ss.Lognormal.from_mean_std(300., 5.), ss.Normal(30., 10.),
                           ss.Weibull.from_mean_std(2.1e5, 4200.)])


def ball_draws(law, alpha, n, seed):
    """The draws as they were for laws with no bounded coordinate (a ball over all d scores): the new draws must
    reproduce them bit for bit there, so no earlier result on such a law moves."""
    rng = np.random.default_rng(seed)
    d = law.dimension
    u = rng.standard_normal((n, d))
    radius = float(stats.chi(d).isf(alpha))
    width = max(1., radius/(np.sqrt(d)+2))
    while True:
        z = width*u
        logw = np.sum(np.log(width)-z**2/2+z**2/(2*width**2), axis=1)
        wts = np.exp(logw-logw.max())
        wts /= wts.sum()
        if 1/np.sum(wts**2) >= n/5 or width < 1.01:
            x = law.from_normal_scores(z)
            return x, wts, np.linalg.norm(law.normal_scores(x), axis=1) <= radius
        width = 1+(width-1)/2


def ball_tail(law, alpha, n, seed):
    rng = np.random.default_rng(seed)
    d = law.dimension
    radius = stats.chi(d).isf(alpha*rng.uniform(size=n))
    z = rng.standard_normal((n, d))
    z *= (radius/np.linalg.norm(z, axis=1))[:, None]
    return law.from_normal_scores(z)


class ExpCos:
    """f(x) = exp(0.5 x1) cos(x2), its Taylor coefficients in closed form."""

    @staticmethod
    def _coefficient(a, b, i, j):
        return .5**i*math.exp(.5*a)*[math.cos, lambda t: -math.sin(t), lambda t: -math.cos(t), math.sin][j % 4](b) / \
            (math.factorial(i)*math.factorial(j))

    def values(self, x):
        return np.array([self._coefficient(a, b, 0, 0) for a, b in np.atleast_2d(x)])

    def jets(self, x, order):
        index = ss.multi_indices(2, order)
        return np.array([[self._coefficient(a, b, i, j) for i, j in index] for a, b in np.atleast_2d(x)])


class CapTests(unittest.TestCase):
    def test_mixed_laws_draw_the_surrogates_cap(self):
        for law in (mixed_2d(), mixed_5d()):
            alpha = W.cap_for(1e-3, law)
            _, radius, capped = _cap_geometry(law, alpha)
            self.assertTrue(capped.any() and not capped.all())
            x, wts, inside = W.importance_draws(law, alpha, 50_000, 7)
            scores = np.linalg.norm(law.normal_scores(x, capped), axis=1)
            np.testing.assert_array_equal(inside, scores <= radius)
            self.assertGreater(np.sum(~inside), 50)                     # the draws reach the edge
            self.assertAlmostEqual(float(wts.sum()), 1., places=12)
            tail = W.tail_draws(law, alpha, 5_000, 11)
            self.assertTrue(np.all(np.linalg.norm(law.normal_scores(tail, capped), axis=1) > radius))
            lower, upper = np.array([m.bounds for m in law.marginals]).T
            self.assertTrue(np.all((tail >= lower) & (tail <= upper)))
            for a in np.flatnonzero(~capped):                           # bounded coordinates keep their own law
                self.assertGreater(stats.kstest(tail[:, a], law.marginals[a].scipy.cdf).pvalue, 1e-3)

    def test_laws_without_bounded_coordinates_unchanged(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((5, 5))
        for law in (ss.Independent([ss.Normal(1., .3), ss.Normal(-2., 2.), ss.Normal(0., 1.)]), unbounded_9d(),
                    ss.MultivariateNormal(np.zeros(5), a@a.T+5*np.eye(5)),
                    ss.MultivariateNormal(np.zeros(12), .5*np.eye(12)+.5)):
            for eps in (1e-2, 1e-4):
                alpha = W.cap_for(eps, law)
                for got, want in zip(W.importance_draws(law, alpha, 20_000, 7), ball_draws(law, alpha, 20_000, 7)):
                    np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(W.tail_draws(law, alpha, 2_000, 11), ball_tail(law, alpha, 2_000, 11))

    def test_floor_gradient_stays_in_its_cell(self):
        """The floor estimate's gradient at a clamp point within a step of a cell boundary: the surrogate jumps there,
        so a difference across the boundary is the jump over the step (2026-12-11, 0.7% of builds); with the cells' own
        polynomials it is the polynomial's difference, and every other difference is unchanged bit for bit."""
        law = ss.Independent([ss.Normal(1., .3), ss.Normal(1., .5)])        # 16 linear cells: jumps near 1e-2
        problem = dataclasses.replace(ss.problem(law, eps=1e-1, P=1, costs=W.coefficient_costs(2, 1)), model=ExpCos())
        states, checks = [], W.checks

        def keep(problem, state, draws, tail):
            states.append(state)
            return checks(problem, state, draws, tail)
        with unittest.mock.patch.object(W, "checks", keep):
            W.run(problem, n=20_000)
        state = states[0]
        loose, anchors, w, p = state["loose"], state["anchors"], W.metric(law), state["order"]

        def own(k, z):
            return W.terms(state["rows"][k], anchors[k], None, w, p, z).sum(axis=1)

        def neighbour(a):
            return int(np.argsort(np.linalg.norm((anchors-anchors[a])*w, axis=1))[1])

        def jump(a):                                                    # the two polynomials apart at the boundary
            mid = ((anchors[a]+anchors[neighbour(a)])/2)[None, :]
            return abs(own(a, mid)[0]-own(neighbour(a), mid)[0])
        a = max(range(len(anchors)), key=jump)                          # an anchor and its nearest neighbour
        b = neighbour(a)
        mid = (anchors[a]+anchors[b])/2                                 # on their shared boundary (equal distance)
        d = (anchors[a]-anchors[b])*w**2
        x = mid+1e-9*d/np.linalg.norm(d)                                # just inside a's cell, within one step
        _, cells = loose.predict(np.vstack([x, x-2e-6*d/np.linalg.norm(d)]), return_cells=True)
        self.assertEqual([int(cells[0]), int(cells[1])], [a, b])        # the step back crosses into b's cell
        lo, hi = [-np.inf]*2, [np.inf]*2
        x = x[None, :]
        plain, fixed = W.gradient(loose, x, lo, hi), W.gradient(loose, x, lo, hi, own=own)
        step = 1e-6*np.maximum(1., np.abs(x[0]))
        mine = np.array([(own(a, x+np.eye(2)[i]*step[i])-own(a, x-np.eye(2)[i]*step[i]))[0]/(2*step[i])
                         for i in range(2)])
        np.testing.assert_allclose(fixed[0], mine, rtol=1e-12)
        self.assertGreater(np.max(np.abs(plain[0]-mine)), 100*np.max(np.abs(mine)))   # the jump: the old bug
        far = anchors[[a, b]]+.01                                       # well inside cells: unchanged bit for bit
        np.testing.assert_array_equal(W.gradient(loose, far, lo, hi), W.gradient(loose, far, lo, hi, own=own))

    def test_workflow_runs_on_a_mixed_law(self):
        law = mixed_2d()
        problem = dataclasses.replace(ss.problem(law, eps=1e-2, P=4, costs=W.coefficient_costs(2, 4)), model=ExpCos())
        report, state = W.run(problem, n=20_000)
        self.assertIn(report["outcome"], ("go", "accepted"))


if __name__ == "__main__":
    unittest.main()
