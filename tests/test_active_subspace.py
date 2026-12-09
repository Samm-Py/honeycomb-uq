"""Response-driven directions (active subspaces) and the contrast with input-driven local PCA."""
import sys
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
import sparrow_srom as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"))
from tutorial_directional import ridge_basis  # noqa: E402

MODEL = ss.SparrowModel("ridge_polynomial")   # 1 + u + 2v + u^2 + uv + 2v^2 on two orthonormal ridge directions


def principal_cosines(a, b):
    qa, qb = np.linalg.qr(a)[0], np.linalg.qr(b)[0]
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


class DirectionalOnly:
    """The ridge model without full jets: gradients must come from directional jets."""
    provider_id = "SPARROW:ridge_polynomial"

    def __init__(self):
        self.requests = 0

    def preflight_directional(self, dimension, rank, order):
        MODEL.preflight_directional(dimension, rank, order)

    def directional_jets(self, anchors, bases, order):
        self.requests += len(anchors)
        return MODEL.directional_jets(anchors, bases, order)


class SquareInSecondInput:
    """f = x1 + c x2^2 with analytic order-1 jets. Under x ~ N(0, I) the active direction is e1,
    E[f | x1] = x1 + c, and the projection floor is sqrt(2) c / std(f), std(f) = sqrt(1 + 2 c^2)."""
    provider_id = "test:square_in_second_input"

    def __init__(self, c):
        self.c = c

    def jets(self, x, order):
        x = np.asarray(x, dtype=float)
        return np.column_stack([x[:, 0]+self.c*x[:, 1]**2, np.ones(len(x)), 2*self.c*x[:, 1]])


class ActiveSubspaceTests(unittest.TestCase):
    def test_finds_the_ridge_and_builds_an_exact_surrogate(self):
        law = ss.Independent([ss.Normal(0, 1)]*20)
        inp = ss.coverage_anchors(law, 8, seed=1)
        selection = ss.ActiveSubspace(gradient_samples=100).select(inp, law, MODEL)
        info = selection.diagnostics
        self.assertEqual((info["rank"], info["method"], info["gradient_source"], info["model_evaluations"]),
                         (2, "active_subspace", "full jets", 100))
        assert_allclose(principal_cosines(selection.bases[0], ridge_basis(20)), [1., 1.], atol=1e-12)
        self.assertLess(info["eigenvalues"][2], 1e-12*info["eigenvalues"][0])    # rounding only
        surrogate = ss.SROM.build(inp, MODEL, order=2, distribution=law, directions=ss.ActiveSubspace(gradient_samples=100))
        x = law.sample(4000, 3)
        assert_allclose(surrogate.predict(x), MODEL.jets(x, 0)[:, 0], atol=1e-11)
        self.assertEqual(surrogate.construction_diagnostics["direction_selection"]["model_evaluations"], 100)

    def test_metric_and_directional_jets(self):
        law = ss.Independent([ss.Normal(0, s) for s in np.geomspace(.2, 5, 20)])
        inp = ss.coverage_anchors(law, 8, seed=1, cap=None)   # uncapped: exact everywhere
        x = law.sample(4000, 4)
        truth = MODEL.jets(x, 0)[:, 0]
        for metric in ("standardized", "physical"):
            with self.subTest(metric=metric):
                selection = ss.ActiveSubspace(gradient_samples=60, min_directions=2).select(inp, law, MODEL, metric=metric)
                surrogate = ss.SROM.build(inp, MODEL, order=2, distribution=law, directions=selection, metric=metric)
                assert_allclose(surrogate.predict(x), truth, atol=1e-10)   # exact: the metric projection is consistent
        # Under standardized gradients the second ridge direction carries ~0.02% of the trace: rank 1 at 0.99.
        default = ss.ActiveSubspace(gradient_samples=60).select(inp, law, MODEL)
        self.assertEqual(default.diagnostics["rank"], 1)
        self.assertLess(default.diagnostics["explained_fraction"][0], 1.)
        provider = DirectionalOnly()
        blocks = ss.ActiveSubspace(gradient_samples=40, min_directions=2).select(inp, law, provider)
        full = ss.ActiveSubspace(gradient_samples=40, min_directions=2).select(inp, law, MODEL)
        self.assertEqual((blocks.diagnostics["gradient_source"], blocks.diagnostics["block_rank"]), ("directional jets", 3))
        self.assertEqual(provider.requests, 40*7)
        assert_allclose(principal_cosines(blocks.bases[0]*blocks.lookup_weights[:, None],
                                          full.bases[0]*full.lookup_weights[:, None]), [1., 1.], atol=1e-10)

    def test_two_uses_of_directions(self):
        # Isotropic inputs: input PCA finds no structure, the active subspace finds the 2-D ridge.
        law = ss.Independent([ss.Normal(0, 1)]*20)
        inp = ss.coverage_anchors(law, 8, seed=2)
        pca = ss.LocalPCA(variance_fraction=.99, max_directions=3, geometry_samples=8192, seed=1).select(inp, law)
        retained = [c["retained_variance_fraction"] for c in pca.diagnostics["cells"]]
        self.assertLess(max(retained), .5)
        x = law.sample(4000, 5)
        truth = MODEL.jets(x, 0)[:, 0]
        errors = {}
        for name, directions in (("pca", pca), ("active", ss.ActiveSubspace(gradient_samples=100, max_directions=3))):
            surrogate = ss.SROM.build(inp, MODEL, order=2, distribution=law, directions=directions)
            errors[name] = np.sqrt(np.mean((surrogate.predict(x)-truth)**2))/truth.std()
        self.assertGreater(errors["pca"], .1)
        self.assertLess(errors["active"], 1e-12)

    def test_predicted_floor_and_target_rule(self):
        c = 0.2
        law = ss.Independent([ss.Normal(0, 1)]*2)
        mean_anchor = ss.InputSROM(np.zeros((1, 2)), [1.])
        model = SquareInSecondInput(c)
        info = ss.ActiveSubspace(gradient_samples=20000, seed=4, variance_fraction=.8).select(mean_anchor, law, model).diagnostics
        self.assertEqual((info["floor_bound"], info["rule"], info["rank"]), ("rigorous", "variance_fraction", 1))
        self.assertAlmostEqual(info["poincare_constant"], 1.)
        std = np.sqrt(1+2*c*c)
        true_floor, bound = np.sqrt(2)*c/std, 2*c/std
        self.assertAlmostEqual(info["response_std"], std, delta=0.02*std)
        self.assertAlmostEqual(info["predicted_floor"][0], bound, delta=0.03*bound)
        self.assertGreater(info["predicted_floor"][0], true_floor)       # the bound holds
        self.assertEqual(info["predicted_floor"][1], 0.)
        self.assertEqual(info["floor_at_rank"], info["predicted_floor"][0])
        # The target replaces the energy rule: a target below the rank-1 floor needs rank 2.
        tight = ss.ActiveSubspace(gradient_samples=20000, seed=4, target=0.5*bound).select(mean_anchor, law, model)
        loose = ss.ActiveSubspace(gradient_samples=20000, seed=4, target=2*bound).select(mean_anchor, law, model)
        capped = ss.ActiveSubspace(gradient_samples=20000, seed=4, target=0.5*bound,
                                   max_directions=1).select(mean_anchor, law, model)
        self.assertEqual((tight.diagnostics["rank"], tight.diagnostics["status"], tight.diagnostics["rule"]),
                         (2, "selected", "target"))
        self.assertEqual(loose.diagnostics["rank"], 1)
        self.assertEqual((capped.diagnostics["rank"], capped.diagnostics["status"]), (1, "target_not_met"))
        # Non-Gaussian laws get an indicative bound from the largest metric-coordinate variance.
        uniform = ss.Independent([ss.Uniform(-np.sqrt(3), np.sqrt(3))]*2)
        info = ss.ActiveSubspace(gradient_samples=2000, seed=4).select(mean_anchor, uniform, model).diagnostics
        self.assertEqual(info["floor_bound"], "indicative")
        self.assertAlmostEqual(info["poincare_constant"], 1.)
        correlated = ss.MultivariateNormal([0., 0.], [[1., .5], [.5, 1.]])
        info = ss.ActiveSubspace(gradient_samples=500, seed=4).select(mean_anchor, correlated, model).diagnostics
        self.assertEqual(info["floor_bound"], "rigorous")
        self.assertAlmostEqual(info["poincare_constant"], 1.5)
        for bad in (0., -1., np.inf):
            with self.subTest(target=bad), self.assertRaises(ValueError):
                ss.ActiveSubspace(target=bad).select(mean_anchor, law, model)

    def test_budgets_and_invalid_requests(self):
        law = ss.Independent([ss.Normal(0, 1)]*20)
        inp = ss.coverage_anchors(law, 4, seed=1)
        provider = DirectionalOnly()
        with self.assertRaisesRegex(ValueError, "no model evaluations"):
            ss.ActiveSubspace(gradient_samples=10, max_model_evaluations=69).select(inp, law, provider)
        self.assertEqual(provider.requests, 0)
        for kwargs in (dict(variance_fraction=0), dict(min_directions=3, max_directions=2), dict(gradient_samples=1),
                       dict(max_directions=21)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ss.ActiveSubspace(**kwargs).select(inp, law, MODEL)
        with self.assertRaises(TypeError):
            ss.ActiveSubspace().select(inp, law, object())
        with self.assertRaises(ValueError):
            ss.SROM.from_jets(inp, [[0.]]*4, order=0, directions=ss.ActiveSubspace())


if __name__ == "__main__":
    unittest.main()
