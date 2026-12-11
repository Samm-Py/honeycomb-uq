"""Sobol indices of surrogates that reproduce known functions exactly, so only estimator error remains."""
import unittest
from itertools import combinations
from math import factorial
import numpy as np
from numpy.testing import assert_allclose
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
import honeycomb_uq as ss

try:
    import cupy  # noqa: F401
    cupy.cuda.runtime.getDeviceCount()
    CUDA = True
except Exception:
    CUDA = False


def tensor_indices(values, weights):
    """Analytic first-order and total indices from a tensor quadrature of a polynomial."""
    W = weights
    d = values.ndim
    def expect(array, axes):
        for axis in sorted(axes, reverse=True):
            array = np.tensordot(array, W[axis], axes=([axis], [0]))
        return array
    mean = expect(values, range(d))
    variance = expect((values-mean)**2, range(d))
    first, total = np.empty(d), np.empty(d)
    for i in range(d):
        others = [a for a in range(d) if a != i]
        conditional = expect(values, others)                     # E[f | X_i]
        first[i] = W[i] @ (conditional-mean)**2/variance
        given_rest = np.expand_dims(expect(values, [i]), i)      # E[f | X_-i]
        total[i] = expect((values-given_rest)**2, range(d))/variance
    return first, total


def polynomial_case():
    law = ss.Independent([ss.Normal(0.2, 1.0), ss.Normal(-0.3, 0.8)])
    s = ss.SROM.build(ss.optimize_input_srom(law, 8, seed=1), ss.SparrowModel('polynomial'), order=2,
                      distribution=law)
    z, w = hermegauss(30)
    w = w/w.sum()
    a, b = 0.2+1.0*z, -0.3+0.8*z
    values = 1+a[:, None]+2*b[None, :]+a[:, None]**2+a[:, None]*b[None, :]+2*b[None, :]**2
    return s, tensor_indices(values, [w, w])


def linear_gaussian_case():
    mu = np.array([0.5, -1., 2.])
    sigma = np.array([[1., .6, -.3], [.6, 2., .5], [-.3, .5, 1.5]])
    beta = np.array([1., -2., .5])
    law = ss.MultivariateNormal(mu, sigma)
    anchors = law.sample(6, 2)
    s = ss.SROM.from_jets(ss.InputSROM(anchors, np.full(6, 1/6)), [np.r_[x @ beta, beta] for x in anchors],
                          order=1, distribution=law)
    variance = beta @ sigma @ beta
    precision = np.linalg.inv(sigma)
    return s, ((beta @ sigma)**2/(np.diag(sigma)*variance), beta**2/(np.diag(precision)*variance))


def linear_shapley(beta, sigma):
    """Normalized Shapley effects of beta^T X, X Gaussian: c(J) = beta_J^T Q_JJ^-1 beta_J, by enumeration."""
    d = len(beta)
    precision = np.linalg.inv(sigma)
    def cost(J):
        J = list(J)
        return float(beta[J] @ np.linalg.solve(precision[np.ix_(J, J)], beta[J])) if J else 0.
    effects = np.zeros(d)
    for i in range(d):
        rest = [j for j in range(d) if j != i]
        for size in range(d):
            for J in combinations(rest, size):
                effects[i] += factorial(size)*factorial(d-size-1)/factorial(d)*(cost(J+(i,))-cost(J))
    return effects/(beta @ sigma @ beta)


def linear_surrogate(sigma, beta, mean=None, anchors=6):
    law = ss.MultivariateNormal(np.zeros(len(beta)) if mean is None else mean, sigma)
    points = law.sample(anchors, 2)
    return ss.SROM.from_jets(ss.InputSROM(points, np.full(anchors, 1/anchors)),
                             [np.r_[x @ beta, beta] for x in points], order=1, distribution=law)


def ar_covariance(d, rho):
    t = np.arange(d)
    scale = np.linspace(1., 2., d)
    return rho**np.abs(t[:, None]-t[None])*np.outer(scale, scale)


class SobolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.poly, (cls.S, cls.T) = polynomial_case()

    def assertWithin(self, estimate, exact, se, k=4.0, slack=0.0):
        self.assertTrue(np.all(np.abs(estimate-exact) <= k*se+slack), (estimate, exact, se))

    def test_exact_polynomial_independent_inputs(self):
        r = self.poly.sobol_indices(n_samples=16384, seed=3)
        self.assertEqual((r.scheme, r.estimator, r.sampler), ("independent", "pick_freeze", "iid"))
        self.assertEqual(r.evaluations, 16384*(2+2))
        self.assertWithin(r.first_order, self.S, r.first_order_standard_error)
        self.assertWithin(r.total, self.T, r.total_standard_error)
        q = self.poly.sobol_indices(n_samples=4096, seed=3, sampler="rqmc")
        self.assertEqual(q.replicates, 8)
        self.assertWithin(q.first_order, self.S, q.first_order_standard_error)
        self.assertWithin(q.total, self.T, q.total_standard_error)
        self.assertLess(np.max(q.first_order_standard_error), np.max(r.first_order_standard_error))
        g = self.poly.sobol_indices(n_samples=100000, seed=3, estimator="rank")
        self.assertIsNone(g.total)
        self.assertEqual(g.evaluations, 100000)
        self.assertWithin(g.first_order, self.S, g.first_order_standard_error, slack=0.01)

    def test_single_cell_polynomial_with_interactions(self):
        # One anchor: the surrogate is one global polynomial; tensor Gauss-Legendre is exact.
        ranges = ((-2.5, 2.5), (-1.5, 1.5), (-1.5, 2.5))
        law = ss.Independent([ss.Uniform(lo, hi) for lo, hi in ranges])
        s = ss.SROM.build(ss.InputSROM([[0.3, -0.2, 0.4]], [1.]), ss.SparrowModel('ishigami'), order=6,
                          distribution=law)
        nodes, weights = leggauss(14)
        grids = [0.5*(lo+hi)+0.5*(hi-lo)*nodes for lo, hi in ranges]
        mesh = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
        values = s.predict(mesh).reshape(14, 14, 14)
        S, T = tensor_indices(values, [weights/2]*3)
        self.assertGreater(T[2]-S[2], 0.05)        # X3 acts almost only through its interaction with X1
        r = s.sobol_indices(n_samples=8192, seed=7, sampler="rqmc")
        self.assertWithin(r.first_order, S, r.first_order_standard_error)
        self.assertWithin(r.total, T, r.total_standard_error)

    def test_additive_function_first_order_equals_total(self):
        law = ss.Independent([ss.Uniform(-1, 1), ss.Uniform(-2, 2), ss.Uniform(0, 3)])
        s = ss.SROM.build(ss.optimize_input_srom(law, 10, seed=2), ss.SparrowModel('quadratic'), order=2,
                          distribution=law)
        r = s.sobol_indices(n_samples=4096, seed=1, sampler="rqmc")
        self.assertWithin(r.first_order, r.total, np.hypot(r.first_order_standard_error, r.total_standard_error))
        self.assertAlmostEqual(r.first_order.sum(), 1.0, delta=4*np.sqrt(np.sum(r.first_order_standard_error**2)))

    def test_dependent_gaussian_inputs(self):
        s, (S, T) = linear_gaussian_case()
        r = s.sobol_indices(n_samples=40000, seed=5)
        self.assertEqual(r.scheme, "gaussian_dependent")
        self.assertEqual(r.evaluations, 40000*(2+2*3))
        self.assertWithin(r.first_order, S, r.first_order_standard_error)
        self.assertWithin(r.total, T, r.total_standard_error)
        g = s.sobol_indices(n_samples=200000, seed=5, estimator="rank")
        self.assertWithin(g.first_order, S, g.first_order_standard_error, slack=0.01)
        diagonal = ss.MultivariateNormal([0., 1.], [[1., 0.], [0., 2.]])
        self.assertEqual(ss.dependence_scheme(diagonal), "independent")
        # Y = X1 + X2 with correlation 0.9: S_i = 0.95 > T_i = 0.05, possible only with dependence.
        law = ss.MultivariateNormal([0., 0.], [[1., .9], [.9, 1.]])
        anchors = law.sample(4, 9)
        pair = ss.SROM.from_jets(ss.InputSROM(anchors, np.full(4, .25)), [np.r_[x.sum(), 1., 1.] for x in anchors],
                                 order=1, distribution=law)
        r = pair.sobol_indices(n_samples=40000, seed=6)
        self.assertWithin(r.first_order, [0.95, 0.95], r.first_order_standard_error)
        self.assertWithin(r.total, [0.05, 0.05], r.total_standard_error)
        self.assertTrue(np.all(r.first_order > r.total))

    def test_column_lookup_matches_full_lookup(self):
        # Directional cells in 20-D: O(anchors) column/direction lookups must reproduce full lookup exactly.
        rng = np.random.default_rng(4)
        m = rng.normal(size=(20, 20))
        correlated = ss.MultivariateNormal(np.full(20, 0.3), 0.05*(m @ m.T)/20+0.02*np.eye(20))
        independent = ss.Independent([ss.Normal(0.3, 0.25)]*20)
        for law in (correlated, independent):
            inp = ss.InputSROM(law.sample(40, 1), np.full(40, 1/40))
            directions = ss.LocalPCA(variance_fraction=0.99, max_directions=2, geometry_samples=4096,
                                     max_geometry_samples=2**17, seed=2).select(inp, law)
            s = ss.SROM.build(inp, ss.SparrowModel('ridge_polynomial'), order=2, directions=directions,
                              distribution=law)
            for sampler in ("iid", "rqmc"):
                with self.subTest(scheme=ss.dependence_scheme(law), sampler=sampler):
                    full = s.sobol_indices(n_samples=1024, seed=2, sampler=sampler, replicates=2, lookup="full",
                                           batch_rows=300)
                    column = s.sobol_indices(n_samples=1024, seed=2, sampler=sampler, replicates=2, lookup="column",
                                             batch_rows=300, threads=0)
                    self.assertEqual((full.diagnostics["lookup"], column.diagnostics["lookup"]),
                                     ("full", "column_update"))
                    np.testing.assert_array_equal(column.first_order, full.first_order)
                    np.testing.assert_array_equal(column.total, full.total)
                    # The sample does not depend on the batch size; only summation rounding does.
                    one = s.sobol_indices(n_samples=1024, seed=2, sampler=sampler, replicates=2)
                    np.testing.assert_allclose(one.first_order, full.first_order, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(one.total, full.total, rtol=0, atol=1e-12)

    def test_standard_errors_are_calibrated(self):
        z = []
        for seed in range(40):
            r = self.poly.sobol_indices(n_samples=2048, seed=seed)
            z.append(np.r_[(r.first_order-self.S)/r.first_order_standard_error,
                           (r.total-self.T)/r.total_standard_error])
        self.assertGreaterEqual(np.mean(np.abs(np.array(z)) < 2), 0.85)

    def test_reproducible_and_zero_variance(self):
        a = self.poly.sobol_indices(n_samples=1024, seed=11)
        b = self.poly.sobol_indices(n_samples=1024, seed=11)
        np.testing.assert_array_equal(a.first_order, b.first_order)
        np.testing.assert_array_equal(a.total, b.total)
        law = ss.Independent([ss.Uniform(0, 1), ss.Uniform(0, 1)])
        inp = ss.InputSROM([[0.2, 0.3], [0.7, 0.8]], [.5, .5])
        flat = ss.SROM.from_jets(inp, [[3.], [3.]], order=0, distribution=law)
        r = flat.sobol_indices(n_samples=256, seed=0)
        self.assertTrue(np.all(np.isnan(r.first_order)) and np.all(np.isnan(r.total)))
        self.assertTrue(r.diagnostics["zero_variance"])

    def test_invalid_requests(self):
        for kwargs in (dict(estimator="saltelli"), dict(sampler="sobol"), dict(sampler="rqmc", n_samples=1000),
                       dict(estimator="rank", sampler="rqmc"), dict(n_samples=8), dict(backend="tpu"),
                       dict(lookup="nearest"), dict(lookup="column", backend="cuda")):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.poly.sobol_indices(**{"n_samples": 1024, **kwargs})
        bare = ss.SROM.from_jets(ss.InputSROM([[0.], [1.]], [.5, .5]), [[1.], [2.]], order=0)
        with self.assertRaisesRegex(ValueError, "distribution"):
            bare.sobol_indices(n_samples=64)

        class OtherLaw:
            dimension = 2
        with self.assertRaisesRegex(ValueError, "conditional sampling"):
            ss.dependence_scheme(OtherLaw())

    @unittest.skipUnless(CUDA, "CuPy/CUDA device unavailable")
    def test_cuda_backend_matches_cpu(self):
        cpu = self.poly.sobol_indices(n_samples=2048, seed=4)
        gpu = self.poly.sobol_indices(n_samples=2048, seed=4, backend="cuda")
        np.testing.assert_allclose(gpu.first_order, cpu.first_order, rtol=0, atol=1e-10)
        np.testing.assert_allclose(gpu.total, cpu.total, rtol=0, atol=1e-10)


class ShapleyTests(unittest.TestCase):
    def assertWithin(self, estimate, exact, se, k=4.0):
        self.assertTrue(np.all(np.abs(estimate-exact) <= k*se), (estimate, exact, se))

    def test_linear_gaussian_closed_form(self):
        beta = np.array([1., -2., .5, 1.5, -.7, .3, 1.])
        for d, rho in ((3, .6), (7, .8)):
            sigma = ar_covariance(d, rho)
            s = linear_surrogate(sigma, beta[:d], mean=np.linspace(-1, 1, d))
            exact = linear_shapley(beta[:d], sigma)
            for kwargs in ({}, {"exact_permutations": True}):
                with self.subTest(d=d, **kwargs):
                    r = s.shapley_effects(n_permutations=2048, seed=3, **kwargs)
                    self.assertEqual(r.scheme, "gaussian_dependent")
                    self.assertEqual(r.method, "exact" if kwargs else "random_permutations")
                    self.assertAlmostEqual(r.effects.sum(), 1.0, places=12)
                    self.assertWithin(r.effects, exact, r.standard_error)
        r = s.shapley_effects(n_permutations=10, seed=0)
        self.assertEqual(r.n_permutations, 14)                 # whole blocks of d rotations, at least two
        self.assertEqual(r.evaluations, 14*6*3+65536)

    def test_independent_inputs_split_interactions_equally(self):
        # Two inputs: Shapley_i = S_i + S_12/2 = (S_i + S_Ti)/2.
        poly, (S, T) = polynomial_case()
        for exact in (True, False):
            r = poly.shapley_effects(n_permutations=8192, seed=4, exact_permutations=exact)
            self.assertEqual(r.scheme, "independent")
            self.assertWithin(r.effects, (S+T)/2, r.standard_error)
        # A diagonal Gaussian is independent: effects are the variance shares.
        sigma = np.diag([1., 4., 2., .5, 3., 1.5, 2.5])
        beta = np.array([1., .5, -1., 2., .3, -.8, .6])
        s = linear_surrogate(sigma, beta)
        r = s.shapley_effects(n_permutations=1024, seed=5)
        self.assertEqual((r.scheme, r.method), ("independent", "random_permutations"))
        self.assertWithin(r.effects, beta**2*np.diag(sigma)/(beta**2 @ np.diag(sigma)), r.standard_error)

    def test_standard_errors_are_calibrated(self):
        sigma = ar_covariance(4, .7)
        beta = np.array([1., -1., .5, 2.])
        s, exact = linear_surrogate(sigma, beta), linear_shapley(beta, sigma)
        z = []
        for seed in range(30):
            for kwargs in ({}, {"exact_permutations": True}):
                r = s.shapley_effects(n_permutations=256, seed=seed, n_variance=4096, **kwargs)
                z.append((r.effects-exact)/r.standard_error)
        self.assertGreaterEqual(np.mean(np.abs(np.array(z)) < 2), 0.85)

    def test_reproducible_and_batch_invariant(self):
        s = linear_surrogate(ar_covariance(7, .5), np.arange(1., 8.))
        for kwargs in ({}, {"exact_permutations": True}):
            a = s.shapley_effects(n_permutations=70, seed=9, n_variance=1000, **kwargs)
            b = s.shapley_effects(n_permutations=70, seed=9, n_variance=1000, batch_rows=37, threads=0, **kwargs)
            # Same sample; BLAS block sizes may change the last bit.
            np.testing.assert_allclose(a.effects, b.effects, rtol=0, atol=1e-13)
            np.testing.assert_allclose(a.standard_error, b.standard_error, rtol=1e-10)
            np.testing.assert_array_equal(a.effects, s.shapley_effects(n_permutations=70, seed=9, n_variance=1000,
                                                                       **kwargs).effects)
        law = ss.Independent([ss.Uniform(0, 1), ss.Uniform(0, 1)])
        flat = ss.SROM.from_jets(ss.InputSROM([[0.2, 0.3], [0.7, 0.8]], [.5, .5]), [[3.], [3.]], order=0,
                                 distribution=law)
        r = flat.shapley_effects(n_permutations=16, n_variance=64)
        self.assertTrue(np.all(np.isnan(r.effects)) and r.diagnostics["zero_variance"])
        line = ss.SROM.from_jets(ss.InputSROM([[0.], [1.]], [.5, .5]), [[0., 2.], [2., 2.]], order=1,
                                 distribution=ss.Independent([ss.Normal(0., 1.)]))
        for exact in (True, False):
            np.testing.assert_array_equal(line.shapley_effects(n_permutations=4, exact_permutations=exact).effects,
                                          [1.])

    def test_invalid_requests(self):
        s = linear_surrogate(ar_covariance(3, .5), np.ones(3))
        for kwargs in (dict(n_inner=1), dict(n_permutations=1), dict(exact_permutations="auto"),
                       dict(n_outer=1, exact_permutations=True), dict(backend="tpu"), dict(n_variance=4)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                s.shapley_effects(**kwargs)
        big = linear_surrogate(np.eye(13), np.ones(13), anchors=2)
        with self.assertRaisesRegex(ValueError, "2\\^d subsets"):
            big.shapley_effects(n_permutations=26, exact_permutations=True)
        bare = ss.SROM.from_jets(ss.InputSROM([[0.], [1.]], [.5, .5]), [[1.], [2.]], order=0)
        with self.assertRaisesRegex(ValueError, "distribution"):
            bare.shapley_effects()

    @unittest.skipUnless(CUDA, "CuPy/CUDA device unavailable")
    def test_cuda_backend_matches_cpu(self):
        s = linear_surrogate(ar_covariance(7, .6), np.arange(1., 8.))
        cpu = s.shapley_effects(n_permutations=70, seed=2, n_variance=2048)
        gpu = s.shapley_effects(n_permutations=70, seed=2, n_variance=2048, backend="cuda")
        np.testing.assert_allclose(gpu.effects, cpu.effects, rtol=0, atol=1e-10)


class ModelIndexTests(unittest.TestCase):
    def test_model_functions_use_the_same_estimators(self):
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        ishigami = lambda x: np.sin(x[:, 0])+7*np.sin(x[:, 1])**2+.1*x[:, 2]**4*np.sin(x[:, 0])
        r = ss.model_sobol_indices(ishigami, law, n_samples=2**14, seed=1, sampler="rqmc")
        assert_allclose(r.first_order, [.3139051911, .4424111448, 0.], atol=2e-3)
        assert_allclose(r.total, [.5575888552, .4424111448, .2436836641], atol=2e-3)
        self.assertEqual(r.diagnostics["lookup"], "full")
        s, (S, T) = linear_gaussian_case()
        beta = np.array([1., -2., .5])
        model = ss.model_sobol_indices(lambda x: x @ beta, s.distribution, n_samples=40000, seed=5)
        surrogate = s.sobol_indices(n_samples=40000, seed=5, lookup="full")
        assert_allclose(model.first_order, surrogate.first_order, rtol=0, atol=1e-10)   # same draws, exact surrogate
        shapley = ss.model_shapley_effects(lambda x: x @ beta, s.distribution, n_permutations=2048, seed=3)
        self.assertAlmostEqual(shapley.effects.sum(), 1.)
        for kwargs in (dict(lookup="column"), dict(backend="cuda"), dict(threads=2)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ss.model_sobol_indices(ishigami, law, n_samples=64, **kwargs)
        with self.assertRaises(ValueError):
            ss.model_sobol_indices(lambda x: np.zeros(1), law, n_samples=64)


if __name__ == "__main__":
    unittest.main()
