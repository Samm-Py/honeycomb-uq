"""Input families: parameter conventions, moment constructors, joint behavior, and use downstream."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from scipy import stats
import honeycomb_uq as ss


def fin_case_2():
    """The thermal-fin Case 2 law (THERMAL_FIN.md): lognormal, symmetric triangular, and uniform inputs."""
    uniform = lambda mean, cv: ss.Uniform(mean*(1-cv*np.sqrt(3)), mean*(1+cv*np.sqrt(3)))
    return ss.Independent([ss.Lognormal.from_mean_cv(7.1, .2), ss.Lognormal.from_mean_cv(580, .2),
                           ss.Lognormal.from_mean_cv(4430, .2), ss.Lognormal.from_mean_cv(114, .2),
                           ss.Triangular.symmetric(283, 2.83), uniform(389, .2), uniform(.051, .2)])


def steel_column():
    """The steel column function's law (VLSE; Kuschel and Rackwitz 1997): lognormal, normal, Gumbel and Weibull."""
    lognormal, gumbel = ss.Lognormal.from_mean_std, ss.Gumbel.from_mean_std
    return ss.Independent([lognormal(400., 35.), ss.Normal(5e5, 5e4), gumbel(6e5, 9e4), gumbel(6e5, 9e4),
                           lognormal(300., 3.), lognormal(20., 2.), lognormal(300., 5.), ss.Normal(30., 10.),
                           ss.Weibull.from_mean_std(2.1e5, 4200.)])


class FamilyTests(unittest.TestCase):
    def test_parameter_conventions(self):
        # Lognormal parameters describe log X (the Borehole UQ variant's r ~ Lognormal(7.71, 1.0056)).
        r = ss.Lognormal(7.71, 1.0056)
        self.assertAlmostEqual(r.scipy.mean(), np.exp(7.71+1.0056**2/2))
        self.assertEqual(r.bounds, (0., np.inf))
        k = ss.Lognormal.from_mean_cv(7.1, .2)                       # fin Case 2: arithmetic mean and CV
        self.assertAlmostEqual(k.scipy.mean(), 7.1)
        self.assertAlmostEqual(k.scipy.std()/k.scipy.mean(), .2)
        assert_allclose([k.log_mean, k.log_std], [np.log(7.1)-np.log(1.04)/2, np.sqrt(np.log(1.04))])
        self.assertEqual(ss.Lognormal.from_mean_std(7.1, 1.42), k)
        g = ss.Gamma.from_mean_std(3., 1.5)
        self.assertEqual((g.shape, g.scale), (4., .75))
        assert_allclose([g.scipy.mean(), g.scipy.std()], [3., 1.5])
        self.assertAlmostEqual(ss.Exponential(2.).scipy.mean(), 2.)
        b = ss.Beta.from_mean_std(.3, .1, -1., 2.)
        assert_allclose([b.scipy.mean(), b.scipy.std()], [.3, .1])
        self.assertEqual(b.bounds, (-1., 2.))
        t = ss.Triangular.symmetric(283, 2.83)                       # fin Case 2, the paper's symmetric law
        assert_allclose([t.lower, t.mode, t.upper], [283-np.sqrt(6)*2.83, 283, 283+np.sqrt(6)*2.83])
        assert_allclose([t.scipy.mean(), t.scipy.std()], [283, 2.83])
        skewed = ss.Triangular(0., .2, 1.)                           # no symmetry assumed in general
        assert_allclose(skewed.scipy.mean(), 0.4)
        self.assertFalse(hasattr(ss.Triangular, "from_mean_std"))
        load = ss.Gumbel.from_mean_std(6e5, 9e4)                     # the steel column's variable loads
        assert_allclose([load.scipy.mean(), load.scipy.std()], [6e5, 9e4])
        assert_allclose(load.scale, 9e4*np.sqrt(6)/np.pi)
        self.assertEqual(load.bounds, (-np.inf, np.inf))
        self.assertGreater(load.scipy.stats(moments="s"), 1.)          # right-skewed: maxima
        modulus = ss.Weibull.from_mean_std(2.1e5, 4200.)             # the steel column's Young's modulus
        assert_allclose([modulus.scipy.mean(), modulus.scipy.std()], [2.1e5, 4200.], rtol=1e-10)
        self.assertAlmostEqual(modulus.shape, 63.4, delta=.05)
        self.assertEqual(modulus.bounds, (0., np.inf))
        exponential = ss.Weibull.from_mean_std(2., 2.)              # coefficient of variation 1: shape 1
        assert_allclose([exponential.shape, exponential.scale], [1., 2.], rtol=1e-10)
        for cv in (.01, .3, 2.):
            w = ss.Weibull.from_mean_std(5., 5.*cv)
            assert_allclose([w.scipy.mean(), w.scipy.std()], [5., 5.*cv], rtol=1e-9)

    def test_invalid_parameters(self):
        for build in (lambda: ss.Lognormal(0., 0.), lambda: ss.Lognormal(np.inf, 1.),
                      lambda: ss.Lognormal.from_mean_cv(-1., .2), lambda: ss.Gamma(0., 1.),
                      lambda: ss.Gamma.from_mean_std(1., -1.), lambda: ss.Exponential(-2.),
                      lambda: ss.Beta(1., 0.), lambda: ss.Beta(1., 1., 2., 1.),
                      lambda: ss.Beta.from_mean_std(.5, .6), lambda: ss.Beta.from_mean_std(1.5, .1),
                      lambda: ss.Triangular(0., 2., 1.), lambda: ss.Triangular(1., 1., 1.),
                      lambda: ss.Triangular.symmetric(0., 0.), lambda: ss.Gumbel(0., 0.),
                      lambda: ss.Gumbel(np.inf, 1.), lambda: ss.Gumbel.from_mean_std(1., -1.),
                      lambda: ss.Weibull(0., 1.), lambda: ss.Weibull(1., -1.),
                      lambda: ss.Weibull.from_mean_std(-1., 1.), lambda: ss.Weibull.from_mean_std(1., 0.)):
            with self.assertRaises(ValueError):
                build()
        with self.assertRaisesRegex(ValueError, "Lognormal"):
            ss.Independent([stats.norm()])

    def test_joint_interfaces(self):
        law = fin_case_2()
        x = law.sample(200000, 3)
        self.assertEqual(x.shape, (200000, 7))
        self.assertTrue(np.all(law.contains(x)))
        means = np.array([m.scipy.mean() for m in law.marginals])
        assert_allclose(x.mean(axis=0), means, rtol=5e-3)
        assert_allclose(law.raw_moments([1])[:, 0], means)
        expected = sum(m.scipy.logpdf(x[:5, a]) for a, m in enumerate(law.marginals))
        assert_allclose(law.logpdf(x[:5]), expected)
        u = np.random.default_rng(1).random((4, 7))
        assert_allclose(law.transform_uniform(u), np.column_stack([m.scipy.ppf(u[:, a])
                                                                  for a, m in enumerate(law.marginals)]))
        self.assertFalse(law.contains(np.r_[-1., x[0, 1:]]))         # a negative conductivity is outside
        # Absolute moments: exact for nonnegative laws and even orders, integrated otherwise.
        mixed = ss.Independent([ss.Normal(.5, 1.), ss.Uniform(-1., 3.), ss.Lognormal(0., .5)])
        z = mixed.sample(400000, 2)
        assert_allclose(mixed.absolute_moments([1, 2, 3]),
                        np.stack([np.mean(np.abs(z)**q, axis=0) for q in (1, 2, 3)], axis=1), rtol=2e-2)
        self.assertTrue(np.all(mixed.absolute_moments([1, 3]) > 0))

    def test_steel_column_law(self):
        law = steel_column()
        x = law.sample(400000, 5)
        self.assertTrue(np.all(law.contains(x)))
        means = np.array([m.scipy.mean() for m in law.marginals])
        stds = np.array([m.scipy.std() for m in law.marginals])
        assert_allclose((x.mean(axis=0)-means)/stds, 0., atol=4/np.sqrt(len(x)))
        assert_allclose(law.raw_moments([1])[:, 0], means)
        u = np.random.default_rng(3).random((4, 9))
        assert_allclose(law.transform_uniform(u), np.column_stack([m.scipy.ppf(u[:, a])
                                                                  for a, m in enumerate(law.marginals)]))
        self.assertFalse(law.contains(np.r_[x[0, :8], -1.]))          # a negative modulus is outside
        anchors = ss.coverage_anchors(law, 19, seed=0, locality_warning=None)
        self.assertTrue(np.all(law.contains(anchors.support)))
        surrogate = ss.SROM.from_jets(anchors, [[1.]]*19, order=0, distribution=law)
        path = Path(tempfile.mkdtemp())/"steel_column.srom"
        surrogate.save(path)
        self.assertEqual(ss.SROM.load(path).distribution.marginals, law.marginals)

    def test_downstream_use(self):
        law = fin_case_2()
        inp = ss.optimize_input_srom(law, 32, seed=1)
        self.assertTrue(np.all(law.contains(inp.support)))
        # Natural scales keep the large-unit inputs (rho ~ 4430, Cp ~ 580) from swamping the fit.
        for a, marginal in enumerate(law.marginals):
            mean = inp.probabilities @ inp.support[:, a]
            self.assertLess(abs(mean-marginal.scipy.mean())/marginal.scipy.std(), 0.25, a)
        # A surrogate on a lognormal input: statistics, Sobol indices, and saving.
        small = ss.Independent([ss.Lognormal.from_mean_cv(1., .2), ss.Gamma.from_mean_std(2., .5)])
        anchors = ss.optimize_input_srom(small, 6, seed=2)
        surrogate = ss.SROM.from_jets(anchors, [np.r_[x @ [1., 2.], 1., 2.] for x in anchors.support], order=1,
                                      distribution=small)
        self.assertAlmostEqual(surrogate.moments(n_samples=200000, seed=4).mean, 1.+4., delta=0.02)
        indices = surrogate.sobol_indices(n_samples=8192, seed=1)
        self.assertEqual(indices.scheme, "independent")
        variance = np.array([.2**2, 4*.5**2])
        assert_allclose(indices.first_order, variance/variance.sum(), atol=5*indices.first_order_standard_error.max())
        with self.assertRaises(ValueError):
            surrogate.predict([[-0.1, 1.]])                           # outside the lognormal support
        path = Path(tempfile.mkdtemp())/"lognormal.srom"
        surrogate.save(path)
        loaded = ss.SROM.load(path)
        self.assertEqual(loaded.distribution.marginals, small.marginals)
        fin_surrogate = ss.SROM.from_jets(inp, [[1.]]*32, order=0, distribution=law)
        fin_surrogate.save(path)
        self.assertEqual(ss.SROM.load(path).distribution.marginals, law.marginals)


if __name__ == "__main__":
    unittest.main()
