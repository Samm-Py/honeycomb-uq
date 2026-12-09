"""Output CDFs and quantiles: exact laws, interval coverage, atoms, sample ends, and diagnostics."""
import unittest
from fractions import Fraction
from math import ceil
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats
import sparrow_srom as ss

try:
    import cupy  # noqa: F401
    cupy.cuda.runtime.getDeviceCount()
    CUDA = True
except Exception:
    CUDA = False


def gaussian_case():
    """A linear surrogate of correlated Gaussians: the output is N(beta^T mu, beta^T Sigma beta)."""
    mu = np.array([0.5, -1., 2.])
    sigma = np.array([[1., .6, -.3], [.6, 2., .5], [-.3, .5, 1.5]])
    beta = np.array([1., -2., .5])
    law = ss.MultivariateNormal(mu, sigma)
    anchors = law.sample(6, 2)
    s = ss.SROM.from_jets(ss.InputSROM(anchors, np.full(6, 1/6)), [np.r_[x @ beta, beta] for x in anchors],
                          order=1, distribution=law)
    return s, stats.norm(beta @ mu, np.sqrt(beta @ sigma @ beta))


def exp_case():
    law = ss.Independent([ss.Normal(0, 1)])
    inp = ss.InputSROM([[-3.], [-1.6], [-.9], [-.4], [0.], [.3], [1.5], [3.5]], [1/8]*8)
    return law, inp


class OutputDistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.truth = gaussian_case()

    def test_gaussian_output_iid_and_rqmc(self):
        thresholds = self.truth.ppf([0.001, 0.02, 0.5, 0.97, 0.999])
        for sampler, n in (("iid", 200000), ("rqmc", 2**14)):
            with self.subTest(sampler=sampler):
                r = self.s.output_distribution(n, thresholds=thresholds, seed=4, sampler=sampler)
                exact_cdf = self.truth.cdf(thresholds)
                self.assertTrue(np.all(np.abs(r.cdf-exact_cdf) <= 4*np.maximum(r.cdf_standard_error, 1/n)))
                half = np.diff(r.cdf_interval, axis=1).ravel()/2
                self.assertTrue(np.all(np.abs(r.cdf-exact_cdf) <= 2*half))
                exact_q = self.truth.ppf(r.probabilities)
                q_half = np.diff(r.quantile_interval, axis=1).ravel()/2
                self.assertTrue(np.all(np.abs(r.quantiles-exact_q) <= 2*q_half), (r.quantiles, exact_q, q_half))
                self.assertAlmostEqual(r.mean, self.truth.mean(), delta=5*r.mean_standard_error)
                self.assertAlmostEqual(r.variance, self.truth.var(), delta=0.02*self.truth.var())
                self.assertEqual(r.evaluations, n*(8 if sampler == "rqmc" else 1))
                self.assertEqual(r.band is None, sampler == "rqmc")
        # RQMC is far more precise here (3-D, smooth): compare median quantile interval widths.
        iid = self.s.output_distribution(2**14*8, seed=4)
        rqmc = self.s.output_distribution(2**14, seed=4, sampler="rqmc")
        self.assertLess(np.median(np.diff(rqmc.quantile_interval)), np.median(np.diff(iid.quantile_interval)))

    def test_iid_statistics_are_exact_for_the_sample(self):
        r = self.s.output_distribution(5000, thresholds=[0., 3.5], probabilities=[0.07, 0.5, 0.93], seed=8)
        y = np.sort(self.s.predict(ss.output._iid_rows(self.s.distribution,
                                                      np.random.default_rng(np.random.SeedSequence([8, 6])), 5000)))
        assert_array_equal(r._pooled, y)
        # Inverse-CDF order statistic X_(k), k = ceil(n p) in exact arithmetic. (NumPy's "inverted_cdf"
        # rounds 5000*0.07 = 350.00000000000006 up and returns X_(351).)
        ranks = [ceil(Fraction(str(p))*5000) for p in (0.07, 0.5, 0.93)]
        assert_array_equal(r.quantiles, y[np.array(ranks)-1])
        assert_array_equal(r.cdf, [np.mean(y <= 0.), np.mean(y <= 3.5)])
        k = np.array([np.sum(y <= 0.), np.sum(y <= 3.5)])
        assert_allclose(r.cdf_interval[:, 0], stats.beta.ppf(.025, k, 5000-k+1))
        assert_allclose(r.cdf_interval[:, 1], stats.beta.ppf(.975, k+1, 5000-k))
        self.assertAlmostEqual(r.band, np.sqrt(np.log(2/.05)/(2*5000)))
        # Order-statistic interval: P(l <= Binomial(n, p) <= u-1) >= 0.95 with the chosen l and u.
        lo, hi = r.quantile_interval[1]
        l, u = np.searchsorted(y, lo, side="left")+1, np.searchsorted(y, hi, side="left")+1
        self.assertGreaterEqual(stats.binom.cdf(u-1, 5000, .5)-stats.binom.cdf(l-1, 5000, .5), .95)
        # Batch size and threads change nothing.
        other = self.s.output_distribution(5000, thresholds=[0., 3.5], probabilities=[0.07, 0.5, 0.93], seed=8,
                                           batch_size=777, threads=0)
        assert_array_equal(other.quantiles, r.quantiles)
        assert_array_equal(other.quantile_interval, r.quantile_interval)
        assert_array_equal(other.cdf, r.cdf)
        # Later queries reproduce the record.
        cdf, se, interval = r.cdf_at([0., 3.5])
        assert_array_equal(cdf, r.cdf)
        assert_array_equal(interval, r.cdf_interval)
        q, q_interval = r.quantile_at([0.07, 0.5, 0.93])
        assert_array_equal(q, r.quantiles)
        assert_array_equal(q_interval, r.quantile_interval)

    def test_intervals_cover(self):
        level, threshold = 0.02, self.truth.ppf(0.02)
        hits = {"iid_cdf": [], "iid_q": [], "rqmc_cdf": [], "rqmc_q": []}
        for seed in range(40):
            r = self.s.output_distribution(2000, thresholds=[threshold], probabilities=[level], seed=seed)
            hits["iid_cdf"].append(r.cdf_interval[0, 0] <= level <= r.cdf_interval[0, 1])
            hits["iid_q"].append(r.quantile_interval[0, 0] <= threshold <= r.quantile_interval[0, 1])
            r = self.s.output_distribution(1024, thresholds=[threshold], probabilities=[level], seed=seed,
                                           sampler="rqmc")
            hits["rqmc_cdf"].append(r.cdf_interval[0, 0] <= level <= r.cdf_interval[0, 1])
            hits["rqmc_q"].append(r.quantile_interval[0, 0] <= threshold <= r.quantile_interval[0, 1])
        for name, values in hits.items():
            self.assertGreaterEqual(np.mean(values), 0.85, name)

    def test_atoms_and_sample_ends(self):
        # Order-0 cells: the output is discrete, with atoms 3 and 5 of mass near 0.4 and 0.6.
        law = ss.Independent([ss.Uniform(0, 1)])
        s = ss.SROM.from_jets(ss.InputSROM([[0.2], [0.6]], [.5, .5]), [[3.], [5.]], order=0, distribution=law)
        r = s.output_distribution(4000, thresholds=[2.9, 3., 4., 5.], probabilities=[0.1, 0.39, 0.41, 0.9], seed=2)
        self.assertEqual(r.cdf[0], 0.)
        self.assertEqual(r.cdf[1], r.cdf[2])                   # the atom at 3 is included at y = 3
        self.assertEqual(r.cdf[3], 1.)
        self.assertAlmostEqual(r.cdf[1], 0.4, delta=4*r.cdf_standard_error[1])
        assert_array_equal(r.quantiles, [3., 3., 5., 5.])
        self.assertTrue(np.all((r.quantile_interval[:, 0] <= r.quantiles) & (r.quantiles <= r.quantile_interval[:, 1])))
        self.assertGreater(r.cdf_interval[0, 1], 0.)           # zero events still leave a positive upper end
        self.assertLess(r.cdf_interval[3, 0], 1.)
        q, interval = r.quantile_at([1e-5, 1-1e-5])            # beyond 1/n: open ends
        self.assertEqual(interval[0, 0], -np.inf)
        self.assertEqual(interval[1, 1], np.inf)
        rqmc = s.output_distribution(1024, probabilities=[0.39, 0.41], seed=2, sampler="rqmc")
        assert_array_equal(rqmc.quantiles, [3., 5.])

    def test_tail_cells_and_order_selection(self):
        law, inp = exp_case()
        s = ss.SROM.build(inp, ss.SparrowModel('exp'), order=ss.StagedOrder(max_order=6, atol=1e-8, rtol=0, seed=2),
                          distribution=law)
        r = s.output_distribution(20000, seed=3)
        tails = r.diagnostics["tail_cells"]
        self.assertEqual(set(tails), {"lower", "upper"})
        upper = tails["upper"]
        self.assertEqual(upper["level"], 0.99)
        self.assertEqual(upper["points"], int(np.sum(r._pooled >= r.quantiles[-1])))
        self.assertEqual(sum(c["count"] for c in upper["cells"]), upper["points"])
        self.assertEqual(upper["cells"][0]["cell"], 7)          # exp grows fastest in the right-most cell
        statuses = s.order_selection.statuses
        for side in tails.values():
            for c in side["cells"]:
                self.assertEqual((c["order"], c["status"]), (s.orders[c["cell"]], statuses[c["cell"]]))
            self.assertEqual(side["not_resolved"], [c["cell"] for c in side["cells"] if c["status"] != "resolved"])
        assert_array_equal(r.diagnostics["cell_counts"], np.bincount(s.assign(
            ss.output._iid_rows(law, np.random.default_rng(np.random.SeedSequence([3, 6])), 20000)).astype(int),
            minlength=8))
        plain = self.s.output_distribution(1000, probabilities=[0.5, 0.9])
        self.assertEqual(set(plain.diagnostics["tail_cells"]), {"upper"})
        self.assertNotIn("status", plain.diagnostics["tail_cells"]["upper"]["cells"][0])
        self.assertIsNone(plain.diagnostics["tail_cells"]["upper"]["not_resolved"])

    def test_prepared_points_and_dropped_sample(self):
        x = self.s.distribution.sample(3000, 5)
        prepared = self.s.prepare(x)
        r = prepared.output_distribution(self.s, thresholds=[1.], probabilities=[0.25, 0.75])
        y = np.sort(self.s.predict(x))
        assert_array_equal(r.quantiles, np.quantile(y, [0.25, 0.75], method="inverted_cdf"))
        self.assertEqual((r.sampler, r.seed, r.evaluations), ("prepared", None, 3000))
        lean = self.s.output_distribution(1000, keep_sample=False)
        self.assertFalse(lean.sample_kept)
        with self.assertRaisesRegex(ValueError, "keep_sample"):
            lean.cdf_at(0.)
        with self.assertRaisesRegex(ValueError, "keep_sample"):
            lean.quantile_at(0.5)

    def test_invalid_requests(self):
        for kwargs in (dict(sampler="stratified"), dict(sampler="rqmc", n_samples=1000), dict(replicates=4),
                       dict(sampler="rqmc", n_samples=1024, replicates=1), dict(probabilities=[0.]),
                       dict(probabilities=[1.]), dict(thresholds=[np.nan]), dict(confidence=1.),
                       dict(backend="tpu"), dict(n_samples=1)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.s.output_distribution(**{"n_samples": 1000, **kwargs})
        bare = ss.SROM.from_jets(ss.InputSROM([[0.], [1.]], [.5, .5]), [[1.], [2.]], order=0)
        with self.assertRaisesRegex(ValueError, "distribution"):
            bare.output_distribution(100)

    @unittest.skipUnless(CUDA, "CuPy/CUDA device unavailable")
    def test_cuda_backend_matches_cpu(self):
        cpu = self.s.output_distribution(4096, thresholds=[0., 3.], seed=6)
        gpu = self.s.output_distribution(4096, thresholds=[0., 3.], seed=6, backend="cuda")
        assert_array_equal(gpu.cdf, cpu.cdf)
        assert_allclose(gpu.quantiles, cpu.quantiles, rtol=0, atol=1e-12)
        assert_array_equal(gpu.diagnostics["cell_counts"], cpu.diagnostics["cell_counts"])


if __name__ == "__main__":
    unittest.main()
