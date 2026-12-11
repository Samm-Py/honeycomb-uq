"""Stratified final moments: unbiasedness, calibrated errors, and where they beat IID."""
import unittest
import numpy as np
from numpy.testing import assert_array_equal
import honeycomb_uq as ss

MEAN, VARIANCE = 3.56, 14.69       # the correlated quadratic under its Gaussian law


def quadratic_surrogate():
    law = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
    inp = ss.optimize_input_srom(law, 8, seed=11, max_seconds=None)
    return ss.SROM.build(inp, ss.SparrowModel('polynomial'), order=2, distribution=law)


class StratifiedMomentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = quadratic_surrogate()

    def test_exact_polynomial_moments_for_each_allocation(self):
        for allocation in ("neyman", "proportional", "equal"):
            with self.subTest(allocation=allocation):
                e = self.s.moments(n_samples=20000, orders=(0, 1, 2), seed=5, allocation=allocation,
                                   sampler="stratified")
                self.assertEqual(e.sampler, "stratified")
                self.assertLess(abs(e.mean-MEAN), 4*e.mean_standard_error)
                self.assertLess(abs(e.variance-VARIANCE), 4*e.variance_standard_error)
                self.assertLess(abs(e.raw_moments[2]-(VARIANCE+MEAN**2)), 4*e.raw_moment_standard_errors[2])
                self.assertEqual((e.raw_moments[0], e.raw_moment_standard_errors[0]), (1.0, 0.0))
                draws = e.diagnostics["draws_per_cell"]
                self.assertEqual(sum(draws), e.n_samples)
                self.assertEqual(e.n_samples, 20000)
                self.assertGreaterEqual(min(draws), 32)
                self.assertTrue(np.all(e.cell_counts <= np.array(draws)))
                self.assertLess(abs(e.diagnostics["mass_sum_minus_one"]), 4*e.diagnostics["mass_sum_standard_error"])

    def test_standard_errors_are_calibrated(self):
        z = []
        for seed in range(30):
            e = self.s.moments(n_samples=4000, orders=(1,), seed=seed, sampler="stratified")
            z.append([(e.mean-MEAN)/e.mean_standard_error, (e.variance-VARIANCE)/e.variance_standard_error])
        z = np.abs(np.array(z))
        self.assertGreaterEqual(np.mean(z[:, 0] < 2), 0.85)
        self.assertGreaterEqual(np.mean(z[:, 1] < 2), 0.85)

    def test_reproducible_and_independent_of_iid_path(self):
        a = self.s.moments(n_samples=5000, orders=(1, 2), seed=9, sampler="stratified")
        b = self.s.moments(n_samples=5000, orders=(1, 2), seed=9, sampler="stratified")
        self.assertEqual((a.mean, a.variance, a.raw_moments), (b.mean, b.variance, b.raw_moments))
        assert_array_equal(a.cell_counts, b.cell_counts)
        i = self.s.moments(n_samples=5000, orders=(1, 2), seed=9)          # IID is the default
        self.assertEqual(i.sampler, "iid")
        self.assertEqual(i.cell_counts.sum(), 5000)
        self.assertIsNone(i.variance_standard_error)
        self.assertGreater(i.raw_moment_standard_errors[2], 0)

    def test_tail_dominated_statistic_benefits(self):
        # exp(X) under a standard normal: the second moment is driven by the tail cells.
        law = ss.Independent([ss.Normal(0, 1)])
        inp = ss.InputSROM([[-3.], [-1.6], [-.9], [-.4], [0.], [.3], [1.5], [3.5]], [1/8]*8)
        s = ss.SROM.build(inp, ss.SparrowModel('exp'), order=4, distribution=law)
        stratified = np.mean([s.moments(n_samples=20000, orders=(2,), seed=k, sampler="stratified")
                              .raw_moment_standard_errors[2]
                              for k in range(3)])
        iid = np.mean([s.moments(n_samples=20000, orders=(2,), seed=k, sampler="iid").raw_moment_standard_errors[2]
                       for k in range(3)])
        self.assertLess(stratified, 0.6*iid)     # measured efficiency gain near 8.7x in variance

    def test_invalid_requests(self):
        with self.assertRaises(ValueError):
            self.s.moments(n_samples=100, min_cell_draws=32, sampler="stratified")  # fewer draws than 8 cells need
        with self.assertRaises(ValueError):
            self.s.moments(n_samples=5000, allocation="optimal", sampler="stratified")
        with self.assertRaises(ValueError):
            self.s.moments(n_samples=5000, sampler="sobol")
        with self.assertRaises(ValueError):
            self.s.moments(n_samples=5000, seed=None, sampler="stratified")


if __name__ == "__main__":
    unittest.main()
