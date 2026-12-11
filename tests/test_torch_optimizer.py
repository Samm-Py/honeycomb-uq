"""Optional compiled backend: changing data, numerical edges, and solver exits."""
import importlib.util
from itertools import product
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import honeycomb_uq as ss
from honeycomb_uq.optimizer import _SmoothObjective

torch = None
if importlib.util.find_spec("torch") is not None:
    import torch
CUDA = torch is not None and torch.cuda.is_available()


class OptionalBackendTests(unittest.TestCase):
    def test_default_import_does_not_load_torch(self):
        subprocess.run([sys.executable, "-c", "import sys; import honeycomb_uq as ss; "
                        "ss.optimize_input_srom(ss.Independent([ss.Normal(0, 1)]), 3); "
                        "assert 'torch' not in sys.modules"], check=True)

    def test_unknown_backend_rejected(self):
        with self.assertRaisesRegex(ValueError, "objective_backend"):
            ss.optimize_input_srom(ss.Independent([ss.Normal(0, 1)]), 2,
                                   objective_backend="unknown")

    @unittest.skipIf(CUDA, "requires unavailable CUDA")
    def test_unavailable_backend_fails_explicitly(self):
        with self.assertRaisesRegex((ImportError, RuntimeError), "CUDA"):
            ss.optimize_input_srom(ss.Independent([ss.Normal(0, 1)]), 2,
                                   objective_backend="torch-cuda")


@unittest.skipUnless(CUDA, "requires optional CUDA-enabled PyTorch")
class CompiledObjectiveTests(unittest.TestCase):
    def test_large_fit_automatically_uses_gpu_and_spg(self):
        law = ss.MultivariateNormal(np.zeros(120), np.eye(120))
        fit = ss.optimize_input_srom(law, 256, max_iterations=30, max_evaluations=100)
        self.assertEqual(fit.diagnostics["requested_objective_backend"], "auto")
        self.assertEqual(fit.diagnostics["objective_backend"], "torch-cuda")
        self.assertEqual(fit.diagnostics["probability_method"], "spg")
        self.assertIsNone(fit.diagnostics["objective_backend_fallback"])
        self.assertGreater(fit.diagnostics["probability_iterations"], 0)
        self.assertLess(fit.diagnostics["objective"], fit.diagnostics["initial_objective"])

    def check(self, obj, z):
        from honeycomb_uq._torch_objective import TorchObjective
        backend = TorchObjective(obj)
        value, gradient = backend.evaluate(z)
        expected, reference = obj.evaluate(z)
        assert_allclose(value, expected, rtol=5e-11, atol=5e-11)
        assert_allclose(gradient, reference, rtol=5e-11, atol=5e-11)
        return backend

    def test_data_changes_reuse_graph_without_stale_constants(self):
        from torch._dynamo.utils import counters
        rng = np.random.default_rng(53)
        compiled = None
        for k, mean, orders, weights in ((7, 0., (1, 2, 3, 5), (.7, .2, 1.3)),
                                        (7, .4, (1, 3, 4, 6), (.2, .8, .6)),
                                        (11, -.3, (1, 2, 3, 5), (.3, .9, .7))):
            law = ss.MultivariateNormal(np.full(3, mean), np.eye(3)*(1+abs(mean)))
            obj = _SmoothObjective(law, k, orders, law.quantiles(np.linspace(.01, .99, 9)),
                                   np.full(3, .15+abs(mean)), weights,
                                   {"cdf": rng.uniform(.5, 2, (3, 9)),
                                    "moments": rng.uniform(.5, 2, (3, 4)),
                                    "cross": rng.uniform(.5, 2, 3)})
            x = rng.normal(size=(k, 3))*.4
            x[0] = 0.  # Exercise odd powers and powers at zero.
            z = np.r_[x.ravel(), 0., rng.dirichlet(np.ones(k-1))]
            before = counters["stats"]["unique_graphs"]
            backend = self.check(obj, z)
            if compiled is not None:
                self.assertIs(backend.kernel, compiled)
                if k == 7:
                    self.assertEqual(before, counters["stats"]["unique_graphs"])
            compiled = backend.kernel
            # Independent finite differences for location and probability derivatives.
            value, gradient = backend.evaluate(z)
            for j in (0, 4, len(z)-1):
                plus, minus = z.copy(), z.copy()
                plus[j] += 1e-6; minus[j] -= 1e-6
                fd = (backend.evaluate(plus)[0]-backend.evaluate(minus)[0])/2e-6
                assert_allclose(gradient[j], fd, rtol=2e-5, atol=2e-7)

    def test_disabled_statistics_and_single_dimension(self):
        for d, weights in ((1, (.7, .2, 1.3)), (3, (1., 0., 1.)), (3, (0., 0., 1.))):
            law = ss.MultivariateNormal(np.zeros(d), np.eye(d))
            obj = _SmoothObjective(law, 7, (1, 2), law.quantiles(np.linspace(.01, .99, 9)),
                                   np.full(d, .2), weights)
            z = np.r_[np.random.default_rng(8).normal(size=(7, d)).ravel(), np.full(7, 1/7)]
            self.check(obj, z)
        law = ss.Independent([ss.Normal(0, 1)]*2)
        obj = _SmoothObjective(law, 2, (1,), np.zeros((2, 2)), np.ones(2), (0., 1., 0.))
        backend = self.check(obj, np.r_[1e160, 1e160, -1e160, -1e160, .5, .5])
        assert_allclose(backend.evaluate(np.r_[1e160, 1e160, -1e160, -1e160, .5, .5])[1], 0.)

    def test_many_statistic_configurations_in_one_process(self):
        # A library process can fit many laws with different active statistics;
        # exercise compiler specialization limits, not just one warm objective.
        for d, k in ((3, 7), (4, 9)):
            law = ss.MultivariateNormal(np.zeros(d), np.eye(d))
            z = np.r_[np.random.default_rng(24).normal(size=(k, d)).ravel(), np.full(k, 1/k)]
            for weights in product((0., 1.), repeat=3):
                if not any(weights):
                    continue
                obj = _SmoothObjective(law, k, (1, 2), law.quantiles(np.linspace(.01, .99, 9)),
                                       np.full(d, .2), weights)
                self.check(obj, z)

    def test_fit_constraints_work_limits_and_cpu_probability_updates(self):
        law = ss.MultivariateNormal(np.zeros(3), np.eye(3))
        for method, moving in (("slsqp", True), ("alternating", True), ("auto", False)):
            fit = ss.optimize_input_srom(law, 7, method=method, optimize_locations=moving,
                                         objective_backend="torch-cuda", max_evaluations=5)
            self.assertEqual(fit.diagnostics["status"], "evaluation_budget_exhausted")
            self.assertEqual(fit.diagnostics["evaluations"], 5)
            self.assertEqual(fit.diagnostics["probability_objective_backend"], "numpy")
            self.assertGreater(fit.diagnostics["objective_first_evaluation_seconds"], 0)
            self.assertLessEqual(fit.diagnostics["objective"], fit.diagnostics["initial_objective"])
            assert_allclose(fit.probabilities.sum(), 1., atol=1e-8)
            self.assertTrue((fit.probabilities >= 0).all())
            bounds = np.array(fit.diagnostics["support_bounds"])
            self.assertTrue(((fit.support >= bounds[:, 0]) & (fit.support <= bounds[:, 1])).all())

    def test_compilation_time_counts_toward_budget(self):
        # Clock jumps during the first full evaluation, as a long compile would.
        clock = iter([0., 0., 0., 10.])
        with patch("honeycomb_uq.optimizer.perf_counter", side_effect=lambda: next(clock, 10.)):
            fit = ss.optimize_input_srom(ss.MultivariateNormal(np.zeros(3), np.eye(3)), 7,
                                         objective_backend="torch-cuda", max_seconds=1.)
        self.assertEqual(fit.diagnostics["status"], "time_budget_exhausted")
        self.assertFalse(fit.diagnostics["converged"])
        self.assertEqual(fit.diagnostics["evaluations"], 1)

    def test_compiled_objective_with_spg_probability_updates(self):
        law = ss.MultivariateNormal(np.zeros(3), np.eye(3))
        fit = ss.optimize_input_srom(law, 7, probability_method="spg",
                                     objective_backend="torch-cuda", max_iterations=30)
        self.assertEqual(fit.diagnostics["method"], "alternating-L-BFGS-B/SPG")
        self.assertGreater(fit.diagnostics["probability_iterations"], 0)
        self.assertLess(fit.diagnostics["objective"], fit.diagnostics["initial_objective"])
        assert_allclose(fit.probabilities.sum(), 1., atol=1e-8)
        self.assertTrue((fit.probabilities >= 0).all())


if __name__ == "__main__":
    unittest.main()
