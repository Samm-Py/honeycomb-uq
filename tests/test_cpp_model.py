"""CppModel: models compiled with HONEYCOMB_EXPORT_MODEL against SPARROW and loaded as shared libraries.

The libraries are compiled here, as a user would, so the tests need a C++ compiler (CXX or c++) and SPARROW's headers
(SPARROW_ROOT, as for the package's own build); without them they are skipped.
"""
import os
import shutil
import subprocess
import tempfile
import time
import unittest
import warnings
from pathlib import Path

import numpy as np

import honeycomb_uq as hc

SPARROW = os.environ.get("SPARROW_ROOT")
CXX = os.environ.get("CXX") or shutil.which("c++")

HONEYCOMB = """
#include "honeycomb_uq/export.hpp"
HONEYCOMB_EXPORT_MODEL(honeycomb::uq::models::Honeycomb, 2, 3)
"""
LIMITED = """
#include <stdexcept>
#include "honeycomb_uq/export.hpp"
struct Limited {    // the honeycomb function, refusing x1 > 0.5 and throwing a non-exception below x1 = -0.5
    template<class Inputs> auto operator()(const Inputs& x) const {
        if (x[0] > 0.5) throw std::domain_error("x1 beyond the model's range");
        if (x[0] < -0.5) throw 42;
        return honeycomb::uq::models::Honeycomb{}(x);
    }
};
HONEYCOMB_EXPORT_MODEL(Limited, 2, 2)
"""
NO_MODEL = """
extern "C" __attribute__((visibility("default"))) int unrelated(void) { return 0; }
"""
OTHER_VERSION = """
extern "C" __attribute__((visibility("default"))) int honeycomb_abi_version(void) { return 99; }
extern "C" __attribute__((visibility("default"))) int honeycomb_dimension(void) { return 1; }
extern "C" __attribute__((visibility("default"))) int honeycomb_max_order(void) { return 0; }
extern "C" __attribute__((visibility("default"))) int honeycomb_jets(void) { return 0; }
extern "C" __attribute__((visibility("default"))) int honeycomb_values(void) { return 0; }
"""


def _build(folder, name, source):
    src, lib = Path(folder)/f"{name}.cpp", Path(folder)/f"lib{name}.so"
    src.write_text(source)
    subprocess.run([CXX, "-O1", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-Wno-psabi",
                    "-I", hc.include_dir(), "-I", str(Path(SPARROW)/"include"), str(src), "-o", str(lib)],
                   check=True, capture_output=True, text=True)
    return str(lib)


@unittest.skipUnless(SPARROW and CXX, "needs SPARROW_ROOT and a C++ compiler")
class CppModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp(prefix="honeycomb_cpp_model_")
        cls.honeycomb = hc.CppModel(_build(cls.folder, "honeycomb", HONEYCOMB))
        cls.limited = hc.CppModel(_build(cls.folder, "limited", LIMITED))
        cls.other_version = _build(cls.folder, "other_version", OTHER_VERSION)
        cls.no_model = _build(cls.folder, "no_model", NO_MODEL)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def test_jets_match_the_compiled_example(self):
        # The same scalar-templated model through the export header and through the package's own binding.
        x = np.random.default_rng(3).normal(0, 0.3, size=(50, 2))
        builtin = hc.SparrowModel("honeycomb")
        self.assertEqual((self.honeycomb.dimension, self.honeycomb.max_order), (2, 3))
        for order in range(4):
            ours = self.honeycomb.jets(x, order)
            self.assertEqual(ours.shape, (50, len(hc.multi_indices(2, order))))
            np.testing.assert_allclose(ours, builtin.jets(x, order), rtol=1e-12, atol=1e-11)
        with self.assertRaises(AssertionError):     # the comparison can fail: the inputs swapped give other TSEs
            np.testing.assert_allclose(self.honeycomb.jets(x[:, ::-1], 2), builtin.jets(x, 2), rtol=1e-12, atol=1e-11)

    def test_plain_runs_are_the_model_on_doubles(self):
        x = np.random.default_rng(4).normal(0, 0.3, size=(40, 2))
        values = self.honeycomb.values(x)
        self.assertEqual(values.shape, (40,))
        np.testing.assert_allclose(values, self.honeycomb.jets(x, 3)[:, 0], rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(values, hc.SparrowModel("honeycomb").jets(x, 0)[:, 0], rtol=1e-14, atol=1e-15)
        with self.assertRaisesRegex(RuntimeError, "x1 beyond the model's range"):
            self.limited.values([[0.1, 0.0], [0.6, 0.0]])
        with self.assertRaisesRegex(ValueError, "shape"):
            self.honeycomb.values(np.zeros((3, 3)))

    def test_preflight_names_the_compiled_shapes(self):
        self.honeycomb.preflight(2, 3)
        for dimension, order in ((3, 2), (2, 4), (2, -1)):
            with self.assertRaisesRegex(ValueError, "takes 2 inputs and orders 0..3"):
                self.honeycomb.preflight(dimension, order)
        with self.assertRaisesRegex(ValueError, "takes 2 inputs"):
            self.honeycomb.jets(np.zeros((4, 3)), 1)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.honeycomb.jets(np.zeros(2), 1)

    def test_a_cpp_exception_becomes_a_runtime_error(self):
        np.testing.assert_allclose(self.limited.jets([[0.1, 0.2]], 2), self.honeycomb.jets([[0.1, 0.2]], 2))
        with self.assertRaisesRegex(RuntimeError, "liblimited.so: x1 beyond the model's range"):
            self.limited.jets([[0.1, 0.0], [0.6, 0.0]], 1)
        with self.assertRaisesRegex(RuntimeError, "unknown C\\+\\+ exception"):
            self.limited.jets([[-0.6, 0.0]], 0)

    def test_a_failed_run_keeps_its_reason(self):
        # A batch that raises is run point by point (study.run_model): the good runs keep their TSEs and each failed
        # run keeps the C++ message as its reason, as the workflow records it.
        runs = [hc.Run("a", np.array([0.1, 0.0]), 2), hc.Run("b", np.array([0.6, 0.0]), 2),
                hc.Run("c", np.array([-0.2, 0.3]), 2), hc.Run("d", np.array([-0.7, 0.0]), 2),
                hc.Run("e", np.array([0.7, 0.1]), 0)]
        answers = hc.study.run_model(self.limited, runs)
        np.testing.assert_allclose(answers["a"], self.honeycomb.jets([[0.1, 0.0]], 2)[0])
        np.testing.assert_allclose(answers["c"], self.honeycomb.jets([[-0.2, 0.3]], 2)[0])
        self.assertIn("x1 beyond the model's range", answers["b"])
        self.assertIn("unknown C++ exception", answers["d"])
        self.assertIn("x1 beyond the model's range", answers["e"])

    def test_drive_matches_the_compiled_example(self):
        law = hc.Independent([hc.Normal(0.0, 0.2)]*2)

        def run(model):
            study = hc.Study(hc.problem(law, eps=5e-2, P=3, costs=hc.workflow.measured_costs(2, 3)))
            report, _ = study.drive(model)
            return report, study.surrogate
        ours, ours_surrogate = run(self.honeycomb)
        theirs, theirs_surrogate = run(hc.SparrowModel("honeycomb"))
        self.assertEqual(ours["outcome"], theirs["outcome"])
        self.assertEqual([b["K"] for b in ours["builds"]], [b["K"] for b in theirs["builds"]])
        q = law.sample(2000, seed=5)
        np.testing.assert_allclose(ours_surrogate.predict(q), theirs_surrogate.predict(q), rtol=1e-10, atol=1e-12)

    def test_a_library_without_a_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "HONEYCOMB_EXPORT_MODEL"):
            hc.CppModel(self.no_model)
        with self.assertRaisesRegex(ValueError, "interface version 99"):
            hc.CppModel(self.other_version)


class IncludeDirTests(unittest.TestCase):
    def test_the_headers_are_found(self):
        folder = Path(hc.include_dir())
        for header in ("export.hpp", "sparrow_adapter.hpp", "atlas.hpp"):
            self.assertTrue((folder/"honeycomb_uq"/header).is_file(), header)


class TimedCostsTests(unittest.TestCase):
    class Sleeper:
        """A model whose TSE of order p takes (p + 1) times a plain run."""
        unit = 0.004

        def values(self, x):
            time.sleep(self.unit)
            return np.zeros(len(x))

        def jets(self, x, order):
            time.sleep(self.unit*(order+1))
            return np.zeros((len(x), len(hc.multi_indices(2, order))))

    def test_costs_follow_the_timings(self):
        costs = hc.workflow.timed_costs(self.Sleeper(), np.zeros((3, 2)), 3, repeats=3)
        self.assertEqual(len(costs), 4)
        self.assertEqual(costs[0], 1.0)
        np.testing.assert_allclose(costs, [1, 2, 3, 4], rtol=0.25)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            hc.workflow.timed_costs(self.Sleeper(), np.zeros(2), 2)
        with self.assertRaises(ValueError):
            hc.workflow.timed_costs(self.Sleeper(), np.zeros((1, 2)), 2, repeats=0)


if __name__ == "__main__":
    unittest.main()
