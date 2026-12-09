"""Saved surrogates (exact round trips, integrity, atomic writes) and construction checkpoints."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from numpy.testing import assert_array_equal
import sparrow_srom as ss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_incremental import StandInProvider  # noqa: E402


class CountingExp:
    """SPARROW's exp model, counting anchors and optionally failing after a number of them."""
    provider_id = "SPARROW:exp"

    def __init__(self, fail_after=None):
        self.base, self.sent, self.fail_after = ss.SparrowModel("exp"), 0, fail_after

    def preflight(self, dimension, order):
        self.base.preflight(dimension, order)

    def jets(self, anchors, order):
        if self.fail_after is not None and self.sent+len(anchors) > self.fail_after:
            raise RuntimeError("model crashed")
        self.sent += len(anchors)
        return self.base.jets(anchors, order)


def exp_case():
    law = ss.Independent([ss.Normal(0, 1)])
    inp = ss.InputSROM([[-3.], [-1.6], [-.9], [-.4], [0.], [.3], [1.5], [3.5]], [1/8]*8)
    return law, inp


class SaveLoadTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def roundtrip(self, surrogate, **kwargs):
        path = self.dir/"surrogate.srom"
        surrogate.save(path, **kwargs)
        self.assertEqual([p.name for p in self.dir.iterdir()], ["surrogate.srom"])   # no temporary files left
        return ss.SROM.load(path)

    def assertSamePredictions(self, a, b, x):
        assert_array_equal(a.predict(x), b.predict(x))
        assert_array_equal(a.predict_truncations(x), b.predict_truncations(x))

    def test_full_and_directional_surrogates_round_trip_exactly(self):
        law = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        inp = ss.optimize_input_srom(law, 6, seed=1, max_seconds=None)
        full = ss.SROM.build(inp, ss.SparrowModel('polynomial'), order=[2, 3, 2, 4, 2, 3], distribution=law)
        loaded = self.roundtrip(full)
        self.assertSamePredictions(full, loaded, law.sample(500, 2))
        self.assertEqual((loaded.order, loaded.construction_id), (full.order, full.construction_id))
        assert_array_equal(loaded.distribution.covariance, law.covariance)
        assert_array_equal(loaded.input_srom.probabilities, inp.probabilities)
        self.assertEqual(loaded.construction_diagnostics["provider"], "SPARROW:polynomial")
        a, b = full.moments(n_samples=4000, seed=5), loaded.moments(n_samples=4000, seed=5)
        self.assertEqual((a.mean, a.variance), (b.mean, b.variance))
        # Directional cells with per-cell ranks, under an independent law with mixed marginals.
        law20 = ss.Independent([ss.Normal(0., 1.)]*10+[ss.Uniform(-1., 2.)]*10)
        inp20 = ss.InputSROM(law20.sample(30, 1), np.full(30, 1/30))
        rng = np.random.default_rng(4)
        bases = [np.linalg.qr(rng.normal(size=(20, 1+k % 3)))[0] for k in range(30)]   # ranks 1, 2, 3
        directional = ss.SROM.build(inp20, ss.SparrowModel('ridge_polynomial'), order=2, directions=bases,
                                    distribution=law20)
        self.assertEqual(set(directional.ranks), {1, 2, 3})
        loaded = self.roundtrip(directional)
        self.assertSamePredictions(directional, loaded, law20.sample(500, 3))
        for a, b in zip(directional.coordinate_maps, loaded.coordinate_maps):
            assert_array_equal(a, b)
        self.assertEqual([type(m) for m in loaded.distribution.marginals], [type(m) for m in law20.marginals])
        # A loaded surrogate refines with its provider.
        refined = loaded.refine(ss.SparrowModel('ridge_polynomial'), orders={0: 1})
        self.assertEqual(refined.orders[0], 1)

    def test_order_selection_and_validation_are_kept(self):
        law, inp = exp_case()
        staged = ss.SROM.build(inp, ss.SparrowModel('exp'), order=ss.StagedOrder(max_order=6, atol=1e-8, rtol=0,
                                                                                  seed=2), distribution=law)
        loaded = self.roundtrip(staged)
        for name in ("orders", "statuses", "stop_reason"):
            self.assertEqual(getattr(loaded.order_selection, name), getattr(staged.order_selection, name))
        self.assertSamePredictions(staged, loaded, np.linspace(-4, 4, 200)[:, None])
        fitted = ss.SROM.fit(law, size=6, model=ss.SparrowModel('exp'), order=3, optimizer_options={"seed": 1},
                             validation={"max_model_evaluations": 40, "seed": 3, "tolerance": 1e-2})
        loaded = self.roundtrip(fitted)
        a, b = fitted.validation, loaded.validation
        for name in ("status", "scope", "cells", "rmse", "rmse_interval", "bias_interval", "q2",
                     "abs_error_quantiles", "tolerance", "per_cell", "moments", "largest_error_share"):
            self.assertEqual(getattr(a, name), getattr(b, name), name)
        for name in ("points", "model_values", "predictions", "cell_ids", "order_rmse"):
            assert_array_equal(getattr(a, name), getattr(b, name))
        self.assertIsNone(self.roundtrip(staged).validation)

    def test_custom_laws(self):
        class Custom(ss.Independent):
            pass
        law = Custom([ss.Normal(0, 1)])
        s = ss.SROM.from_jets(ss.InputSROM([[-1.], [1.]], [.5, .5]), [[1., 2.], [3., 4.]], order=1,
                              distribution=law)
        with self.assertRaisesRegex(ValueError, "Custom.*include_distribution=False"):
            s.save(self.dir/"custom.srom")
        self.assertFalse((self.dir/"custom.srom").exists())
        loaded = self.roundtrip(s, include_distribution=False)
        self.assertIsNone(loaded.distribution)
        assert_array_equal(loaded.predict([[0.3]]), s.predict([[0.3]]))
        with self.assertRaisesRegex(ValueError, "distribution"):
            loaded.moments(n_samples=10)

    def test_integrity_and_atomic_writes(self):
        law, inp = exp_case()
        s = ss.SROM.build(inp, ss.SparrowModel('exp'), order=3, distribution=law)
        path = self.dir/"surrogate.srom"
        s.save(path)
        original = path.read_bytes()
        # Corrupt one coefficient: the zip stores arrays uncompressed, so flip a byte in the data.
        import zipfile
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("coefficients.npy")
            start = info.header_offset+30+len(info.filename)+len(info.extra)
        data = bytearray(original)
        data[start+info.file_size-3] ^= 0xFF
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "corrupted"):
            ss.SROM.load(path)
        path.write_bytes(original[:len(original)//2])
        with self.assertRaises(ValueError):
            ss.SROM.load(path)
        (self.dir/"other.txt").write_text("not a surrogate")
        with self.assertRaises(ValueError):
            ss.SROM.load(self.dir/"other.txt")
        # A newer format version is refused.
        from sparrow_srom import persistence
        with mock.patch.object(persistence, "FORMAT_VERSION", 99):
            s.save(path)
        with self.assertRaisesRegex(ValueError, "Upgrade"):
            ss.SROM.load(path)
        # A failed save leaves the previous file untouched and no temporary file behind.
        s.save(path)
        good = path.read_bytes()
        with mock.patch.object(persistence.np, "savez", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                s.save(path)
        self.assertEqual(path.read_bytes(), good)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["other.txt", "surrogate.srom"])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir/"run.ckpt"

    def test_crash_and_resume(self):
        law, inp = exp_case()
        direct = ss.SROM.build(inp, ss.SparrowModel('exp'), order=4, distribution=law)
        crashing = CountingExp(fail_after=5)
        with self.assertRaisesRegex(RuntimeError, "crashed"):
            ss.SROM.build(inp, crashing, order=4, distribution=law, checkpoint=self.path)
        self.assertEqual(crashing.sent, 5)
        with self.assertRaisesRegex(ValueError, "checkpoint file"):
            ss.SROM.load(self.path)                       # a checkpoint is not a surrogate
        resumed_model = CountingExp()
        resumed = ss.SROM.build(inp, resumed_model, order=4, distribution=law, checkpoint=self.path,
                                max_model_evaluations=3)  # only the three missing anchors need the model
        self.assertEqual(resumed_model.sent, 3)
        for a, b in zip(resumed.coefficient_rows, direct.coefficient_rows):
            assert_array_equal(a, b)
        info = resumed.construction_diagnostics
        self.assertEqual((info["model_evaluations"], info["checkpoint"]["reused_anchors"]), (3, [0, 1, 2, 3, 4]))
        # A saved higher order supplies lower-order requests without the model.
        lower_model = CountingExp()
        lower = ss.SROM.build(inp, lower_model, order=2, distribution=law, checkpoint=self.path)
        self.assertEqual(lower_model.sent, 0)
        direct2 = ss.SROM.build(inp, ss.SparrowModel('exp'), order=2, distribution=law)
        for a, b in zip(lower.coefficient_rows, direct2.coefficient_rows):
            assert_array_equal(a, b)
        # Chunks of three anchors: three writes for eight anchors.
        grouped = ss.SROM.build(inp, CountingExp(), order=3, distribution=law, checkpoint=self.dir/"grouped.ckpt",
                                checkpoint_every=3)
        self.assertEqual(grouped.construction_diagnostics["checkpoint"]["writes"], 3)
        with self.assertRaises(ValueError):
            ss.SROM.build(inp, CountingExp(), order=3, distribution=law, checkpoint=self.dir/"x.ckpt",
                          checkpoint_every=0)

    def test_incompatible_checkpoints_are_refused(self):
        law, inp = exp_case()
        ss.SROM.build(inp, CountingExp(), order=2, distribution=law, checkpoint=self.path)
        moved = ss.InputSROM(inp.support+np.r_[0, 0, 0, 1e-12, 0, 0, 0, 0][:, None], inp.probabilities)
        with self.assertRaisesRegex(ValueError, "anchor locations \\(first differing anchor 3\\)"):
            ss.SROM.build(moved, CountingExp(), order=2, distribution=law, checkpoint=self.path)
        with self.assertRaisesRegex(ValueError, "provider"):
            ss.SROM.build(inp, ss.SparrowModel('quadratic'), order=2, distribution=law, checkpoint=self.path)
        fewer = ss.InputSROM(inp.support[:4], [.25]*4)
        with self.assertRaisesRegex(ValueError, "anchor count"):
            ss.SROM.build(fewer, CountingExp(), order=2, distribution=law, checkpoint=self.path)
        # Directional versus full derivatives, and differing bases.
        d2 = ss.MultivariateNormal([0., 0.], [[1., .3], [.3, 1.]])
        inp2 = ss.InputSROM(d2.sample(5, 1), [.2]*5)
        basis = np.array([[1.], [1.]])/np.sqrt(2)
        ss.SROM.build(inp2, ss.SparrowModel('quadratic'), order=2, distribution=d2, directions=basis,
                      checkpoint=self.dir/"dir.ckpt")
        with self.assertRaisesRegex(ValueError, "rank"):
            ss.SROM.build(inp2, ss.SparrowModel('quadratic'), order=2, distribution=d2, checkpoint=self.dir/"dir.ckpt")
        with self.assertRaisesRegex(ValueError, "direction bases"):
            ss.SROM.build(inp2, ss.SparrowModel('quadratic'), order=2, distribution=d2,
                          directions=np.array([[1.], [0.]]), checkpoint=self.dir/"dir.ckpt")

    def test_refine_and_staged_order_resume(self):
        law, inp = exp_case()
        base = ss.SROM.build(inp, CountingExp(), order=2, distribution=law, checkpoint=self.path)
        refine_model = CountingExp()
        base.refine(refine_model, orders={0: 5, 7: 5}, checkpoint=self.path)
        self.assertEqual(refine_model.sent, 2)
        again_model = CountingExp()
        again = base.refine(again_model, orders={0: 5, 7: 5}, checkpoint=self.path)
        self.assertEqual(again_model.sent, 0)
        self.assertEqual(again.construction_diagnostics["refinements"][-1]["from_checkpoint"], [[0, 2, 5], [7, 2, 5]])
        direct = ss.SROM.build(inp, ss.SparrowModel('exp'), order=5, distribution=law)
        assert_array_equal(again.coefficient_rows[7], direct.coefficient_rows[7])
        # A staged policy rerun takes every jet from its checkpoint and repeats its decisions.
        policy = ss.StagedOrder(max_order=6, atol=1e-8, rtol=0, seed=2)
        first_model = CountingExp()
        first = ss.SROM.build(inp, first_model, order=policy, distribution=law, checkpoint=self.dir/"staged.ckpt")
        second_model = CountingExp()
        second = ss.SROM.build(inp, second_model, order=policy, distribution=law, checkpoint=self.dir/"staged.ckpt")
        self.assertGreater(first_model.sent, 8)
        self.assertEqual(second_model.sent, 0)
        self.assertEqual(second.order_selection.orders, first.order_selection.orders)
        self.assertEqual(second.order_selection.statuses, first.order_selection.statuses)

    def test_incremental_provider(self):
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        inp = ss.optimize_input_srom(law, 6, seed=1, max_seconds=None)
        provider = StandInProvider()
        ss.SROM.build(inp, provider, order=2, distribution=law, checkpoint=self.path)
        self.assertEqual(sum(len(c[2]) for c in provider.calls if c[0] == "open"), 6)
        fresh = StandInProvider()
        resumed = ss.SROM.build(inp, fresh, order=2, distribution=law, checkpoint=self.path)
        self.assertEqual(fresh.calls, [])
        refined = resumed.refine(fresh, orders={1: 3})           # no saved state: reopened and recorded as a rerun
        entry = refined.construction_diagnostics["refinements"][-1]
        self.assertEqual((entry["reruns"], entry["extended"]), ([[1, 2, 3]], []))


if __name__ == "__main__":
    unittest.main()
