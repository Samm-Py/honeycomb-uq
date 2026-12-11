"""Orchestration of incremental providers (models with their own residual method).

The stand-in provider follows the open/extend/release interface and records every
call. Its jets come from the compiled SPARROW examples, so results can be compared
with direct builds; lifting correctness is the real model's responsibility.
"""
import unittest
from math import comb
import numpy as np
from numpy.testing import assert_array_equal
import honeycomb_uq as ss


class StandInProvider:
    provider_id = "stand-in:ishigami"
    n_state = 10

    def __init__(self, estimate=True):
        self.base = ss.SparrowModel("ishigami")
        self.states, self.calls = {}, []
        if not estimate:
            self.estimate_state_nbytes = None

    # Rerun interface.
    def preflight(self, dimension, order):
        self.base.preflight(dimension, order)

    def preflight_directional(self, dimension, rank, order):
        self.base.preflight_directional(dimension, rank, order)

    def jets(self, anchors, order):
        self.calls.append(("jets", order, len(anchors)))
        return self.base.jets(anchors, order)

    def directional_jets(self, anchors, bases, order):
        self.calls.append(("directional_jets", order, len(anchors)))
        return self.base.directional_jets(anchors, bases, order)

    # Incremental interface.
    def _jets(self, anchor, basis, order):
        if basis is None:
            return self.base.jets(anchor[None], order)[0]
        return self.base.directional_jets(anchor[None], basis[None], order)[0]

    def open(self, keys, anchors, bases, order):
        self.calls.append(("open", order, list(keys)))
        rows = []
        for i, key in enumerate(keys):
            basis = None if bases is None else np.array(bases[i])
            self.states[key] = (np.array(anchors[i]), basis, order)
            rows.append(self._jets(anchors[i], basis, order))
        return np.array(rows)

    def extend(self, keys, order):
        self.calls.append(("extend", order, list(keys)))
        for key in keys:
            if key not in self.states:
                raise KeyError(key)
        rows = []
        for key in keys:
            anchor, basis, saved = self.states[key]
            self.states[key] = (anchor, basis, max(saved, order))
            rows.append(self._jets(anchor, basis, order))
        return np.array(rows)

    def release(self, keys):
        self.calls.append(("release", None, list(keys)))
        for key in keys:
            self.states.pop(key, None)

    def estimate_state_nbytes(self, rank, order):
        return 8*self.n_state*comb(rank+order, order)


ANCHORS = [[-1., .2, .3], [.5, -.4, .1], [1.2, .8, -.6], [-.3, -1., .9], [.1, 1.1, .4]]


def kinds(provider):
    return [c[0] for c in provider.calls]


class IncrementalProviderTests(unittest.TestCase):
    def setUp(self):
        self.inp = ss.InputSROM(ANCHORS, [.2]*5)
        self.model = StandInProvider()
        self.direct = ss.SparrowModel("ishigami")

    def test_build_opens_states_keyed_by_construction(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        self.assertEqual(kinds(self.model), ["open"])
        cid = s.construction_id
        self.assertEqual(sorted(self.model.states), [(cid, k) for k in range(5)])
        d = s.construction_diagnostics
        self.assertTrue(d["provider_states"])
        self.assertEqual(d["construction_id"], cid)
        self.assertEqual(d["provider"], "stand-in:ishigami")
        self.assertEqual(d["state_bytes_estimate"], 5*8*10*comb(5, 2))
        assert_array_equal(s.coefficients, ss.SROM.build(self.inp, self.direct, order=2).coefficients)

    def test_refine_extends_only_raised_cells(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        self.model.calls.clear()
        r = s.refine(self.model, orders={1: 4, 3: 4, 4: 3, 0: 1})
        cid = s.construction_id
        self.assertEqual(sorted((c[1], c[2]) for c in self.model.calls),
                         [(3, [(cid, 4)]), (4, [(cid, 1), (cid, 3)])])
        self.assertEqual(set(kinds(self.model)), {"extend"})
        self.assertEqual(r.construction_id, cid)
        direct = ss.SROM.build(self.inp, self.direct, order=[1, 4, 2, 4, 3])
        for k in range(5):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])
        entry = r.construction_diagnostics["refinements"][0]
        self.assertEqual(entry["extended"], [[1, 2, 4], [3, 2, 4], [4, 2, 3]])
        self.assertEqual(entry["reruns"], [])
        self.assertEqual(entry["truncated"], [[0, 2, 1]])
        self.assertEqual(entry["generated_coefficients"], 2*(35-10)+(20-10))
        self.assertEqual(entry["superseded_coefficients"], 0)
        self.assertEqual(entry["model_evaluations"], 3)

    def test_missing_state_falls_back_to_recorded_rerun(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        cid = s.construction_id
        self.model.release([(cid, 3)])
        self.model.calls.clear()
        r = s.refine(self.model, orders={1: 4, 3: 4})
        self.assertEqual(kinds(self.model), ["extend", "extend", "extend", "open"])
        self.assertIn((cid, 3), self.model.states)
        entry = r.construction_diagnostics["refinements"][0]
        self.assertEqual(entry["extended"], [[1, 2, 4]])
        self.assertEqual(entry["reruns"], [[3, 2, 4]])
        self.assertEqual(entry["generated_coefficients"], (35-10)+35)
        self.assertEqual(entry["superseded_coefficients"], 10)
        direct = ss.SROM.build(self.inp, self.direct, order=[2, 4, 2, 4, 2])
        for k in range(5):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])

    def test_release_states_opt_out_uses_rerun_path(self):
        s = ss.SROM.build(self.inp, self.model, order=2, release_states=True)
        self.assertEqual(kinds(self.model), ["jets"])
        self.assertEqual(self.model.states, {})
        self.assertFalse(s.construction_diagnostics["provider_states"])
        self.assertIsNone(s.construction_diagnostics["state_bytes_estimate"])
        kept = ss.SROM.build(self.inp, self.model, order=2)
        self.model.calls.clear()
        r = kept.refine(self.model, orders={2: 3}, release_states=True)
        self.assertEqual(kinds(self.model), ["jets", "release"])
        self.assertNotIn((kept.construction_id, 2), self.model.states)
        self.assertEqual(r.construction_diagnostics["refinements"][0]["reruns"], [[2, 2, 3]])

    def test_release_states_method_and_later_reruns(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        s.release_states(self.model)
        self.assertEqual(self.model.states, {})
        r = s.refine(self.model, orders={0: 3})
        self.assertEqual(r.construction_diagnostics["refinements"][0]["reruns"], [[0, 2, 3]])
        with self.assertRaises(TypeError):
            s.release_states(self.direct)

    def test_sibling_refinements_share_states_consistently(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        high = s.refine(self.model, orders={0: 5})
        low = s.refine(self.model, orders={0: 3})    # served from the order-5 state
        self.assertEqual(self.model.states[(s.construction_id, 0)][2], 5)
        assert_array_equal(low.coefficients[0], ss.SROM.build(self.inp, self.direct, order=3).coefficients[0])
        assert_array_equal(high.coefficients[0], ss.SROM.build(self.inp, self.direct, order=5).coefficients[0])

    def test_state_limits_checked_before_provider_calls(self):
        with self.assertRaisesRegex(ValueError, "max_state_bytes"):
            ss.SROM.build(self.inp, self.model, order=2, max_state_bytes=100)
        self.assertEqual(self.model.calls, [])
        s = ss.SROM.build(self.inp, self.model, order=2, max_state_bytes=10**6)
        self.model.calls.clear()
        with self.assertRaisesRegex(ValueError, "max_state_bytes"):
            s.refine(self.model, orders={0: 6}, max_state_bytes=5*8*10*comb(5, 2))
        self.assertEqual(self.model.calls, [])
        blind = StandInProvider(estimate=False)
        with self.assertRaisesRegex(ValueError, "estimate_state_nbytes"):
            ss.SROM.build(self.inp, blind, order=2, max_state_bytes=10**6)
        self.assertEqual(blind.calls, [])
        unknown = ss.SROM.build(self.inp, blind, order=2)
        self.assertIsNone(unknown.construction_diagnostics["state_bytes_estimate"])

    def test_failed_build_releases_opened_states(self):
        class Failing(StandInProvider):
            def open(self, keys, anchors, bases, order):
                rows = super().open(keys, anchors, bases, order)
                if order == 3:
                    raise RuntimeError("model failure")
                return rows
        model = Failing()
        with self.assertRaisesRegex(RuntimeError, "model failure"):
            ss.SROM.build(self.inp, model, order=[2, 2, 3, 3, 2])
        self.assertEqual(model.states, {})
        self.assertEqual(kinds(model)[-1], "release")

    def test_directional_states_receive_bases(self):
        rng = np.random.default_rng(4)
        bases = [rng.normal(size=(3, r)) for r in (1, 2, 3, 2, 1)]
        s = ss.SROM.build(self.inp, self.model, order=1, directions=bases)
        for k in range(5):
            assert_array_equal(self.model.states[(s.construction_id, k)][1], bases[k])
        r = s.refine(self.model, orders={1: 4, 2: 2})
        direct = ss.SROM.build(self.inp, self.direct, order=[1, 4, 2, 1, 1], directions=bases)
        for k in range(5):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])
        self.assertEqual(len(r.construction_diagnostics["refinements"][0]["extended"]), 2)

    def test_provider_identity_still_checked(self):
        s = ss.SROM.build(self.inp, self.model, order=2)
        with self.assertRaisesRegex(ValueError, "provider"):
            s.refine(self.direct, orders={0: 3})


if __name__ == "__main__":
    unittest.main()
