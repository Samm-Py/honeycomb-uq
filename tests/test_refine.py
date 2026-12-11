"""Targeted order refinement: only selected cells change, checked before provider work."""
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import honeycomb_uq as ss


def polynomial(x):
    a, b = x.T
    return 1+a+2*b+a*a+a*b+2*b*b


class CountingModel(ss.SparrowModel):
    """Records provider calls; keeps the SPARROW identity of the wrapped model."""
    def __init__(self, name, fail=False):
        super().__init__(name)
        self.calls, self.fail = [], fail

    def jets(self, anchors, order):
        self.calls.append((np.array(anchors), order))
        if self.fail:
            raise RuntimeError("provider failure")
        return super().jets(anchors, order)

    def directional_jets(self, anchors, bases, order):
        self.calls.append((np.array(anchors), order))
        if self.fail:
            raise RuntimeError("provider failure")
        return super().directional_jets(anchors, bases, order)


ANCHORS = [[-1., .2, .3], [.5, -.4, .1], [1.2, .8, -.6], [-.3, -1., .9], [.1, 1.1, .4], [-1.4, -.2, -.8]]


class RefineTests(unittest.TestCase):
    def setUp(self):
        self.inp = ss.InputSROM(ANCHORS, [1/6]*6)
        self.law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)

    def test_raises_only_selected_cells(self):
        model = CountingModel('ishigami')
        s = ss.SROM.build(self.inp, model, order=2, distribution=self.law)
        before = s.coefficients.copy()
        model.calls.clear()
        r = s.refine(model, orders={1: 5, 4: 3})
        # One provider call per new shape, for exactly the raised anchors.
        self.assertEqual(sorted((c[1], c[0].tolist()) for c in model.calls),
                         [(3, [ANCHORS[4]]), (5, [ANCHORS[1]])])
        direct = ss.SROM.build(self.inp, model, order=[2, 5, 2, 2, 3, 2])
        for k in range(6):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])
            if k not in (1, 4):
                assert_array_equal(r.coefficients[k], before[k])
        assert_array_equal(r.orders, [2, 5, 2, 2, 3, 2])
        self.assertEqual(r.order, (2, 5, 2, 2, 3, 2))
        # The original surrogate is untouched, and unchanged cells predict identically.
        assert_array_equal(s.orders, [2]*6)
        assert_array_equal(s.coefficients, before)
        x = self.law.sample(4000, 3)
        y0, ids = s.predict(x, return_cells=True)
        keep = ~np.isin(ids, [1, 4])
        assert_array_equal(r.predict(x[keep]), y0[keep])
        self.assertIs(r.distribution, s.distribution)
        self.assertIs(r.input_srom, s.input_srom)

    def test_truncation_needs_no_provider(self):
        model = CountingModel('ishigami')
        s = ss.SROM.build(self.inp, model, order=4)
        model.calls.clear()
        r = s.refine(orders={0: 1, 2: 0})
        also = s.refine(model, orders={0: 1, 2: 0})
        self.assertEqual(model.calls, [])
        direct = ss.SROM.build(self.inp, model, order=[1, 4, 0, 4, 4, 4])
        for k in range(6):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])
            assert_array_equal(also.coefficients[k], direct.coefficients[k])
        diagnostics = r.construction_diagnostics
        self.assertEqual(diagnostics['model_evaluations'], 6)
        self.assertEqual(diagnostics['refinements'][0]['truncated'], [[0, 4, 1], [2, 4, 0]])
        self.assertIsNone(diagnostics['refinements'][0]['provider'])

    def test_directional_mixed_ranks_and_bases(self):
        rng = np.random.default_rng(8)
        bases = [rng.normal(size=(3, r)) for r in (1, 2, 3, 2, 1, 3)]
        model = CountingModel('ishigami')
        s = ss.SROM.build(self.inp, model, order=[1, 2, 0, 2, 3, 1], directions=bases)
        model.calls.clear()
        r = s.refine(model, orders={0: 4, 2: 3, 3: 1})
        self.assertEqual(sorted(c[1] for c in model.calls), [3, 4])
        direct = ss.SROM.build(self.inp, model, order=[4, 2, 3, 1, 3, 1], directions=bases)
        for k in range(6):
            assert_array_equal(r.coefficients[k], direct.coefficients[k])
            assert_array_equal(r.coordinate_maps[k], s.coordinate_maps[k])
        assert_array_equal(r.ranks, s.ranks)
        x = rng.normal(size=(500, 3))
        assert_allclose(r.predict(x), direct.predict(x), rtol=0, atol=0)

    def test_checks_run_before_any_provider_call(self):
        model = CountingModel('ishigami')
        s = ss.SROM.build(self.inp, model, order=2)
        model.calls.clear()
        cases = [
            dict(orders={0: 3, 1: 7}),                                   # unsupported provider order
            dict(orders={0: 3, 1: 3}, max_model_evaluations=1),           # evaluation budget
            dict(orders={0: 6}, max_coefficients_per_cell=50),            # per-cell coefficient limit
            dict(orders={0: 6}, max_coefficient_bytes=8*60),              # total storage limit
        ]
        for kwargs in cases:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaises(ValueError):
                    s.refine(model, **kwargs)
        with self.assertRaisesRegex(ValueError, "provider"):
            s.refine(ss.SparrowModel('quadratic'), orders={0: 3})
        for bad in ({}, [(0, 3)], {6: 3}, {-1: 3}, {0: -1}, {0: 1.5}, {True: 3}):
            with self.subTest(orders=bad), self.assertRaises(ValueError):
                s.refine(model, orders=bad)
        with self.assertRaises(ValueError):
            s.refine(orders={0: 3})                                       # raising without a provider
        self.assertEqual(model.calls, [])

    def test_provider_failure_leaves_original_unchanged(self):
        s = ss.SROM.build(self.inp, ss.SparrowModel('ishigami'), order=2)
        x = np.random.default_rng(5).normal(size=(300, 3))
        y = s.predict(x)
        with self.assertRaisesRegex(RuntimeError, "provider failure"):
            s.refine(CountingModel('ishigami', fail=True), orders={0: 4})
        assert_array_equal(s.orders, [2]*6)
        assert_array_equal(s.predict(x), y)

    def test_supplied_jets(self):
        model = ss.SparrowModel('ishigami')
        rows = model.jets(np.array(ANCHORS), 1)
        s = ss.SROM.from_jets(self.inp, rows, order=1)
        high = model.jets(np.array(ANCHORS[2:3]), 4)[0]
        r = s.refine(orders={2: 4, 5: 0}, jets={2: high})
        assert_array_equal(r.coefficients[2], high)
        assert_array_equal(r.coefficients[5], rows[5][:1])
        self.assertEqual(r.construction_diagnostics['model_evaluations'], 0)
        self.assertEqual(r.construction_diagnostics['refinements'][0]['provider'], 'supplied_normalized_jets')
        for kwargs in (dict(orders={2: 4}, jets={}),                      # missing raised cell
                       dict(orders={2: 4}, jets={2: high, 3: high}),      # extra cell
                       dict(orders={2: 4}, jets={2: high[:-1]}),          # missing mixed terms
                       dict(orders={2: 4}, jets={2: np.full(35, np.nan)})):
            with self.subTest(jets=list(kwargs['jets'])), self.assertRaises(ValueError):
                s.refine(**kwargs)
        with self.assertRaises(ValueError):
            s.refine(model, orders={2: 4}, jets={2: high})
        # A model may refine a supplied-jet surrogate; later refinements must reuse it.
        m = s.refine(model, orders={0: 3})
        with self.assertRaisesRegex(ValueError, "provider"):
            m.refine(ss.SparrowModel('quadratic'), orders={1: 2})

    def test_diagnostics_accumulate_across_refinements(self):
        model = ss.SparrowModel('ishigami')
        s = ss.SROM.build(self.inp, model, order=1)
        r = s.refine(model, orders={0: 3, 1: 2}).refine(model, orders={0: 5, 4: 0})
        d = r.construction_diagnostics
        self.assertEqual(d['provider'], 'SPARROW:ishigami')
        self.assertEqual(d['model_evaluations'], 6+2+1)
        self.assertEqual(d['generated_coefficients'], 6*4+(20+10)+56)
        self.assertEqual(d['superseded_coefficients'], (4+4)+20)
        self.assertEqual(d['order_history'], [[1, 3, 5], [1, 2], [1], [1], [1, 0], [1]])
        self.assertEqual(len(d['refinements']), 2)
        self.assertEqual(d['elapsed_seconds'], s.construction_diagnostics['elapsed_seconds'])
        self.assertEqual(d['total_coefficients'], 56+10+4+4+1+4)
        self.assertNotIn('refinements', s.construction_diagnostics)

    def test_uniform_result_and_polynomial_exactness(self):
        inp = ss.InputSROM([[-1., .3], [.7, -2.], [1.5, 1.]], [.3, .3, .4])
        model = ss.SparrowModel('polynomial')
        s = ss.SROM.build(inp, model, order=[1, 2, 1])
        r = s.refine(model, orders={0: 2, 2: 2})
        self.assertEqual(r.order, 2)
        self.assertEqual(r.coefficients.shape, (3, 6))
        x = np.random.default_rng(2).normal(size=(400, 2))*3
        assert_allclose(r.predict(x), polynomial(x), atol=1e-11)

    def test_direction_selection_is_preserved(self):
        law = ss.MultivariateNormal([0., 0., 0.], np.diag([1., .5, .2]))
        policy = ss.LocalPCA(variance_fraction=.9, max_directions=3, geometry_samples=4096, seed=3)
        s = ss.SROM.build(self.inp, ss.SparrowModel('ishigami'), order=1, directions=policy,
                          distribution=law)
        r = s.refine(ss.SparrowModel('ishigami'), orders={0: 2})
        self.assertIs(r.direction_selection, s.direction_selection)
        self.assertIn('direction_selection', r.construction_diagnostics)


if __name__ == "__main__":
    unittest.main()
