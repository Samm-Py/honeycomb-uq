"""Band statistics, decision tests, and the staged band-refinement policy."""
import sys
import unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats
import honeycomb_uq as ss
from honeycomb_uq.orders import FAIL, INCONCLUSIVE, PASS, decision_quantile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_incremental import StandInProvider  # noqa: E402


def exp_case():
    law = ss.Independent([ss.Normal(0, 1)])
    inp = ss.InputSROM([[-3.], [-1.6], [-.9], [-.4], [0.], [.3], [1.5], [3.5]], [1/8]*8)
    return law, inp, ss.SparrowModel('exp')


class DecisionTests(unittest.TestCase):
    def test_quantiles(self):
        self.assertAlmostEqual(decision_quantile(.95, "pointwise", 64), stats.norm.ppf(.95))
        self.assertAlmostEqual(decision_quantile(.95, "bonferroni", 64), stats.norm.ppf(1-.05/64))
        self.assertAlmostEqual(decision_quantile(.95, "bonferroni", 0), stats.norm.ppf(.95))
        with self.assertRaises(ValueError):
            decision_quantile(.95, "holm", 3)

    def test_pilot_statistics_and_combined_test(self):
        rng = np.random.default_rng(3)
        m, draws = 400, 1000                                 # 600 draws landed elsewhere
        weights = rng.uniform(.5, 1.5, m)
        t = np.column_stack([np.full(m, 2.), 2+rng.normal(0, .1, m)])
        t = np.column_stack([t, t[:, 1]+rng.normal(0, .01, m)])  # bands 1 and 2
        pilot = ss.CellPilot(4, 2, draws, weights, t)
        band2 = t[:, 2]-t[:, 1]
        self.assertAlmostEqual(pilot.score(2), np.sum(weights*band2**2)/draws)
        self.assertAlmostEqual(pilot.second_moment(), np.sum(weights*t[:, 2]**2)/draws)
        atol, rtol = 1e-3, 1e-5
        decision, mean, se = pilot.band_test(2, atol, rtol, 2.0)
        mass = np.sum(weights)/draws
        self.assertAlmostEqual(mean, pilot.score(2)-atol*mass-rtol*pilot.second_moment())
        observations = np.r_[weights*(band2**2-atol-rtol*t[:, 2]**2), np.zeros(draws-m)]
        self.assertAlmostEqual(se, observations.std(ddof=1)/np.sqrt(draws))
        self.assertEqual(decision, PASS)
        self.assertEqual(pilot.band_test(1, atol, rtol, 2.0)[0], FAIL)
        # A tolerance equal to the score leaves the test undecided.
        self.assertEqual(pilot.band_test(2, pilot.score(2)/mass, 0.0, 2.0)[0], INCONCLUSIVE)
        empty = ss.CellPilot(0, 2, draws, np.empty(0), np.empty((0, 3)))
        self.assertEqual(empty.band_test(2, 1.0, 0.0, 2.0)[0], INCONCLUSIVE)


class StagedPolicyTests(unittest.TestCase):
    def test_exact_polynomial_resolves_and_rebuilds(self):
        law = ss.MultivariateNormal([.2, -.3], [[1, .4], [.4, .7]])
        inp = ss.optimize_input_srom(law, 6, seed=1, max_seconds=None)
        model = ss.SparrowModel('polynomial')
        s = ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=6, atol=0, rtol=0), distribution=law)
        sel = s.order_selection
        self.assertEqual(sel.stop_reason, "tolerance_reached")
        self.assertEqual(set(sel.statuses), {"resolved"})
        self.assertEqual(sel.orders, (4,)*6)     # base 2 plus two zero guard bands
        x = law.sample(500, 3)
        a, b = x.T
        assert_allclose(s.predict(x), 1+a+2*b+a*a+a*b+2*b*b, atol=1e-10)
        rebuilt = ss.SROM.build(inp, model, order=sel, distribution=law)
        assert_array_equal(rebuilt.coefficients, s.coefficients)

    def test_cells_resolve_at_different_orders(self):
        law, inp, model = exp_case()
        s = ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=6, atol=1e-8, rtol=0, seed=2),
                          distribution=law)
        sel = s.order_selection
        self.assertTrue(set(sel.statuses) <= {"resolved", "order_limit"})
        self.assertIn("resolved", sel.statuses)
        self.assertGreater(len(set(sel.orders)), 1)
        for k, (order, status) in enumerate(zip(sel.orders, sel.statuses)):
            if status == "order_limit":
                self.assertEqual(order, 6)
        # Refinement only ever raised orders, one step at a time, through refine.
        history = s.construction_diagnostics["order_history"]
        for k, orders in enumerate(history):
            self.assertEqual(orders, list(range(2, sel.orders[k]+1)))
        d = s.construction_diagnostics
        self.assertEqual(d["model_evaluations"], 8+sum(o-2 for o in sel.orders))
        self.assertEqual(sel.summary()["rounds"], len(sel.rounds))

    def test_sampler_default_and_stratified_option(self):
        law, inp, model = exp_case()
        self.assertEqual(ss.StagedOrder(max_order=6).sampler, "iid")
        s = ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=6, atol=1e-8, rtol=0, sampler="stratified",
                                                            seed=2), distribution=law)
        self.assertEqual(s.order_selection.sampler["sampler"], "stratified")
        self.assertTrue(set(s.order_selection.statuses) <= {"resolved", "order_limit"})
        self.assertIn("resolved", s.order_selection.statuses)

    def test_budget_stops_after_highest_ranked_prefix(self):
        law, inp, model = exp_case()
        policy = ss.StagedOrder(max_order=6, atol=1e-8, rtol=0, seed=2, max_model_evaluations=8+3)
        s = ss.SROM.build(inp, model, order=policy, distribution=law)
        sel = s.order_selection
        self.assertEqual(sel.stop_reason, "budget_exhausted")
        self.assertEqual(s.construction_diagnostics["model_evaluations"], 11)
        self.assertIn("budget_exhausted", sel.statuses)
        with self.assertRaisesRegex(ValueError, "base build"):
            ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=6, max_model_evaluations=7), distribution=law)

    def test_incremental_provider_states_are_released(self):
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        inp = ss.InputSROM([[-1., .2, .3], [.5, -.4, .1], [1.2, .8, -.6], [-.3, -1., .9]], [.25]*4)
        provider = StandInProvider()
        s = ss.SROM.build(inp, provider, order=ss.StagedOrder(max_order=5, atol=1e-2, rtol=0, seed=1),
                          distribution=law)
        kinds = {c[0] for c in provider.calls}
        self.assertLessEqual({"open", "extend", "release"}, kinds)
        self.assertNotIn("jets", kinds)
        self.assertEqual(provider.states, {})
        refinements = s.construction_diagnostics["refinements"]
        self.assertTrue(all(not r["reruns"] for r in refinements))
        kept = StandInProvider()
        t = ss.SROM.build(inp, kept, order=ss.StagedOrder(max_order=5, atol=1e-2, rtol=0, seed=1,
                                                           keep_states=True), distribution=law)
        self.assertEqual(len(kept.states), 4)
        t.release_states(kept)

    def test_not_decaying_stop_and_continue(self):
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        inp = ss.optimize_input_srom(law, 16, seed=3, max_seconds=None)
        model = ss.SparrowModel('ishigami')
        stop = ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=6, atol=1e-3, rtol=0, seed=5),
                             distribution=law).order_selection
        self.assertIn("not_decaying", stop.statuses)
        flagged = stop.construction["not_decaying_flags"]
        self.assertEqual(flagged, [k for k, s in enumerate(stop.statuses) if s == "not_decaying"])
        # Stopped cells back off to the order with the smallest guard-window score.
        backed = stop.construction["backed_off"]
        self.assertTrue(backed)
        for k, old, new, windows in backed:
            self.assertIn(k, flagged)
            self.assertEqual(new, 2+int(np.argmin(windows)))
            self.assertLess(new, old)
            self.assertEqual(stop.orders[k], new)
        last = ss.SROM.build(inp, model, order=stop, distribution=law)
        self.assertEqual(tuple(last.orders), stop.orders)
        go = ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=6, atol=1e-3, rtol=0, seed=5,
                                                             on_nondecay="continue"), distribution=law)
        sel = go.order_selection
        self.assertNotIn("not_decaying", sel.statuses)
        self.assertTrue(set(flagged) <= set(sel.construction["not_decaying_flags"]))
        self.assertEqual(sel.construction["backed_off"], [])

    def test_back_off_is_a_truncation(self):
        law = ss.Independent([ss.Uniform(-np.pi, np.pi)]*3)
        inp = ss.optimize_input_srom(law, 16, seed=3, max_seconds=None)
        s = ss.SROM.build(inp, ss.SparrowModel('ishigami'),
                          order=ss.StagedOrder(max_order=6, atol=1e-3, rtol=0, seed=5), distribution=law)
        last = s.construction_diagnostics["refinements"][-1]
        backed = s.order_selection.construction["backed_off"]
        self.assertEqual(last["truncated"], sorted([k, old, new] for k, old, new, _ in backed))
        self.assertEqual((last["model_evaluations"], last["raised"]), (0, []))

    def test_insufficient_samples_and_fallback(self):
        law, inp, model = exp_case()
        tight = dict(max_order=6, atol=1e-8, rtol=0, min_effective_samples=10**6, pilot_samples=800,
                     max_pilot_samples=1600, seed=2)
        s = ss.SROM.build(inp, model, order=ss.StagedOrder(**tight), distribution=law)
        self.assertEqual(set(s.order_selection.statuses), {"insufficient_samples"})
        self.assertEqual(s.order_selection.orders, (2,)*8)
        f = ss.SROM.build(inp, model, order=ss.StagedOrder(**tight, fallback_order=1), distribution=law)
        self.assertEqual(f.order_selection.orders, (1,)*8)

    def test_validation_and_preflight(self):
        law, inp, model = exp_case()
        for bad in (dict(max_order=2, base_order=3), dict(max_order=3, base_order=0),
                    dict(max_order=3, multiplicity="holm"), dict(max_order=3, bulk_fraction=0),
                    dict(max_order=3, fallback_order=4), dict(max_order=3, pilot_samples=10, max_pilot_samples=5)):
            with self.subTest(**bad), self.assertRaises(ValueError):
                ss.StagedOrder(**bad).validate()
        with self.assertRaises(ValueError):
            ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=7), distribution=law)  # provider limit
        with self.assertRaises(ValueError):
            ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=4))                    # no distribution
        with self.assertRaises(ValueError):
            ss.SROM.build(inp, model, order=ss.StagedOrder(max_order=4), distribution=law, max_model_evaluations=50)


if __name__ == "__main__":
    unittest.main()
