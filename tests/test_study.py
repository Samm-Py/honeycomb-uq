"""Ask-tell studies (honeycomb_uq.study): the workflow asks for runs, the user tells results back.

The gate for the ask-tell interface: a study driven by a model reproduces workflow.run bit for bit (bounded and capped
full cells, failed runs, reduced cells); its stop signal passes the workflow's handling of failed runs; and a study kept
in a folder round-trips through its CSV files (coefficient and derivative columns, partial and failed answers, drift
inside and outside the tolerance, a changed problem refused, a changed environment warned about, a fresh process).
The model is f(x) = exp(a.x) (exact TSEs, full and directional, in any dimension), so nothing compiled is needed.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from math import exp, factorial, fsum, prod
from pathlib import Path

import numpy as np

import honeycomb_uq as ss
from honeycomb_uq import workflow
from honeycomb_uq.study import Run, _Stop, _names, multi_indices_cached, run_model

N = 20_000                      # draws the workflow averages over (100,000 in the paper; fewer keeps the tests quick)
_quiet = warnings.catch_warnings()


def setUpModule():
    _quiet.__enter__()                                  # failed runs are expected here: no FailedRunWarning noise
    warnings.simplefilter("ignore", workflow.FailedRunWarning)


def tearDownModule():
    _quiet.__exit__(None, None, None)


class Exp:
    """f(x) = exp(a.x), normalized TSEs exact: c_alpha = exp(a.x) v^alpha / alpha!, v = a (full) or B^T a
    (directional). A failed run where x[0] > `fail_above`: NaN, or with `raises` the batch raises."""

    def __init__(self, a, fail_above=None, raises=False, from_order=0):
        self.a, self.fail_above, self.raises = np.asarray(a, dtype=float), fail_above, raises
        self.from_order = from_order                    # runs of lower orders never fail (a raise can fail alone)

    def _rows(self, x, vs, order):
        """Plain Python arithmetic in a fixed order with correctly rounded sums, so a row never depends on the batch it
        is computed in or on how its arrays sit in memory (numpy's einsum and matmul can differ in the last bit)."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        alphas = multi_indices_cached(vs.shape[1], order)
        rows = np.empty((len(x), len(alphas)))
        for k in range(len(x)):
            base = exp(fsum(float(xi)*float(ai) for xi, ai in zip(x[k], self.a)))
            for j, alpha in enumerate(alphas):
                term = base
                for v, p in zip(vs[k], alpha):
                    term *= float(v)**p
                rows[k, j] = term/prod(factorial(p) for p in alpha)
        if self.fail_above is not None and order >= self.from_order:
            bad = x[:, 0] > self.fail_above
            if self.raises and bad.any():               # as a crashed solver: the whole batch raises
                raise RuntimeError("the solver did not converge")
            rows[bad] = np.nan
        return rows

    def jets(self, x, order):
        x = np.atleast_2d(x)
        return self._rows(x, np.tile(self.a, (len(x), 1)), order)

    def directional_jets(self, x, bases, order):
        bases = np.asarray(bases, dtype=float)
        vs = np.array([[fsum(float(b)*float(ai) for b, ai in zip(basis[:, j], self.a)) for j in range(basis.shape[1])]
                       for basis in bases])
        return self._rows(x, vs, order)


def bounded():
    law = ss.Independent([ss.Uniform(0., 1.), ss.Uniform(0., 1.)])
    return ss.problem(law, eps=3e-3, P=4, costs=workflow.coefficient_costs(2, 4)), Exp([1.5, -1.])


def capped():
    law = ss.Independent([ss.Normal(0., .3), ss.Normal(0., .3)])
    return ss.problem(law, eps=1e-3, P=4, costs=workflow.coefficient_costs(2, 4)), Exp([1., .7])


def reduced():
    d = 6
    vectors = np.linalg.qr(np.random.default_rng(3).standard_normal((d, d)))[0]
    law = ss.MultivariateNormal(np.zeros(d), vectors @ np.diag([1., .5, .05, .02, .01, .005]) @ vectors.T)
    return (ss.problem(law, eps=1e-2, P=3, costs=workflow.coefficient_costs(d, 3, rank=2), rank=2, B=4),
            Exp(.6*vectors[:, 0]-.4*vectors[:, 1]+.05*vectors[:, 2]))


def supplied():
    """Supplied directions: two orthonormal directions of six independent normal inputs, the response leaning slightly
    off their plane (so the floor's TSE steps have something to measure)."""
    d = 6
    vectors = np.linalg.qr(np.random.default_rng(5).standard_normal((d, d)))[0]
    law = ss.Independent([ss.Normal(0., .4)]*d)
    return (ss.problem(law, eps=1e-2, P=3, costs=workflow.coefficient_costs(d, 3, rank=2), directions=vectors[:, :2],
                       B=4), Exp(.8*vectors[:, 0]-.5*vectors[:, 1]+.005*vectors[:, 3]))


def supplied_lognormal():
    """supplied(), with lognormal inputs: the plane's cap from draws (a fixed seed), so a reopened study agrees."""
    problem, model = supplied()
    law = ss.Independent([ss.Lognormal.from_mean_std(1., .4)]*6)
    return ss.problem(law, eps=1e-2, P=3, costs=problem.costs, directions=problem.directions, B=4), model


def supplied_empirical():
    """supplied(), with an Empirical law: no cap, its points projected onto the plane."""
    problem, model = supplied()
    law = ss.Empirical(ss.Independent([ss.Lognormal.from_mean_std(1., .4)]*6).sample(3000, 8))
    # the points' spreads differ a little, so the projection (orthogonal in the standardized metric) leaves a floor
    # of about 2.4% here: a target above it, so that cells are built
    return ss.problem(law, eps=5e-2, P=3, costs=problem.costs, directions=problem.directions, B=4,
                      directions_kind="plane"), model


def assert_same(test, a, b, path="report"):
    """Bit-identical reports (objects such as surrogates are compared through their predictions elsewhere)."""
    if isinstance(a, dict):
        test.assertEqual(set(a), set(b), path)
        for k in a:
            assert_same(test, a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)) and a and not isinstance(a[0], (float, int, np.number)):
        test.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(test, x, y, f"{path}[{i}]")
    elif hasattr(a, "predict") or isinstance(a, ss.InputSROM):
        return
    else:
        A, B = np.asarray(a), np.asarray(b)
        same = A.shape == B.shape and (np.array_equal(A, B, equal_nan=True) if A.dtype.kind in "fc" else
                                       np.array_equal(A, B))
        test.assertTrue(same, f"{path}: {a!r} != {b!r}")


def direct(problem, model):
    import dataclasses
    return workflow.run(dataclasses.replace(problem, model=model), n=N)


def fill(path, model, out, derivatives=False, only=None):
    """What the person running the model does: run it at a request file's rows and fill its answer columns (all rows,
    or `only` the first so many); `derivatives` writes D^alpha f in d_... columns instead of coefficients. Returns
    `out`."""
    path = Path(path)
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    header = list(rows[0])
    d = sum(1 for k in header if k[0] == "x" and k[1:].isdigit())
    directions = {}
    companion = path.with_name(path.stem+"_directions.csv")
    if companion.exists():
        with open(companion, newline="") as handle:
            for r in csv.DictReader(handle):
                directions.setdefault(r["id"], []).append((int(r["direction"]), [float(r[f"v{i+1}"]) for i in range(d)]))
    runs = [Run(r["id"], np.array([float(r[f"x{i+1}"]) for i in range(d)]), int(r["order"]),
                None if r["id"] not in directions else np.array([v for _, v in sorted(directions[r["id"]])]).T)
            for r in rows]
    got = run_model(model, runs[:only])
    names = [k for k in header if k == "value" or k.startswith("c_")]
    for r, run in zip(rows, runs):
        if run.id not in got:
            continue
        if got[run.id] is None or isinstance(got[run.id], str):     # the model's error where it raised one
            r["status"], r["reason"] = "failed", got[run.id] or "solver diverged"
            continue
        r["status"] = "ok"
        index = {a: k for k, a in enumerate(multi_indices_cached(run.coordinates, run.order))}
        for name in names:
            alpha = (0,)*run.coordinates if name == "value" else tuple(int(a) for a in name[2:].split("_"))
            if alpha in index:
                value = got[run.id][index[alpha]]
                r[name] = repr(float(value*prod(factorial(a) for a in alpha) if derivatives else value))
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["d"+k[1:] if derivatives and k.startswith("c_") else k for k in header])
        for r in rows:
            writer.writerow([r[k] for k in header])
    return Path(out)


def answer_files(request):
    return [p for p in request.files if not p.name.endswith("_directions.csv")]


class ReplayTests(unittest.TestCase):
    """A study driven by the model equals workflow.run."""

    def check(self, make, model=None):
        problem, exp = make()
        model = exp if model is None else model
        report, state = direct(problem, model)
        study = ss.Study(problem, n=N)
        requests = []
        while (request := study.ask()) is not None:
            requests.append(request)
            study.tell(run_model(model, request.runs))
        assert_same(self, report, study.result[0])
        x = problem.law.sample(2000, 3)
        if "srom" in state:
            np.testing.assert_array_equal(study.surrogate.predict(x), state["srom"].predict(x))
        return report, requests

    def test_bounded(self):
        report, requests = self.check(bounded)
        self.assertGreaterEqual(len(requests), 2)
        self.assertEqual(sorted({r.order for r in requests[0].runs}), [0, 4])     # the pilot: one request

    def test_capped(self):
        report, _ = self.check(capped)
        self.assertIsNotNone(report["alpha"])

    def test_failed_runs(self):
        report, _ = self.check(bounded, Exp([1.5, -1.], fail_above=.9))       # a pilot node fails
        failed = report.get("first_failed", [])+[f for b in report["builds"] for f in b.get("failed", [])]
        self.assertTrue(failed, "the case must have failed runs")

    def test_failed_runs_raising(self):
        report, _ = self.check(bounded, Exp([1.5, -1.], fail_above=.9, raises=True))
        reasons = {f["reason"] for f in report.get("first_failed", [])}
        self.assertEqual(reasons, {"RuntimeError: the solver did not converge"})   # as the model's own error

    def test_failed_raise(self):
        report, _ = self.check(bounded, Exp([1.5, -1.], fail_above=.75, from_order=1))
        raises = [f for b in report["builds"] for f in b.get("failed", []) if f["raise"]]
        self.assertTrue(raises and not report.get("first_failed"), "a raise must fail where its plain run did not")

    def test_reduced_cells(self):
        report, requests = self.check(reduced)
        kinds = {(r.order, None if r.directions is None else r.directions.shape[1]) for r in requests[0].runs}
        self.assertEqual(kinds, {(0, None), (3, 2), (3, 1)})    # plain runs, the TSE at the mean, the floor steps (P)

    def test_supplied_directions(self):
        report, requests = self.check(supplied)
        problem, _ = supplied()
        kinds = {(r.order, None if r.directions is None else r.directions.shape[1]) for r in requests[0].runs}
        self.assertEqual(kinds, {(0, None), (3, 2), (3, 1)})    # plain runs, the TSE at the mean, the floor steps (P)
        B = np.asarray(problem.directions)
        along = [r for q in requests for r in q.runs if r.directions is not None and r.directions.shape[1] == 2]
        self.assertTrue(all(np.array_equal(r.directions, B) for r in along))
        on = [r.x for q in requests for r in q.runs if r.directions is None or r.directions.shape[1] == 2]
        P = B @ np.linalg.pinv(B)
        self.assertLess(max(np.max(np.abs(x-P @ x)) for x in on), 1e-12)      # every run on the plane
        self.assertGreater(report["floor_red"], 0.)

    def test_reduced_cells_failed_node(self):
        problem, exp = reduced()
        report, requests = self.check(reduced, Exp(exp.a, fail_above=1.23))    # the 6th and 15th nodes fail
        self.assertEqual(len(report.get("first_failed", [])), 2)
        floor = [{r.id for r in q.runs if r.directions is not None and r.directions.shape[1] == 1} for q in requests]
        self.assertTrue(floor[0] and floor[1] and not floor[0] & floor[1], "the floor's runs are asked for again")

    def test_stop_signal_is_not_a_failed_run(self):
        self.assertFalse(issubclass(_Stop, Exception))

        def stops(idx):
            raise _Stop
        with self.assertRaises(_Stop):
            workflow.attempt(stops, 3)


class FolderTests(unittest.TestCase):
    """A study kept in a folder, told through filled request files."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.problem, cls.model = bounded()
        cls.report, cls.state = direct(cls.problem, cls.model)
        cls.finished = cls.root/"finished"
        cls.drive(cls.finished, cls.problem, cls.model)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    @staticmethod
    def drive(folder, problem, model, derivatives=False, half=False):
        """Round after round, each from the folder alone (Study.open), until the workflow finishes."""
        ss.Study.create(folder, problem, n=N)
        inbox = folder.parent/(folder.name+"_inbox")
        inbox.mkdir()
        rounds = 0
        while True:
            study = ss.Study.open(folder)
            request = study.ask()
            if request is None:
                return study, rounds
            for k, path in enumerate(answer_files(request)):
                only = (len(request.runs)+1)//2 if half and rounds % 2 == 0 else None
                filled = fill(path, model, inbox/f"{rounds:02d}_{k}_{path.name}", derivatives, only)
                study.tell(filled)
            rounds += 1

    def test_round_trip(self):
        study = ss.Study.open(self.finished)
        self.assertIsNone(study.ask())
        assert_same(self, self.report, study.result[0])
        x = self.problem.law.sample(2000, 3)
        np.testing.assert_array_equal(study.surrogate.predict(x), self.state["srom"].predict(x))
        saved = ss.SROM.load(self.finished/"result"/"surrogate.npz")
        np.testing.assert_array_equal(saved.predict(x), self.state["srom"].predict(x))
        self.assertEqual(json.loads((self.finished/"result"/"summary.json").read_text())["outcome"],
                         self.report["outcome"])

    def test_partial_answers(self):
        study, rounds = self.drive(self.root/"half", self.problem, self.model, half=True)
        assert_same(self, self.report, study.result[0])
        self.assertGreater(rounds, len(self.report["builds"])+1)

    def test_failed_runs_marked_failed(self):
        model = Exp([1.5, -1.], fail_above=.9)
        report, _ = direct(self.problem, model)
        study, _ = self.drive(self.root/"failed", self.problem, model)
        mine = study.result[0]
        told = [f.pop("reason") for f in mine["first_failed"]]
        self.assertEqual(set(told), {"FailedRun: solver diverged"})     # the reason written in the file
        for f in report["first_failed"]:
            f.pop("reason")
        assert_same(self, report, mine)

    def test_supplied_directions_round_trip(self):
        problem, model = supplied()
        report, state = direct(problem, model)
        study, _ = self.drive(self.root/"supplied", problem, model)
        assert_same(self, report, study.result[0])
        reopened = ss.Study.open(self.root/"supplied")
        self.assertIsNone(reopened.ask())                                       # finished: the replay needs no runs
        np.testing.assert_array_equal(np.asarray(reopened.problem.directions), np.asarray(problem.directions))
        x = problem.law.sample(2000, 3)
        np.testing.assert_array_equal(reopened.surrogate.predict(x), state["srom"].predict(x))

    def test_non_gaussian_supplied_round_trip(self):
        problem, model = supplied_lognormal()
        report, state = direct(problem, model)
        study, _ = self.drive(self.root/"lognormal", problem, model)
        assert_same(self, report, study.result[0])
        reopened = ss.Study.open(self.root/"lognormal")
        self.assertIsNone(reopened.ask())
        x = problem.law.sample(2000, 3)
        np.testing.assert_array_equal(reopened.surrogate.predict(x), state["srom"].predict(x))

    def test_empirical_supplied_round_trip(self):
        problem, model = supplied_empirical()
        report, state = direct(problem, model)
        study, _ = self.drive(self.root/"empirical", problem, model)
        assert_same(self, report, study.result[0])
        reopened = ss.Study.open(self.root/"empirical")
        self.assertIsNone(reopened.ask())
        x = problem.law.points[:2000]
        np.testing.assert_array_equal(reopened.surrogate.predict(x), state["srom"].predict(x))

    def test_superseded_runs_kept(self):
        problem, exp = reduced()
        model = Exp(exp.a, fail_above=1.23)                 # two first-step nodes fail: floor runs asked again
        report, _ = direct(problem, model)
        study, _ = self.drive(self.root/"superseded", problem, model)
        mine = study.result[0]
        for r in (report, mine):
            for f in r["first_failed"]:
                f.pop("reason")
        assert_same(self, report, mine)
        self.assertTrue(json.loads((self.root/"superseded"/"superseded.json").read_text()))

    def test_derivative_columns(self):
        study, _ = self.drive(self.root/"derivatives", self.problem, self.model, derivatives=True)
        mine, theirs = study.result[0], self.report
        self.assertEqual(mine["outcome"], theirs["outcome"])
        self.assertEqual([b["K"] for b in mine["builds"]], [b["K"] for b in theirs["builds"]])
        x = self.problem.law.sample(2000, 3)
        np.testing.assert_allclose(study.surrogate.predict(x), self.state["srom"].predict(x), rtol=1e-12)

    def shifted(self, name, relative):
        """A copy of the finished study whose pilot node s1-002 sits `relative` away, in every request and answer."""
        folder = self.root/name
        shutil.copytree(self.finished, folder)
        shutil.rmtree(folder/"result")
        for path in sorted((folder/"requests").glob("*.csv"))+sorted((folder/"answers").glob("*.csv")):
            with open(path, newline="") as handle:
                rows = list(csv.reader(handle))
            if "x1" not in rows[0]:
                continue
            column = rows[0].index("x1")
            for row in rows[1:]:
                if row[0] == "s1-002":
                    row[column] = repr(float(row[column])+relative*float(np.sqrt(1/12)))
            with open(path, "w", newline="") as handle:
                csv.writer(handle).writerows(rows)
        return folder

    def test_drift_inside_tolerance(self):
        study = ss.Study.open(self.shifted("inside", 1e-12))
        self.assertIsNone(study.ask())
        self.assertEqual(study.result[0]["outcome"], self.report["outcome"])

    def test_drift_outside_tolerance_stops(self):
        study = ss.Study.open(self.shifted("outside", 1e-6))
        with self.assertRaisesRegex(ss.DivergedError, r"s1-002 \(request 2\)"):
            study.ask()

    def test_other_problem_refused(self):
        import dataclasses
        with self.assertRaisesRegex(ValueError, "differs in: eps"):
            ss.Study.create(self.finished, dataclasses.replace(self.problem, eps=2e-3), n=N)
        self.assertEqual(ss.Study.create(self.finished, self.problem, n=N).requests,
                         ss.Study.open(self.finished).requests)
        with self.assertRaisesRegex(ValueError, "not empty"):
            ss.Study.create(self.finished/"requests", self.problem, n=N)

    def test_environment_change_warns(self):
        folder = self.root/"environment"
        shutil.copytree(self.finished, folder)
        shutil.rmtree(folder/"result")
        last = max(int(p.name[:3]) for p in (folder/"answers").glob("*.csv"))
        for p in (folder/"answers").glob(f"{last:03d}_*"):
            p.unlink()                                          # the last request not yet answered
        rounds = json.loads((folder/"environment.json").read_text())
        rounds[-1]["numpy"] = "0.0"
        (folder/"environment.json").write_text(json.dumps(rounds))
        study = ss.Study.open(folder)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            request = study.ask()
        self.assertTrue(any("software changed" in str(w.message) for w in caught))
        self.assertEqual(request.number, rounds[-1]["request"])

    def test_bad_answers_rejected(self):
        folder = self.root/"bad"
        ss.Study.create(folder, self.problem, n=N)
        study = ss.Study.open(folder)
        request = study.ask()
        path = answer_files(request)[0]
        filled = fill(path, self.model, self.root/"bad_filled.csv")
        with open(filled, newline="") as handle:
            rows = list(csv.reader(handle))

        def variant(change, name):
            copy = [list(r) for r in rows]
            change(copy)
            out = self.root/name
            with open(out, "w", newline="") as handle:
                csv.writer(handle).writerows(copy)
            return out
        unknown = variant(lambda r: r[1].__setitem__(0, "s9-999"), "unknown.csv")
        moved = variant(lambda r: r[1].__setitem__(r[0].index("x1"), "0.123"), "moved.csv")
        top = rows[0].index("c_0_4")
        missing = variant(lambda r: [row.__setitem__(top, "") for row in r[1:] if row[1] == "4"], "missing.csv")
        status = variant(lambda r: r[1].__setitem__(r[0].index("status"), "done"), "status.csv")
        for bad, message in [(unknown, "no run"), (moved, "point differs"), (missing, "needs every coefficient"),
                             (status, "status")]:
            with self.assertRaisesRegex((ValueError, KeyError), message):
                study.tell(bad)
        self.assertEqual(list((folder/"answers").glob("*.csv")), [])  # nothing kept from a rejected file

    def test_minimal_answer_file(self):
        """As a C++ writer would return it: id, status, reason and coefficients in any order (here reversed, and in
        the bracket form for one column), no order or point; a run with a gap below its highest order is refused."""
        folder = self.root/"minimal"
        ss.Study.create(folder, self.problem, n=N)
        study = ss.Study.open(folder)
        request = study.ask()
        answers = run_model(self.model, request.runs)
        names = _names(2, 4)[::-1]
        header = ["id", "status", "reason"]+[("c[0,1]" if n == "c_0_1" else n) for n in names]

        def write(path, gap=False):
            with open(path, "w", newline="") as handle:
                out = csv.writer(handle)
                out.writerow(header)
                for run in request.runs:
                    index = {a: k for k, a in enumerate(multi_indices_cached(2, run.order))}
                    cells = []
                    for n in names:
                        alpha = (0, 0) if n == "value" else tuple(int(a) for a in n[2:].split("_"))
                        skip = gap and run.order == 4 and alpha == (1, 1)
                        cells.append("" if alpha not in index or skip else repr(float(answers[run.id][index[alpha]])))
                    out.writerow([run.id, "ok", ""]+cells)
            return path
        with self.assertRaisesRegex(ValueError, "gives part of order 2"):
            study.tell(write(self.root/"gap.csv", gap=True))
        study.tell(write(self.root/"minimal.csv"))
        reference = ss.Study(self.problem, n=N)
        reference.tell(run_model(self.model, reference.ask().runs))
        self.assertEqual([r.id for r in study.ask().runs], [r.id for r in reference.ask().runs])

    def test_resume_in_fresh_process(self):
        folder = self.root/"fresh"
        ss.Study.create(folder, self.problem, n=N)
        request = ss.Study.open(folder).ask()
        for k, path in enumerate(answer_files(request)):
            ss.Study.open(folder).tell(fill(path, self.model, self.root/f"fresh_{k}.csv"))
        code = ("import honeycomb_uq as ss, json; r = ss.Study.open(%r).ask(); "
                "print(json.dumps([r.number, [run.id for run in r.runs]]))" % str(folder))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ, check=True)
        number, ids = json.loads(out.stdout.strip().splitlines()[-1])
        here = ss.Study.open(folder).ask()
        self.assertEqual((number, ids), (here.number, [r.id for r in here.runs]))
        self.assertEqual(number, 2)



class UpTo:
    """A derivative tool that stops at order `top`: a TSE of a higher order raises, as such a tool would."""

    def __init__(self, top, model):
        self.top, self.model, self.highest = top, model, 0

    def _check(self, order):
        self.highest = max(self.highest, order)
        if order > self.top:
            raise ValueError(f"this tool gives derivatives up to order {self.top}, not {order}")

    def jets(self, x, order):
        self._check(order)
        return self.model.jets(x, order)

    def directional_jets(self, x, bases, order):
        self._check(order)
        return self.model.directional_jets(x, bases, order)


class FloorSettingsTests(unittest.TestCase):
    """The reduction floor's settings in hc.problem: floor_order (default min(4, P), at most P) and floor_samples
    (default 4)."""

    law = ss.MultivariateNormal(np.zeros(6), np.diag([1., .5, .05, .02, .01, .005]))

    def make(self, P, **settings):
        return ss.problem(self.law, eps=1e-2, P=P, costs=workflow.coefficient_costs(6, P, rank=2), rank=2, **settings)

    def test_defaults(self):
        self.assertEqual([(p.floor_order, p.floor_tse) for p in (self.make(6), self.make(4), self.make(2))],
                         [(4, 4), (4, 4), (2, 4)])
        full = ss.problem(self.law, eps=1e-2, P=6, costs=workflow.coefficient_costs(6, 6))
        self.assertEqual(full.floor_tse, 0)                             # no reduction, no floor

    def test_chosen(self):
        problem = self.make(6, floor_order=2, floor_samples=8)
        self.assertEqual((problem.floor_order, problem.floor_tse), (2, 8))

    def test_refusals(self):
        for settings, message in (({"floor_order": 5}, "at most P = 4"), ({"floor_order": 0}, "at least 1"),
                                  ({"floor_order": 2.0}, "whole number"), ({"floor_samples": 0}, "at least 1"),
                                  ({"floor_samples": True}, "whole number")):
            with self.subTest(**settings), self.assertRaisesRegex(ValueError, message):
                self.make(4, **settings)
        with self.assertRaisesRegex(ValueError, "needs rank or directions"):
            ss.problem(self.law, eps=1e-2, P=4, costs=workflow.coefficient_costs(6, 4), floor_samples=8)
        with self.assertRaisesRegex(ValueError, "P >= 1"):
            ss.problem(self.law, eps=1e-2, P=0, costs=[1.], rank=2)

    def test_a_tool_that_stops_at_order_two(self):
        # Until 2026-12-18 hc.problem asked for the floor's steps at order 4 whatever P was, so every step failed here.
        model = UpTo(2, Exp(np.array([.6, -.4, .05, 0., 0., 0.])))
        report, _ = ss.Study(self.make(2), n=N).drive(model)
        self.assertEqual(model.highest, 2)
        self.assertGreater(report["floor_red"], 0.)


if __name__ == "__main__":
    unittest.main()
