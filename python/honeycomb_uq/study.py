"""Ask-tell: the workflow asks for model runs, and the user tells their results back.

The workflow (`honeycomb_uq.workflow`) reaches the model only through its TSE calls. A `Study` runs the workflow
against a stand-in model that answers from the runs told so far. At the first step that needs runs the study does
not hold, it stops and returns them as one request: every run that step needs (the first step's TSE at the mean, its
plain runs and, for reduced cells, the reduction floor's runs; or one build's new anchors and raised orders). The
user runs the model there, anywhere and in any tool, and tells the results back; the next `ask` replays the workflow
from the start with them. The asked and told runs are the study's whole state.

In memory::

    study = Study(problem(law, eps=1e-2, P=4, costs=c))     # the paper's settings; or any workflow.Problem
    while (request := study.ask()) is not None:
        study.tell({run.id: my_tse(run) for run in request.runs})
    report, state = study.result        # what workflow.run returns; study.surrogate is the delivered surrogate

In a folder, for runs made elsewhere and days apart (a new process each time)::

    study = Study.create("my_study", problem(law, eps=1e-2, P=4, costs=c))   # later: Study.open("my_study")
    request = study.ask()               # writes requests/request-01.csv (and per-rank files for directional runs)
    study.tell("filled/request-01.csv") # the same file with its empty answer columns filled in; kept in answers/

A request file has one row per run: `id`, `order` (0: a plain run), `same_point_as` (an earlier run at the same
point, whose solution a derivative tool that resumes at a point can reuse), the point `x1..xd` in physical units, and
empty answer columns: `status` (ok or failed), `reason`, `value` and one column per normalized Taylor coefficient
D^alpha f / alpha!, named by its multi-index (`c_1_0_2`); a column named `d_1_0_2` instead holds the derivative
D^alpha f, divided by alpha! on reading. A returned file needs only `id`, `status`, `reason` and the coefficient
columns, in any order; `order` and the point are checked when present. A directional run (reduced cells) is a TSE of
f(x + B t) in t, its coefficients indexed by the columns of B, which a companion file `..._directions.csv` lists
(`id`, `direction`, `v1..vd`). A file may be told in part; `ask` then returns the runs still missing.

Replay recomputes every step's anchors, directions and decisions. Told runs are matched within `tolerance` in
standardized units (each input over its standard deviation): changing the BLAS thread count moved the requested
points by about 1e-15 on a 120-input case, while a different decision moves them by a fraction of a cell. The replay
must use every told run (except in a step whose own runs failed, which changes that step's later runs); otherwise it
stops with a DivergedError naming the runs and the software recorded when they were asked for.
"""
import collections
import csv
import dataclasses
import functools
import io
import json
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from hashlib import sha256
from math import comb, factorial, prod
from pathlib import Path

import numpy as np

from . import workflow
from .surrogate import multi_indices

__all__ = ["Run", "Request", "Study", "DivergedError", "problem", "run_model"]

TOLERANCE = 1e-9
FORMAT = "sparrow-srom study"     # the folder format's tag, kept from the library's first name
FORMAT_VERSION = 1


class _Stop(BaseException):
    """Ends a replay at a step the told runs do not cover. A BaseException, so that the workflow's handling of failed
    runs (`except Exception`, which retries a batch point by point) never catches it."""


_Failed = collections.namedtuple("_Failed", "order reason")    # a run read back as failed, at its file's order


class DivergedError(RuntimeError):
    """The replay did not follow the told runs: it asked for runs other than those told for an earlier step."""


@dataclasses.dataclass
class Run:
    """One model run the workflow asks for: a TSE of `order` at `x` (physical units), along the columns of
    `directions` (d x r, physical units) or, when `directions` is None, in every input. Order 0 is a plain run.
    `same_point_as` names an earlier run at the same point (with other directions); `request` is the request that
    last asked for it."""
    id: str
    x: np.ndarray
    order: int
    directions: np.ndarray | None = None
    same_point_as: str | None = None
    request: int = 0

    @property
    def coordinates(self):
        """The number of coordinates its coefficients are indexed by (the inputs, or the directions)."""
        return len(self.x) if self.directions is None else self.directions.shape[1]

    @property
    def size(self):
        """The number of normalized Taylor coefficients its answer holds, in multi_indices order."""
        return comb(self.coordinates+self.order, self.order)


@dataclasses.dataclass
class Request:
    """The runs one step of the workflow needs. `number` counts the requests of the study (from 1); a request answered
    in part is asked again with the same number and the runs still missing. `files`: where a folder study wrote it."""
    number: int
    runs: list
    files: list = dataclasses.field(default_factory=list)

    def __len__(self):
        return len(self.runs)


def _scales(law):
    """Each input's standard deviation (the tolerance's units), or ones where the law gives none."""
    try:
        moments = np.asarray(law.raw_moments([1, 2]), dtype=float)
        scales = np.sqrt(np.maximum(moments[:, 1]-moments[:, 0]**2, 0.))
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return np.ones(law.dimension)
    return np.where(scales > 0, scales, 1.)


class _Ledger:
    """Every run asked for (`runs`, by id) and every result told (`told`, by id: (order, row), row None for a failed
    run)."""

    def __init__(self, scales, tolerance):
        self.scales, self.tolerance = scales, tolerance
        self.runs, self.told = {}, {}
        self.rows = {}                          # every told row by order: id -> {order: row, None if it failed}; a
                                                # raised run keeps its earlier rows, so each step replays its answer
        self.reasons = {}                       # failed runs told with a reason: id -> "Name: message" or text
        self._x = np.empty((0, len(scales)))
        self._ids = []

    def _near(self, x):
        if not self._ids:
            return np.empty(0, int)
        return np.flatnonzero(np.max(np.abs(self._x-x)/self.scales, axis=1) <= self.tolerance)

    def find(self, x, directions):
        """The id of the run asked for at `x` along `directions` (None: every input), or None."""
        for k in self._near(x):
            run = self.runs[self._ids[k]]
            if (run.directions is None) != (directions is None):
                continue
            if directions is None:
                return run.id
            if run.directions.shape == directions.shape:
                a, b = run.directions/self.scales[:, None], directions/self.scales[:, None]
                if np.max(np.abs(a-b)) <= self.tolerance*max(1., float(np.max(np.abs(a)))):
                    return run.id
        return None

    def at_point(self, x):
        """The first run asked for at `x`, whatever its directions, or None."""
        near = self._near(x)
        return self._ids[near[0]] if len(near) else None

    def add(self, run):
        self.runs[run.id] = run
        self._ids.append(run.id)
        self._x = np.vstack([self._x, run.x[None, :]])

    def answer(self, run_id, order):
        """The row told at `order`, or else the lowest higher-order one truncated to it (NaN for a failed run: a failed
        run reads so to the workflow); None when the run was not told to at least that order."""
        entries = {} if run_id is None else self.rows.get(run_id, {})
        orders = sorted(o for o in entries if o >= order)
        if not orders:
            return None
        size = comb(self.runs[run_id].coordinates+order, order)
        row = entries[orders[0]]
        return np.full(size, np.nan) if row is None else np.asarray(row[:size], dtype=float)


@functools.lru_cache(maxsize=None)
def _failure_class(name):
    return type(name, (Exception,), {"__module__": __name__})


def _failure(reason):
    """The error a failed run told with `reason` raises in the replay, so that the workflow records the reason as it
    would the model's own error: "RuntimeError: did not converge" raises an error named RuntimeError (never one of
    the workflow's programming-mistake errors: a told failure is always a failed run), plain text a FailedRun."""
    name, sep, message = reason.partition(": ")
    if not (sep and name.isidentifier()):
        name, message = "FailedRun", reason
    return _failure_class(name)(message)


class _StandIn:
    """The model as the replay sees it: answers from the ledger; at the first run the ledger lacks it starts
    collecting the step's runs, answering them with placeholders so the step goes on to its other calls, and stops
    the replay when a call comes from another step."""

    STEPS = {workflow.go_no_go.__code__, workflow.pilot.__code__, workflow.build.__code__}

    def __init__(self, ledger):
        self.ledger = ledger
        self.collecting, self.step, self.missing = False, None, []
        self.used, self.asked = set(), []
        self.placeholders = 0
        self.caught, self.cut = None, None         # the replay's warnings, and how many came before collecting

    def _step_frame(self):
        frame = sys._getframe(2)
        while frame is not None and frame.f_code not in self.STEPS:
            frame = frame.f_back
        return frame

    def _rows(self, xs, bases, order):
        rows, missing, reasons = [], [], []
        for i, x in enumerate(xs):
            basis = None if bases is None else bases[i]
            self.asked.append(x)
            run_id = self.ledger.find(x, basis)
            if run_id is not None:
                self.used.add(run_id)
            row = self.ledger.answer(run_id, order)
            rows.append(row)
            if row is None:
                missing.append(i)
            elif run_id in self.ledger.reasons and not np.isfinite(row).all():
                reasons.append(self.ledger.reasons[run_id])
        step = self._step_frame()
        if self.collecting and step is not self.step:
            raise _Stop
        if not missing:
            if reasons:                         # as the model failed: the batch raises, then each failed run alone
                raise _failure(reasons[0] if len(xs) == 1 else "FailedRun: a run of the batch failed")
            return rows
        if not self.collecting:
            self.collecting, self.step = True, step
            self.cut = None if self.caught is None else len(self.caught)
        for i in missing:
            basis = None if bases is None else np.array(bases[i])
            self.missing.append((xs[i].copy(), basis, order))
            rows[i] = self._placeholder(xs[i], basis, order)
        return rows

    def _placeholder(self, x, basis, order):
        """A finite stand-in row: the told lower-order coefficients where there are some (so a raised anchor keeps its
        value), else a value distinct from every other placeholder (so the step's spread is not zero)."""
        m = len(x) if basis is None else basis.shape[1]
        row = np.zeros(comb(m+order, order))
        run_id = self.ledger.find(x, basis)
        if run_id is not None and run_id in self.ledger.told and self.ledger.told[run_id][1] is not None:
            told = self.ledger.told[run_id][1]
            row[:min(len(told), len(row))] = told[:len(row)]
        else:
            self.placeholders += 1
            row[0] = float(self.placeholders)
        return row

    def jets(self, anchors, order):
        return np.array(self._rows(np.asarray(anchors, dtype=float), None, order))

    def directional_jets(self, anchors, bases, order):
        return np.array(self._rows(np.asarray(anchors, dtype=float), np.asarray(bases, dtype=float), order))


def _settings(problem, n, tolerance):
    """The study's settings, JSON-ready: every Problem field but the model and the law, the draws and the tolerance."""
    fields = {f.name: getattr(problem, f.name) for f in dataclasses.fields(problem) if f.name not in ("model", "law")}
    fields["costs"] = [float(c) for c in fields["costs"]]
    if fields.get("directions") is not None:
        fields["directions"] = np.asarray(fields["directions"], dtype=float).tolist()
    return {"problem": json.loads(json.dumps(fields, default=float)), "n": int(n), "tolerance": float(tolerance)}


def _environment():
    """What can move the numbers between rounds: this library, its compiled extension, numpy, scipy, Python, and the
    BLAS threads."""
    from . import __version__, _core
    import scipy
    try:
        digest = sha256(Path(_core.__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        digest = None
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    try:
        from threadpoolctl import threadpool_info
        threads = sorted({(p.get("internal_api"), p.get("num_threads")) for p in threadpool_info()})
        threads = [f"{api}: {k}" for api, k in threads]
    except ImportError:
        threads = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    return {"honeycomb_uq": __version__, "commit": commit, "extension_sha256": digest, "numpy": np.__version__,
            "scipy": scipy.__version__, "python": platform.python_version(), "blas_threads": threads}


def _column(name):
    """A coefficient column's kind ('c' or 'd') and multi-index, or None: `c_1_0` (also read: `c[1,0]`), `d_1_0` for a
    derivative; `value` is the order-0 coefficient."""
    name = name.strip()
    if name == "value":
        return "c", None
    match = re.fullmatch(r"([cd])_(\d+(?:_\d+)*)", name) or re.fullmatch(r"([cd])\[(\d+(?:,\d+)*)\]",
                                                                         name.replace(" ", ""))
    return (match.group(1), tuple(int(a) for a in re.split(r"[_,]", match.group(2)))) if match else None


@functools.lru_cache(maxsize=64)
def multi_indices_cached(m, order):
    """multi_indices(m, order) as tuples (cached: requests and answers read it per row)."""
    return tuple(tuple(int(a) for a in alpha) for alpha in multi_indices(m, order))


def _names_of(alpha):
    return "value" if not any(alpha) else "c_"+"_".join(str(a) for a in alpha)


def _names(m, order):
    return ["value"]+["c_"+"_".join(str(a) for a in alpha) for alpha in multi_indices_cached(m, order)[1:]]


def _by_rank(runs):
    """Runs grouped by kind: full runs first (None), then directional ones by rank."""
    groups = {}
    for run in runs:
        groups.setdefault(None if run.directions is None else run.directions.shape[1], []).append(run)
    return sorted(groups.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0))


def _rows_csv(runs, d, answers=None):
    """Runs of one kind as a request file: empty answer columns, or filled from `answers` ({id: row or None})."""
    m = runs[0].coordinates
    names = _names(m, max(r.order for r in runs))
    handle = io.StringIO()
    out = csv.writer(handle)
    out.writerow(["id", "order", "same_point_as"]+[f"x{i+1}" for i in range(d)]+["status", "reason"]+names)
    for r in runs:
        cells = [""]*(2+len(names))
        if answers is not None and r.id in answers:
            row = answers[r.id]
            if row is None or isinstance(row, str):
                cells[0], cells[1] = "failed", "" if row is None else row
            else:
                cells[0] = "ok"
                cells[2:2+r.size] = [repr(float(v)) for v in row[:r.size]]
        out.writerow([r.id, r.order, r.same_point_as or ""]+[repr(float(v)) for v in r.x]+cells)
    return handle.getvalue()


def problem(law, eps, P, costs, *, rank=None, directions=None, directions_kind=None, floor_order=None,
            floor_samples=None, B=1, budget=128, resumable=True, seed=0, d_eff=None):
    """The workflow's problem with the paper's settings, from what a user knows: the input law, the target `eps`
    (relative RMS error), the highest order `P` the derivative tool gives, and `costs`, the cost c(p) of a TSE of each
    order p = 0..P in runs (timed on the tool where possible, as workflow.timed_costs does for a model Python can
    call; workflow.coefficient_costs and workflow.measured_costs are fallbacks). Optional: `rank` for reduced cells
    (local directions per cell), or `directions`, a (D, r) basis of supplied directions (an active subspace, the
    physics, an earlier study) or an ActiveSubspace selection: every cell then lies along them, with anchors on the
    plane through the mean and the cap in that plane, for any input law (for unbounded non-Gaussian inputs the cap's
    radius comes from draws; an Empirical law has no cap). When the inputs' spreads differ, `directions_kind` says what
    a raw basis is: "gradient" if the response depends on B^T x, "plane" if B spans the plane the anchors lie on (the
    workflow projects in standard deviations, so a gradient basis's plane is B with each input's component scaled by its
    variance; an ActiveSubspace selection needs neither). With either, the reduction floor is measured by TSE steps from
    the first step's anchors, each along the discarded part of one draw: `floor_order` is their order (default min(4,
    P), at most P) and `floor_samples` the steps per anchor (default 4). More samples cut the floor's noise; each step
    costs `floor_order` coefficients. The floor is an estimate, not a bound: at order 1 a step sees only the response's
    slope across the kept directions, so a response flat across them at the anchors gives 0. The report's
    ``floor_last``, the last term's share of the floor, is large when the order may cut the steps short (always 1 at
    order 1). Also optional: the batch
    size `B` (each build adds whole batches of B anchors), the `budget` in cells, `resumable` (the tool can add
    derivatives to a finished run), the `seed`, and `d_eff` (computed by the locality check when not given).

    Settings filled in: the go/no-go first step; for reduced cells and supplied directions the cross-check over the
    2r nearest anchors (stencil "rank") and the reduction floor's steps (with supplied directions the floor is exact in
    expectation when the discarded part is independent of the kept one, as for independent normal inputs of equal
    variance; an approximation otherwise); d_eff from
    anchor_budget(law, seed=0), along the directions when they are supplied. Every other setting is workflow.Problem's
    default."""
    from .anchors import anchor_budget
    costs = [float(c) for c in costs]
    if len(costs) != int(P)+1:
        raise ValueError(f"costs must give c(p) for p = 0..{P}: {P+1} values, not {len(costs)}")
    reduced = {}
    if rank is not None or directions is not None:
        if int(P) < 1:
            raise ValueError("reduced cells and supplied directions need P >= 1: the reduction floor's TSE steps "
                             "need at least order 1")
        floor_order = min(4, int(P)) if floor_order is None else _whole(floor_order, "floor_order")
        if floor_order > int(P):
            raise ValueError(f"floor_order must be at most P = {int(P)}, the highest order the tool gives, "
                             f"not {floor_order}")
        floor_samples = 4 if floor_samples is None else _whole(floor_samples, "floor_samples")
        reduced = {"stencil": "rank", "floor_tse": floor_samples, "floor_order": floor_order}
    elif floor_order is not None or floor_samples is not None:
        raise ValueError("floor_order and floor_samples set the reduction floor, which needs rank or directions")
    if directions is not None:
        from .anchors import _Plane, _subspace
        from .directions import DirectionSelection
        if rank is not None:
            raise ValueError("give rank (local directions per cell) or directions (supplied), not both")
        selected = isinstance(directions, DirectionSelection)
        directions = _subspace(directions, law.dimension)
        if np.linalg.matrix_rank(directions) < directions.shape[1]:
            raise ValueError("supplied directions must be linearly independent")
        directions = _plane_of(law, directions, directions_kind, selected)
        _Plane(law, directions)                  # a law the plane can carry, or a clear error
    elif directions_kind is not None:
        raise ValueError("directions_kind says what supplied directions are: give directions too")
    if d_eff is None:
        d_eff = float(anchor_budget(law, seed=0, **({} if directions is None else
                                                     {"directions": directions, "cap_in_plane": True})).effective_dimension)
    return workflow.Problem(model=None, law=law, eps=float(eps), costs=costs, d_eff=float(d_eff), P=int(P), B=int(B),
                            budget=int(budget), rank=None if rank is None else int(rank), resumable=bool(resumable),
                            seed=int(seed), directions=directions, **reduced)


def _plane_of(law, basis, kind, selected):
    """The plane's directions from supplied ones. The workflow projects onto the plane orthogonally in the cell metric
    (standard deviations), so the directions a response depends on (its gradient, f = g(B^T x)) span the plane B/w^2,
    w the metric's weights: each input's component scaled by its variance. An ActiveSubspace selection already spans
    the plane (its bases are V/w); with equal spreads the two kinds coincide; otherwise the user says which."""
    if kind not in (None, "plane", "gradient"):
        raise ValueError('directions_kind must be "gradient" (the response depends on B^T x) or "plane" (B spans the '
                         'plane the anchors lie on)')
    if selected:
        if kind == "gradient":
            raise ValueError("an ActiveSubspace selection already spans the plane (its bases are V/w): pass it without "
                             "directions_kind='gradient'")
        return basis
    w = np.asarray(workflow.metric(law), dtype=float)
    if kind is None:
        if np.all(w == w[0]):
            return basis                         # equal spreads: both kinds give this plane
        raise ValueError(
            "the inputs' spreads differ, so say what the directions are: directions_kind='gradient' if the response "
            "depends on B^T x (combinations known from physics or an earlier study), or 'plane' if B spans the plane "
            "the anchors lie on (as an ActiveSubspace selection's bases do). The workflow projects in standard "
            "deviations, so a gradient direction's plane is B with each input's component scaled by its variance; "
            "taking one kind for the other can leave the response's main variation in the discarded directions")
    return basis/w[:, None]**2 if kind == "gradient" else basis


def _whole(value, name):
    """A whole number of at least 1 (not a bool or a float)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, not {value!r}")
    return int(value)


class Study:
    """Ask-tell over the workflow for one `workflow.Problem` (its `model` is not used). `n` is the number of draws the
    workflow averages over, as in `workflow.run`; `tolerance` matches told runs to the replay's (standardized units).
    Without `folder` the study lives in memory; `create` and `open` keep it in a folder."""

    def __init__(self, problem, n=100_000, tolerance=TOLERANCE, folder=None):
        self.problem = dataclasses.replace(problem, model=None)
        self.n, self.tolerance = n, tolerance
        self.folder = None if folder is None else Path(folder)
        self.ledger = _Ledger(_scales(problem.law), tolerance)
        self.requests = 0
        self._pending = None            # (number, [run ids]) of the last request
        self.superseded = set()         # told runs a failed run in their own step made obsolete
        self._result = None
        self._warned = set()

    # ---- folders

    @classmethod
    def create(cls, folder, problem, n=100_000, tolerance=TOLERANCE):
        """A new study kept in `folder` (created; it must be empty), or the study already there when its settings and
        input law are these (a different problem in the same folder is refused)."""
        from .persistence import _law_record, _write
        folder = Path(folder)
        if (folder/"study.json").exists():
            study = cls.open(folder)
            mine, theirs = _settings(problem, n, tolerance), _settings(study.problem, study.n, study.tolerance)
            record, arrays = _law_record(problem.law, True)
            saved, saved_arrays = _law_record(study.problem.law, True)
            same_law = record == saved and set(arrays) == set(saved_arrays) and \
                all(np.array_equal(arrays[k], saved_arrays[k]) for k in arrays)
            if mine != theirs or not same_law:
                changed = [k for k in mine["problem"] if mine["problem"][k] != theirs["problem"].get(k)]
                changed += [k for k in ("n", "tolerance") if mine[k] != theirs[k]]+([] if same_law else ["law"])
                raise ValueError(f"{folder} holds a study of another problem (differs in: {', '.join(changed)}); "
                                 "a new problem needs a new folder")
            return study
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"{folder} is not empty and holds no study")
        (folder/"requests").mkdir(parents=True, exist_ok=True)
        (folder/"answers").mkdir(exist_ok=True)
        record, arrays = _law_record(problem.law, True)
        _write(folder/"law.npz", "study law", arrays, {"law": record})
        meta = {"format": FORMAT, "format_version": FORMAT_VERSION, **_settings(problem, n, tolerance),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (folder/"study.json").write_text(json.dumps(meta, indent=1)+"\n")
        (folder/"environment.json").write_text("[]\n")
        return cls(problem, n, tolerance, folder)

    @classmethod
    def open(cls, folder):
        """The study kept in `folder`, with every request and answer read back."""
        from .persistence import _law_from, _read
        folder = Path(folder)
        meta = json.loads((folder/"study.json").read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{folder} holds no study")
        if meta.get("format_version", 0) > FORMAT_VERSION:
            raise ValueError(f"{folder} is a study of format {meta['format_version']}; upgrade honeycomb_uq to open it")
        record, arrays = _read(folder/"law.npz", "study law")
        problem = workflow.Problem(model=None, law=_law_from(record["law"], arrays), **meta["problem"])
        study = cls(problem, meta["n"], meta["tolerance"], folder)
        study._load()
        return study

    def _load(self):
        def key(path):
            number, issue, rank = re.fullmatch(r"request-(\d+)(?:-(\d+))?(?:_r(\d+))?\.csv", path.name).groups()
            return int(number), int(issue or 1), int(rank or 0)
        files = [p for p in (self.folder/"requests").glob("request-*.csv") if not p.name.endswith("_directions.csv")]
        by_number = {}
        for path in sorted(files, key=key):
            number = key(path)[0]
            by_number.setdefault(number, []).extend(self._read_request(path, number))
        if by_number:
            self.requests = max(by_number)
            self._pending = (self.requests, by_number[self.requests])
        if (self.folder/"superseded.json").exists():
            self.superseded = set(json.loads((self.folder/"superseded.json").read_text()))
        for path in sorted((self.folder/"answers").glob("*.csv")):
            self._tell(self._read_answers(path), exact=False)

    def _read_request(self, path, number):
        directions = {}
        companion = path.with_name(path.stem+"_directions.csv")
        if companion.exists():
            with open(companion, newline="") as handle:
                for row in csv.DictReader(handle):
                    vector = [float(row[f"v{i+1}"]) for i in range(self.problem.law.dimension)]
                    directions.setdefault(row["id"], []).append((int(row["direction"]), vector))
        ids = []
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                x = np.array([float(row[f"x{i+1}"]) for i in range(self.problem.law.dimension)])
                basis = None
                if row["id"] in directions:
                    basis = np.array([v for _, v in sorted(directions[row["id"]])]).T
                order = int(row["order"])
                if row["id"] in self.ledger.runs:
                    run = self.ledger.runs[row["id"]]
                    run.order, run.request = max(run.order, order), number
                else:
                    self.ledger.add(Run(row["id"], x, order, basis, row["same_point_as"] or None, number))
                ids.append(row["id"])
        return ids

    def _write_request(self, request):
        """The request's files: full runs in request-NN.csv, directional runs per rank in request-NN_rR.csv with
        their directions beside them; a request asked again gets request-NN-K.csv. Nothing is written when the last
        files of this request already list these runs at these orders."""
        folder, d = self.folder/"requests", self.problem.law.dimension
        issued = sorted(folder.glob(f"request-{request.number:02d}*.csv"))
        listed = {}
        for path in issued:
            if not path.name.endswith("_directions.csv"):
                with open(path, newline="") as handle:
                    for row in csv.DictReader(handle):
                        listed[row["id"]] = int(row["order"])
        if listed and all(listed.get(r.id) == r.order for r in request.runs):
            return list(issued)
        issue = len({re.match(r"request-\d+(-\d+)?", p.name).group(0) for p in issued})
        stem = f"request-{request.number:02d}"+(f"-{issue+1}" if issue else "")
        files = []
        for rank, runs in _by_rank(request.runs):
            path = folder/(stem+("" if rank is None else f"_r{rank}")+".csv")
            path.write_text(_rows_csv(runs, d))
            files.append(path)
            if rank is not None:
                companion = path.with_name(path.stem+"_directions.csv")
                handle = io.StringIO()
                out = csv.writer(handle)
                out.writerow(["id", "direction"]+[f"v{i+1}" for i in range(d)])
                for r in runs:
                    for j in range(rank):
                        out.writerow([r.id, j+1]+[repr(float(v)) for v in r.directions[:, j]])
                companion.write_text(handle.getvalue())
                files.append(companion)
        return files

    def _read_answers(self, path):
        """{id: row or a _Failed} from a returned file: the filled request file, or any CSV with `id`, `status`,
        `reason` and coefficient columns in any order (`order` and `x1..xd` are checked when present). A row's order
        is its `order` column's, or else the highest order whose coefficients it gives in full. Rows left blank are
        skipped (not yet run)."""
        answers = {}
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            columns = {name: _column(name) for name in reader.fieldnames or []}
            for k, row in enumerate(reader, start=2):
                run_id = (row.get("id") or "").strip()
                if not run_id:
                    continue
                if run_id not in self.ledger.runs:
                    raise ValueError(f"{path}, line {k}: no run {run_id!r} was asked for")
                run = self.ledger.runs[run_id]
                d = len(run.x)
                if any((row.get(f"x{i+1}") or "").strip() for i in range(d)):     # the point, when given
                    try:
                        x = np.array([float(row[f"x{i+1}"]) for i in range(d)])
                    except (KeyError, TypeError, ValueError):
                        raise ValueError(f"{path}, line {k}: run {run_id}'s point x1..x{d} is incomplete") from None
                    if np.max(np.abs(x-run.x)/self.ledger.scales) > self.tolerance:
                        raise ValueError(f"{path}, line {k}: run {run_id}'s point differs from the one asked for")
                status = (row.get("status") or "").strip().lower()
                given = {}
                for name, kind in columns.items():
                    if kind is None or not (row.get(name) or "").strip():
                        continue
                    alpha = kind[1] if kind[1] is not None else (0,)*run.coordinates
                    if len(alpha) != run.coordinates:
                        raise ValueError(f"{path}: column {name} has {len(alpha)} indices; run {run_id} is indexed "
                                         f"by {run.coordinates} coordinates")
                    value = float(row[name])
                    given[alpha] = value/prod(factorial(a) for a in alpha) if kind[0] == "d" else value
                if status not in ("", "ok", "failed"):
                    raise ValueError(f"{path}, line {k}: status {row.get('status')!r} (use ok or failed)")
                if not given and status == "":
                    continue                                    # not run yet
                stated = (row.get("order") or "").strip()
                try:
                    order = int(stated) if stated else None         # the order this file asked for
                except ValueError:
                    raise ValueError(f"{path}, line {k}: order {stated!r} is not a whole number") from None
                if order is not None and not 0 <= order <= run.order:
                    raise ValueError(f"{path}, line {k}: run {run_id} was never asked for at order {order}")
                if status == "failed":
                    answers[run_id] = _Failed(run.order if order is None else order,
                                              (row.get("reason") or "").strip() or None)
                    continue
                if order is None:                                   # the highest order given in full
                    order = -1
                    while order < run.order and all(a in given for a in multi_indices_cached(run.coordinates, order+1)
                                                    if sum(a) == order+1):
                        order += 1
                    beyond = [a for a in given if order < sum(a) <= run.order]     # a gap below a given order
                    if order < 0 or beyond:
                        absent = [a for a in multi_indices_cached(run.coordinates, order+1) if a not in given]
                        raise ValueError(f"{path}, line {k}: run {run_id} gives part of order {order+1}; missing "
                                         f"{len(absent)}, e.g. {_names_of(absent[0])}")
                alphas = list(multi_indices_cached(run.coordinates, order))
                absent = [a for a in alphas if a not in given]
                if absent:
                    raise ValueError(f"{path}, line {k}: run {run_id} needs every coefficient to order {order}; "
                                     f"missing {len(absent)}, e.g. {_names_of(absent[0])}")
                answers[run_id] = np.array([given[a] for a in alphas])
        return answers

    def _record_environment(self, number):
        path = self.folder/"environment.json"
        rounds = json.loads(path.read_text()) if path.exists() else []
        now = _environment()
        if rounds:
            before = {k: v for k, v in rounds[-1].items() if k not in ("time", "request")}
            changed = [k for k in now if json.dumps(now[k]) != json.dumps(before.get(k))]
            if changed:
                warnings.warn(f"the software changed since request {rounds[-1]['request']} "
                              f"({', '.join(f'{k}: {before.get(k)} -> {now[k]}' for k in changed)}); the replay "
                              "matches told runs within the tolerance and stops if it diverges", RuntimeWarning,
                              stacklevel=3)
        if not rounds or any(json.dumps(now[k]) != json.dumps(rounds[-1].get(k)) for k in now) or \
                rounds[-1]["request"] != number:
            rounds.append({"request": number, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **now})
            path.write_text(json.dumps(rounds, indent=1)+"\n")

    def _environment_of(self, number):
        path = None if self.folder is None else self.folder/"environment.json"
        if path is None or not path.exists():
            return None
        rounds = [r for r in json.loads(path.read_text()) if r["request"] <= number]
        return rounds[-1] if rounds else None

    # ---- ask and tell

    @property
    def result(self):
        """What `workflow.run` returns, (report, state), once `ask` has returned None; None before."""
        return self._result

    @property
    def surrogate(self):
        """The surrogate the workflow delivers, an SROM, once finished. It is the shifted expansion for a go and the
        last build otherwise, and None when only the reduction floor was reported."""
        if self._result is None:
            return None
        report, state = self._result
        if report.get("outcome") == "go":
            return workflow.shifted_expansion(dataclasses.replace(self.problem), state, report["order"])
        return state.get("srom")

    def ask(self):
        """The runs the next step needs, as a Request, or None when the workflow has finished (see `result`). A folder
        study also writes the request's files (Request.files) and, once finished, `result/`."""
        if self._result is not None:
            return None
        stand_in = _StandIn(self.ledger)
        problem = dataclasses.replace(self.problem, model=stand_in)
        out = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stand_in.caught = caught
            try:
                out = workflow.run(problem, n=self.n)
            except _Stop:
                pass
            except Exception:                   # with placeholders in play, the step may end in an error
                if not stand_in.collecting:
                    raise
        told_part = caught if not stand_in.collecting else caught[:stand_in.cut]
        self._check_used(stand_in)
        for w in told_part:                     # once each, and only while the replay ran on told runs
            key = (w.category, str(w.message))
            if key not in self._warned:
                self._warned.add(key)
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        if not stand_in.collecting:
            self._result = out
            if self.folder is not None:
                self._write_result()
            return None
        request = self._register(stand_in.missing)
        if self.folder is not None:
            self._record_environment(request.number)
            request.files = self._write_request(request)
        return request

    def _check_used(self, stand_in):
        """The replay must use every told run but those superseded. A failed run in the last request may leave some
        of its runs unused (a failed first-step node changes the draws behind the reduction floor's directions): they
        are superseded now, as the runs that replace them are asked for, and recorded (superseded.json)."""
        unused = [i for i in self.ledger.told if i not in stand_in.used and i not in self.superseded]
        if not unused:
            return
        last = self.requests
        failed_last = any(row is None for i, (_, row) in self.ledger.told.items() if self.ledger.runs[i].request == last)
        diverged = [i for i in unused if self.ledger.runs[i].request < last or not failed_last]
        if not diverged:
            self.superseded.update(unused)
            if self.folder is not None:
                (self.folder/"superseded.json").write_text(json.dumps(sorted(self.superseded))+"\n")
            return
        asked = np.array(stand_in.asked) if stand_in.asked else np.empty((0, len(self.ledger.scales)))
        lines = []
        for i in diverged[:5]:
            run = self.ledger.runs[i]
            gap = float(np.min(np.max(np.abs(asked-run.x)/self.ledger.scales, axis=1))) if len(asked) else np.inf
            lines.append(f"{i} (request {run.request}): the nearest point the replay asked for is {gap:.2e} away")
        first = min(self.ledger.runs[i].request for i in diverged)
        recorded = self._environment_of(first)
        raise DivergedError(
            f"the replay did not use {len(diverged)} told run(s) (tolerance {self.tolerance:g} in standardized "
            "units): " + "; ".join(lines) + ". The workflow took another path than the one the runs were asked for."
            + ("" if recorded is None else f" The software when request {recorded['request']} was asked: "
               f"{json.dumps({k: v for k, v in recorded.items() if k not in ('time', 'request')})}; now: "
               f"{json.dumps(_environment())}. Running in the recorded setup resumes the study."))

    def _untold(self, run_id):
        """The run is not yet told to the order it is asked for (a failed run counts as told)."""
        told = self.ledger.told.get(run_id)
        return told is None or (told[1] is not None and told[0] < self.ledger.runs[run_id].order)

    def _register(self, missing):
        """Ids for the runs a step lacks: a run asked for before (at a lower order, or not yet told) keeps its id."""
        if self._pending is not None and any(self._untold(i) for i in self._pending[1]):
            number = self._pending[0]
        else:
            self.requests += 1
            number = self.requests
        runs, seen, fresh = [], set(), 0
        for x, basis, order in missing:
            run_id = self.ledger.find(x, basis)
            if run_id is None:
                fresh += 1
                while (run_id := f"s{number}-{fresh:03d}") in self.ledger.runs:
                    fresh += 1
                self.ledger.add(Run(run_id, x, order, basis, self.ledger.at_point(x), number))
            else:
                run = self.ledger.runs[run_id]
                run.order, run.request = max(run.order, order), number
            if run_id not in seen:
                seen.add(run_id)
                runs.append(run_id)
        self._pending = (number, runs)
        return Request(number, [dataclasses.replace(self.ledger.runs[i]) for i in runs])

    def tell(self, answers):
        """Results for asked runs: a mapping from run id to its row of normalized Taylor coefficients (multi_indices
        order, at least the run's order), or to None or a reason (a string, "RuntimeError: did not converge") for a
        failed run; or, for a folder study, the path of a filled request file (or a list of them), which is kept in
        `answers/`. Runs not told stay asked for."""
        if isinstance(answers, (str, os.PathLike)) or (isinstance(answers, (list, tuple)) and answers and
                                                       isinstance(answers[0], (str, os.PathLike))):
            paths = [answers] if isinstance(answers, (str, os.PathLike)) else list(answers)
            for path in paths:
                parsed = self._read_answers(path)
                if self.folder is not None:
                    self._keep(Path(path).read_bytes(), Path(path).name)
                self._tell(parsed, exact=False)
                short = [i for i, row in parsed.items() if isinstance(row, np.ndarray) and len(row) <
                         self.ledger.runs[i].size]
                if short:
                    warnings.warn(f"{path}: {len(short)} run(s) answered below the order asked for ("
                                  f"{', '.join(short[:5])}); they stay asked for", RuntimeWarning, stacklevel=2)
            return
        answers = {k: (v if v is None or isinstance(v, str) else np.asarray(v, dtype=float).ravel())
                   for k, v in answers.items()}
        for run_id in answers:
            if run_id not in self.ledger.runs:
                raise KeyError(f"no run {run_id!r} was asked for")
        if self.folder is not None:
            d = self.problem.law.dimension
            for rank, runs in _by_rank([self.ledger.runs[i] for i in answers]):
                self._keep(_rows_csv(runs, d, answers).encode(), "told"+("" if rank is None else f"_r{rank}")+".csv")
        self._tell(answers)

    def _keep(self, data, name):
        folder = self.folder/"answers"
        count = len(list(folder.glob("*.csv")))
        (folder/f"{count+1:03d}_{name}").write_bytes(data)

    def _tell(self, answers, exact=True):
        """Store told rows. With `exact`, a row must hold the run's coefficients to the order it is asked for now;
        otherwise (rows read back from files of earlier requests) its order is the highest it holds in full."""
        for run_id, row in answers.items():
            run = self.ledger.runs[run_id]
            if row is None or isinstance(row, (str, _Failed)):
                failed = row if isinstance(row, _Failed) else _Failed(run.order, row)
                self._failed(run_id, failed.order, failed.reason)
                continue
            if exact and len(row) < run.size:
                raise ValueError(f"run {run_id}: {len(row)} coefficients for order {run.order}, {run.size} needed")
            order = run.order if exact else max(o for o in range(run.order+1)
                                                if comb(run.coordinates+o, o) <= len(row))
            size = comb(run.coordinates+order, order)
            row = np.asarray(row[:size], dtype=float)
            if not np.all(np.isfinite(row)):
                self._failed(run_id, order, None)                   # a non-finite result is a failed run
                continue
            self.ledger.reasons.pop(run_id, None)
            before = self.ledger.told.get(run_id)
            if before is not None and before[1] is not None and \
                    not np.isclose(before[1][0], row[0], rtol=1e-8, atol=1e-12):
                warnings.warn(f"run {run_id} was told the value {before[1][0]!r} before and {row[0]!r} now, at order "
                              f"{run.order}; the workflow expects a run resumed at a point to keep its value",
                              RuntimeWarning, stacklevel=3)
            self.ledger.rows.setdefault(run_id, {})[order] = row.copy()
            if before is None or before[1] is None or before[0] <= order:    # an older, lower-order file told again
                self.ledger.told[run_id] = (order, row.copy())                # never lowers what is told

    def _failed(self, run_id, order, reason):
        """A run failed at `order` (its rows of lower orders stand: a raise can fail where the plain run did not)."""
        self.ledger.rows.setdefault(run_id, {})[order] = None
        self.ledger.reasons.pop(run_id, None)
        if reason and reason.strip():
            self.ledger.reasons[run_id] = reason.strip()
        before = self.ledger.told.get(run_id)
        if before is None or before[0] <= order:
            self.ledger.told[run_id] = (order, None)

    def _write_result(self):
        from .persistence import _plain, save_surrogate
        folder = self.folder/"result"
        folder.mkdir(exist_ok=True)
        report, _ = self._result
        (folder/"summary.json").write_text(json.dumps(_plain(report), indent=1)+"\n")
        surrogate = self.surrogate
        if surrogate is not None:
            save_surrogate(surrogate, folder/"surrogate.npz")

    def drive(self, model):
        """Ask and tell until the workflow finishes, running `model` on each request (see `run_model`). Returns
        `result`."""
        while (request := self.ask()) is not None:
            self.tell(run_model(model, request.runs))
        return self._result


def run_model(model, runs):
    """Results of `model` at `runs`, {id: row or None}; `Study.drive` runs its requests through it.

    The model needs one method, `jets(x, order)`: at the points `x` (n by d), one row per point of the TSE's
    coefficients D^alpha f / alpha!, in the order of `multi_indices(d, order)`. Two are optional: `values(x)`, the n
    plain runs (without it, plain runs are TSEs of order 0), and `directional_jets(x, directions, order)`, for runs
    along directions (`directions` n by d by r), which reduced cells ask for. There is one call per kind of run (full or
    directional, rank, order). A batch that raises is run point by point; a run that raises or returns a non-finite
    value is a failed run (None)."""
    groups = {}
    for run in runs:
        key = (run.directions is None, None if run.directions is None else run.directions.shape[1], run.order)
        groups.setdefault(key, []).append(run)
    answers = {}
    for (full, _, order), group in groups.items():
        x = np.stack([r.x for r in group])

        def call(idx, group=group, x=x, full=full, order=order):
            if full and order == 0 and hasattr(model, "values"):
                return list(np.asarray(model.values(x[idx]), dtype=float)[:, None])
            if full:
                return list(model.jets(x[idx], order))
            return list(model.directional_jets(x[idx], np.stack([group[i].directions for i in idx]), order))
        rows, reasons = workflow.attempt(call, len(group))
        for run, row, reason in zip(group, rows, reasons):
            if row is not None:
                answers[run.id] = np.asarray(row, dtype=float).ravel()
            else:                               # a raised error keeps its reason; a non-finite result needs none
                answers[run.id] = None if reason in (None, "non-finite output") else reason
    return answers
