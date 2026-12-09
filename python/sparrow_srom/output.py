"""Output CDFs and quantiles of a finished surrogate (no original-model calls).

IID sampling (default) keeps and sorts the outputs: inverse-CDF quantiles,
Clopper-Pearson CDF intervals, distribution-free order-statistic quantile
intervals, and the DKW simultaneous band. Randomized QMC uses replicate
t-intervals with a 1/n floor and inverts them for quantiles. See UQ_DESIGN.md,
"Output CDFs and quantiles".
"""
from dataclasses import dataclass, field
from math import log, sqrt
from time import perf_counter
import numpy as np
from scipy import stats
from scipy.stats import qmc
from . import _core
from .optimizer import _integer
from .prepared import _threads, _clamp
from .sensitivity import _iid_rows

DEFAULT_PROBABILITIES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


@dataclass(frozen=True, eq=False)
class OutputDistribution:
    """CDF values at ``thresholds`` and quantiles at ``probabilities``, with intervals.

    Intervals have level ``confidence`` and cover integration error only, not
    surrogate error. ``cdf_interval`` and ``quantile_interval`` have shape
    ``(m, 2)``; an end of a quantile interval beyond the sample is -inf or +inf.
    ``band`` is the DKW half-width of a simultaneous band for the whole CDF (IID
    only). ``n_samples`` counts points per replicate; ``evaluations`` counts all.
    ``variance`` uses denominator ``evaluations``. With ``keep_sample`` the
    sorted outputs stay available to ``cdf_at`` and ``quantile_at``.
    """
    thresholds: np.ndarray
    cdf: np.ndarray
    cdf_standard_error: np.ndarray
    cdf_interval: np.ndarray
    probabilities: np.ndarray
    quantiles: np.ndarray
    quantile_interval: np.ndarray
    mean: float
    mean_standard_error: float
    variance: float
    confidence: float
    sampler: str
    n_samples: int
    replicates: int
    evaluations: int
    seed: int | None
    band: float | None
    diagnostics: dict = field(default_factory=dict)
    _replicate_samples: np.ndarray | None = field(default=None, repr=False)
    _pooled: np.ndarray | None = field(default=None, repr=False)

    @property
    def sample_kept(self):
        return self._pooled is not None

    def _sample(self):
        if self._pooled is None:
            raise ValueError("the sample was not kept; rerun with keep_sample=True")
        return self._replicate_samples, self._pooled

    def cdf_at(self, thresholds):
        """``(cdf, standard_error, interval)`` at other thresholds, from the kept sample."""
        replicates, pooled = self._sample()
        y = _levels(thresholds, "thresholds")
        alpha = 1-self.confidence
        return _rqmc_cdf(replicates, y, alpha) if self.sampler == "rqmc" else _iid_cdf(pooled, y, alpha)

    def quantile_at(self, probabilities):
        """``(quantiles, interval)`` at other probability levels, from the kept sample."""
        replicates, pooled = self._sample()
        p = _probabilities(probabilities)
        alpha = 1-self.confidence
        if self.sampler == "rqmc":
            return _rqmc_quantiles(replicates, pooled, p, alpha)
        return _iid_quantiles(pooled, p, alpha)


def _levels(values, name):
    values = np.atleast_1d(np.asarray([] if values is None else values, dtype=float))
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite scalar or one-dimensional sequence")
    return values


def _probabilities(values):
    p = _levels(values, "probabilities")
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("probabilities must lie strictly between 0 and 1")
    return p


def _rank(n, p):
    """Smallest 1-based k with k/n >= p: the inverse-CDF order statistic."""
    k = np.ceil(n*p).astype(np.int64)
    k = np.where((k-1)/n >= p, k-1, k)
    return np.clip(k, 1, n)


def _iid_cdf(y, thresholds, alpha):
    n = len(y)
    k = np.searchsorted(y, thresholds, side="right")
    F = k/n
    se = np.sqrt(F*(1-F)/n)
    with np.errstate(invalid="ignore"):   # Clopper-Pearson; the ends at k = 0 and k = n are exact
        lower = np.where(k > 0, stats.beta.ppf(alpha/2, np.maximum(k, 1), n-k+1), 0.)
        upper = np.where(k < n, stats.beta.ppf(1-alpha/2, k+1, np.maximum(n-k, 1)), 1.)
    return F, se, np.column_stack([lower, upper])


def _iid_quantiles(y, p, alpha):
    """Inverse-CDF quantiles and order-statistic intervals [X_(l), X_(u)], each end holding with
    probability at least 1 - alpha/2 (also with atoms)."""
    n = len(y)
    q = y[_rank(n, p)-1]
    lower = stats.binom.ppf(alpha/2, n, p).astype(np.int64)
    upper = stats.binom.ppf(1-alpha/2, n, p).astype(np.int64)+1
    low = np.where(lower >= 1, y[np.clip(lower, 1, n)-1], -np.inf)
    high = np.where(upper <= n, y[np.clip(upper, 1, n)-1], np.inf)
    return q, np.column_stack([low, high])


def _rqmc_cdf(replicates, thresholds, alpha):
    """Mean of replicate CDFs; t-interval with half-width at least 1/n, the resolution of n points."""
    r, n = replicates.shape
    F = np.array([np.searchsorted(row, thresholds, side="right") for row in replicates])/n
    mean, se = F.mean(axis=0), F.std(axis=0, ddof=1)/sqrt(r)
    half = np.maximum(stats.t.ppf(1-alpha/2, r-1)*se, 1/n)
    return mean, se, np.column_stack([np.clip(mean-half, 0., 1.), np.clip(mean+half, 0., 1.)])


def _rqmc_quantiles(replicates, pooled, probabilities, alpha):
    """Pooled inverse-CDF quantiles; intervals invert the pointwise CDF intervals (the hull of
    sample values whose CDF interval contains p, always including the estimate)."""
    r, n = replicates.shape
    total = len(pooled)
    ranks = _rank(total, probabilities)
    quantiles = pooled[ranks-1]
    intervals = np.empty((len(probabilities), 2))
    for j, (p, k) in enumerate(zip(probabilities, ranks)):
        width = max(64, 8*r)
        while True:
            first, stop = max(0, k-1-width), min(total, k+width)
            candidates = np.arange(first, stop)
            F, _, bounds = _rqmc_cdf(replicates, pooled[candidates], alpha)
            inside = candidates[(bounds[:, 0] <= p) & (p <= bounds[:, 1])]
            a = min(inside[0], k-1) if len(inside) else k-1
            b = max(inside[-1], k-1) if len(inside) else k-1
            if (a > first or first == 0) and (b < stop-1 or stop == total):
                break
            width *= 2
        below = a == 0 and p <= 1/n          # F = 0 below the sample, with half-width 1/n
        intervals[j] = (-np.inf if below else pooled[a], np.inf if b == total-1 else pooled[b+1])
    return quantiles, intervals


def _cell_evaluator(surrogate, backend, threads):
    """Values and cell IDs of internal draws (which lie in the law's support by construction)."""
    if backend == "cpu":
        scratch, threads = surrogate.make_scratch(), _threads(threads)
        def evaluate(x):
            out, ids = np.empty(len(x)), np.empty(len(x), dtype=np.uintp)
            _core.predict_into(surrogate._atlas, _clamp(surrogate, np.ascontiguousarray(x)), out, scratch, ids, None,
                               threads)
            return out, ids
        return evaluate
    if backend == "cuda":
        import cupy
        device = surrogate.to_gpu()
        def evaluate(x):
            points = device.prepare(x)
            return cupy.asnumpy(device.predict(points)), cupy.asnumpy(points.cell_ids)
        return evaluate
    raise ValueError("backend must be 'cpu' or 'cuda'")


def _tail_cells(surrogate, values, ids, probabilities, quantiles):
    """Cells holding the points beyond the outermost requested quantile on each side of the median."""
    n_cells = len(surrogate.orders)
    selection = getattr(surrogate, "order_selection", None)
    statuses = list(selection.statuses) if selection is not None and len(selection.statuses) == n_cells else None
    result = {}
    for side, pick in (("lower", probabilities < 0.5), ("upper", probabilities > 0.5)):
        if not np.any(pick):
            continue
        j = np.flatnonzero(pick)[np.argmin(probabilities[pick]) if side == "lower" else np.argmax(probabilities[pick])]
        beyond = values <= quantiles[j] if side == "lower" else values >= quantiles[j]
        counts = np.bincount(ids[beyond].astype(np.intp), minlength=n_cells)
        order = np.argsort(-counts, kind="stable")
        order = order[counts[order] > 0]
        total = int(counts.sum())
        cells = []
        for k in order:
            entry = {"cell": int(k), "count": int(counts[k]), "share": counts[k]/total,
                     "order": int(surrogate.orders[k])}
            if statuses is not None:
                entry["status"] = statuses[k]
            cells.append(entry)
        shares = np.cumsum([c["share"] for c in cells])
        result[side] = {"level": float(probabilities[j]), "quantile": float(quantiles[j]), "points": total,
                        "cells": cells, "cells_for_90_percent": int(np.searchsorted(shares, 0.9-1e-12)+1),
                        "not_resolved": None if statuses is None else
                        [c["cell"] for c in cells if c["status"] != "resolved"]}
    return result


def _summarize(surrogate, values, ids, replicates, thresholds, probabilities, confidence, sampler, n_samples,
               seed, keep_sample, diagnostics):
    alpha = 1-confidence
    pooled = np.sort(values)
    mean = float(np.mean(values))
    variance = float(np.mean((values-mean)**2))
    if not np.isfinite([mean, variance]).all():
        raise FloatingPointError("nonfinite surrogate outputs")
    if sampler == "rqmc":
        F, se, cdf_interval = _rqmc_cdf(replicates, thresholds, alpha)
        q, q_interval = _rqmc_quantiles(replicates, pooled, probabilities, alpha)
        means = replicates.mean(axis=1)
        mean_se, band = float(means.std(ddof=1)/sqrt(len(means))), None
    else:
        F, se, cdf_interval = _iid_cdf(pooled, thresholds, alpha)
        q, q_interval = _iid_quantiles(pooled, probabilities, alpha)
        mean_se, band = sqrt(variance/(len(values)-1)), sqrt(log(2/alpha)/(2*len(pooled)))
    counts = np.bincount(ids.astype(np.intp), minlength=len(surrogate.orders))
    counts.setflags(write=False)
    diagnostics = {**diagnostics, "cell_counts": counts,
                   "tail_cells": _tail_cells(surrogate, values, ids, probabilities, q)}
    if keep_sample:
        pooled.setflags(write=False)
        if replicates is not None:
            replicates.setflags(write=False)
    else:
        pooled = replicates = None
    arrays = [thresholds, F, se, cdf_interval, probabilities, q, q_interval]
    for a in arrays:
        a.setflags(write=False)
    return OutputDistribution(*arrays, mean, mean_se, variance, confidence, sampler, n_samples,
                              diagnostics["replicates"], len(values), seed, band, diagnostics, replicates, pooled)


def _check(thresholds, probabilities, confidence):
    thresholds = _levels(thresholds, "thresholds")
    probabilities = _probabilities(probabilities)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return thresholds, probabilities, float(confidence)


def output_distribution(surrogate, n_samples=100000, *, thresholds=None, probabilities=DEFAULT_PROBABILITIES,
                        confidence=0.95, seed=1, sampler="iid", replicates=None, batch_size=8192, threads=1,
                        backend="cpu", keep_sample=True):
    """Output CDF values and quantiles of the surrogate (see ``SROM.output_distribution``)."""
    started = perf_counter()
    law = surrogate.distribution
    if law is None:
        raise ValueError("output distributions require a declared input distribution")
    thresholds, probabilities, confidence = _check(thresholds, probabilities, confidence)
    n = _integer(n_samples, "n_samples", 2)
    seed = _integer(seed, "seed", 0)
    batch_size = _integer(batch_size, "batch_size")
    if sampler not in ("iid", "rqmc"):
        raise ValueError("sampler must be 'iid' or 'rqmc'")
    points = getattr(law, "points", None)                    # an Empirical law: exact averages over its points
    if points is not None:
        if sampler == "rqmc":
            raise ValueError("an Empirical distribution has no map from the unit cube: its statistics are exact "
                             "averages over its points (keep the default sampler)")
        if replicates not in (None, 1):
            raise ValueError("an Empirical distribution's statistics use its points once")
        sampler, replicates, n = "points", 1, len(points)
    elif sampler == "iid":
        if replicates not in (None, 1):
            raise ValueError("IID sampling uses one replicate")
        replicates = 1
    else:
        if n & (n-1):
            raise ValueError("randomized QMC needs n_samples to be a power of two")
        replicates = 8 if replicates is None else _integer(replicates, "replicates", 2)
    evaluate = _cell_evaluator(surrogate, backend, threads)
    d = law.dimension
    values, ids = np.empty(n*replicates), np.empty(n*replicates, dtype=np.uintp)
    for r in range(replicates):
        if sampler == "points":
            pass
        elif sampler == "iid":   # row-major stream: the sample does not depend on batch_size
            stream = np.random.default_rng(np.random.SeedSequence([seed, 6]))
            draw = lambda rows: _iid_rows(law, stream, rows)
        else:
            points = qmc.Sobol(d, scramble=True, seed=np.random.default_rng(np.random.SeedSequence([seed, 7, r])))
            draw = lambda rows, points=points: law.transform_uniform(points.random(rows))
        for start in range(0, n, batch_size):
            rows = min(batch_size, n-start)
            at = slice(r*n+start, r*n+start+rows)
            values[at], ids[at] = evaluate(points[start:start+rows] if sampler == "points" else draw(rows))
    grouped = np.sort(values.reshape(replicates, n), axis=1) if sampler == "rqmc" else None
    diagnostics = {"elapsed_seconds": None, "backend": backend, "threads": threads, "batch_size": batch_size,
                   "replicates": replicates,
                   "intervals": ("replicate t-intervals, half-width >= 1/n; quantiles by inversion"
                                 if sampler == "rqmc" else "Clopper-Pearson and order statistics"
                                 + (" over the Empirical distribution's points (n_samples and seed unused)"
                                    if sampler == "points" else ""))}
    result = _summarize(surrogate, values, ids, grouped, thresholds, probabilities, confidence, sampler, n, seed,
                        keep_sample, diagnostics)
    result.diagnostics["elapsed_seconds"] = perf_counter()-started
    return result


def prepared_output_distribution(prepared, surrogate, *, thresholds=None, probabilities=DEFAULT_PROBABILITIES,
                                 confidence=0.95, keep_sample=True, threads=1):
    thresholds, probabilities, confidence = _check(thresholds, probabilities, confidence)
    if len(prepared) < 2:
        raise ValueError("prepared output distributions require at least two IID points")
    values = prepared.predict(surrogate, threads=threads)
    diagnostics = {"backend": "cpu", "prepared_points": True, "replicates": 1,
                   "intervals": "Clopper-Pearson and order statistics"}
    return _summarize(surrogate, values, np.asarray(prepared.cell_ids), None, thresholds, probabilities, confidence,
                      "prepared", len(values), None, keep_sample, diagnostics)
