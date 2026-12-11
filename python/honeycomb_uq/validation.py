"""Optional original-model validation of a finished surrogate within an explicit budget.

See UQ_DESIGN.md, "Optional original-model validation" and "Validation API
implementation". Validation never modifies the surrogate.
"""
from dataclasses import dataclass, field
from math import ceil, sqrt
from time import perf_counter
import numpy as np
from scipy import stats
from .optimizer import _integer
from .output import _iid_quantiles
from .sensitivity import _iid_rows

ERROR_LEVELS = (0.5, 0.9, 0.95, 0.99)
DOMINANCE_LIMIT = 0.2   # largest single share of the squared error before RMSE is flagged


@dataclass(frozen=True, eq=False)
class ValidationReport:
    """Surrogate errors ``e = f_hat(x) - f(x)`` at fresh points, against the original model.

    ``scope`` is ``"global"`` (IID points from the joint law) or ``"cells"`` (IID
    points from the law conditioned on ``cells``; every metric is then
    conditional on those cells). ``status`` is ``"completed"`` or ``"incomplete"``
    (some model evaluations failed; metrics use the successful points).
    Intervals have level ``confidence`` and describe sampling uncertainty from
    ``successful`` points; none of these numbers is a guaranteed error bound.
    Surrogate errors are often heavy-tailed: ``largest_error_share`` is the share
    of the summed squared error from the single largest error, and
    ``rmse_dominated`` flags (share above 0.2) that the RMSE and its interval rest
    on a few points and are unreliable. Error quantiles and the ``tolerance``
    verdict use exact binomial intervals, valid for any error distribution.
    """
    status: str
    scope: str
    cells: tuple | None
    model: str
    seed: int
    max_model_evaluations: int
    attempted: int
    successful: int
    confidence: float
    bias: float
    bias_interval: tuple
    rmse: float
    rmse_interval: tuple
    largest_error_share: float
    rmse_dominated: bool
    normalized_rmse: float
    q2: float
    abs_error_quantiles: dict
    max_abs_error: float
    moments: dict
    per_cell: list
    order_rmse: np.ndarray
    tolerance: dict | None
    failures: list
    points: np.ndarray = field(repr=False)
    model_values: np.ndarray = field(repr=False)
    predictions: np.ndarray = field(repr=False)
    cell_ids: np.ndarray = field(repr=False)
    diagnostics: dict = field(default_factory=dict)

    def summary(self):
        """Headline numbers as a plain dictionary."""
        return {"status": self.status, "scope": self.scope, "cells": self.cells, "model": self.model,
                "successful": self.successful, "attempted": self.attempted, "bias": self.bias,
                "rmse": self.rmse, "rmse_interval": self.rmse_interval, "rmse_dominated": self.rmse_dominated,
                "normalized_rmse": self.normalized_rmse,
                "q2": self.q2, "max_abs_error": self.max_abs_error,
                "tolerance": None if self.tolerance is None else self.tolerance["status"]}


def _value_function(model):
    """Values from model.values(x); else order-0 jets (the value, no derivative work); else model(x)."""
    from .surrogate import _provider_name
    name = _provider_name(model)
    if callable(getattr(model, "values", None)):
        return model.values, name
    if callable(getattr(model, "jets", None)):
        return (lambda x: np.asarray(model.jets(x, 0))[:, 0]), name
    if callable(getattr(model, "directional_jets", None)):
        def values(x):   # an order-0 jet does not depend on the basis
            basis = np.zeros((len(x), x.shape[1], 1))
            basis[:, 0, 0] = 1.
            return np.asarray(model.directional_jets(x, basis, 0))[:, 0]
        return values, name
    if callable(model):
        return model, getattr(model, "__name__", name)
    raise TypeError("model must provide values(x), jets(x, order), directional_jets, or be callable")


def _draw(surrogate, n, seed, cells, max_draws, threads):
    """IID points from the law, or from the law conditioned on ``cells`` by rejection."""
    law = surrogate.distribution
    stream = np.random.default_rng(np.random.SeedSequence([seed, 8]))
    if cells is None:
        return _iid_rows(law, stream, n), {}
    kept, draws, chunk = [], 0, 65536
    while sum(map(len, kept)) < n and draws < max_draws:
        x = _iid_rows(law, stream, min(chunk, max_draws-draws))
        draws += len(x)
        kept.append(x[np.isin(surrogate.assign(x, threads=threads).astype(np.intp), cells)])
    points = np.concatenate(kept)[:n]
    accepted = sum(map(len, kept))
    info = {"rejection_draws": draws, "estimated_mass": accepted/draws, "rejection_cap_reached": len(points) < n}
    if len(points) < n:
        reached = np.unique(surrogate.assign(points, threads=threads)) if len(points) else []
        info["unreached_cells"] = [int(k) for k in cells if k not in set(map(int, reached))]
        info["unreached_mass_below"] = 3/draws    # one-sided 95% bound with zero hits
    return points, info


def _evaluate(values, points, batch_size):
    """Model values in batches; failed points stay NaN and are recorded, never replaced."""
    out = np.full(len(points), np.nan)
    failures = []
    for start in range(0, len(points), batch_size):
        batch = slice(start, min(start+batch_size, len(points)))
        try:
            result = np.asarray(values(points[batch]), dtype=float).reshape(-1)
        except Exception as error:      # the whole batch was attempted and failed
            failures.append({"points": list(range(batch.start, batch.stop)), "error": repr(error)})
            continue
        if len(result) != batch.stop-batch.start:
            raise ValueError(f"model returned {len(result)} values for {batch.stop-batch.start} points")
        bad = np.flatnonzero(~np.isfinite(result))
        if len(bad):
            failures.append({"points": (bad+batch.start).tolist(), "error": "nonfinite value"})
        out[batch] = result
    return out, failures


def _interval(mean, se, n, confidence):
    t = stats.t.ppf(0.5+confidence/2, max(n-1, 1))
    return mean-t*se, mean+t*se


def _paired(a, b, n, confidence):
    """Mean of a - b with its standard error and interval (paired on the same points)."""
    d = a-b
    se = float(np.std(d, ddof=1)/sqrt(n))
    return {"surrogate": float(np.mean(a)), "model": float(np.mean(b)), "difference": float(np.mean(d)),
            "standard_error": se, "interval": _interval(float(np.mean(d)), se, n, confidence)}


def _tolerance(tolerance, level, relative, absolute, model_sd, confidence):
    """Is P(|e| <= tolerance) >= level? Exact (Clopper-Pearson) interval for the fraction within."""
    from .output import _iid_cdf
    target = tolerance*model_sd if relative else tolerance
    n = len(absolute)
    fraction, _, interval = _iid_cdf(absolute, np.array([target]), 1-confidence)
    fraction, (low, high) = float(fraction[0]), map(float, interval[0])
    status = "met" if low >= level else "not_met" if high < level else "inconclusive"
    needed = None
    if status == "inconclusive" and fraction != level:   # normal approximation at the current fraction
        z = stats.norm.ppf(0.5+confidence/2)
        needed = int(ceil(z*z*max(fraction*(1-fraction), level*(1-level))/(fraction-level)**2))
    return {"tolerance": float(tolerance), "level": float(level), "relative": bool(relative),
            "absolute_target": float(target), "fraction_within": fraction, "fraction_interval": (low, high),
            "status": status, "successful_points_needed": needed}


def validate(surrogate, model, *, max_model_evaluations, seed=0, cells=None, batch_size=64, confidence=0.95,
             orders=(1, 2), tolerance=None, tolerance_level=0.95, relative=False, max_rejection_draws=10**7,
             threads=1):
    """Validate the surrogate against the model (see ``SROM.validate``)."""
    started = perf_counter()
    if surrogate.distribution is None:
        raise ValueError("validation requires a declared input distribution")
    budget = _integer(max_model_evaluations, "max_model_evaluations", 2)
    seed = _integer(seed, "seed", 0)
    batch_size = _integer(batch_size, "batch_size")
    max_draws = _integer(max_rejection_draws, "max_rejection_draws")
    orders = tuple(_integer(q, "moment order", 1) for q in orders)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    if tolerance is not None and not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("tolerance must be positive and finite")
    if not 0 < tolerance_level < 1:
        raise ValueError("tolerance_level must lie strictly between 0 and 1")
    n_cells = len(surrogate.orders)
    if cells is not None:
        cells = tuple(sorted({_integer(k, "cell", 0) for k in np.atleast_1d(cells).tolist()}))
        if not cells or cells[-1] >= n_cells:
            raise ValueError(f"cells must be a nonempty set of cell IDs below {n_cells}")
    values, name = _value_function(model)

    points, sampling = _draw(surrogate, budget, seed, cells, max_draws, threads)
    if len(points) < 2:
        raise ValueError(f"only {len(points)} points reached cells {list(cells)} in {max_draws} draws; "
                         "raise max_rejection_draws or choose other cells")
    truths, failures = _evaluate(values, points, batch_size)
    ok = np.isfinite(truths)
    n = int(ok.sum())
    if n < 2:
        raise RuntimeError(f"only {n} of {len(points)} model evaluations succeeded; failures: {failures[:3]}")
    truncations, ids = surrogate.predict_truncations(points, return_cells=True, threads=threads)
    ids = ids.astype(np.intp)
    own = np.asarray(surrogate.orders)[ids]
    predictions = truncations[np.arange(len(points)), own]

    x, f, y, k, T = points[ok], truths[ok], predictions[ok], ids[ok], truncations[ok]
    e = y-f
    bias, bias_se = float(np.mean(e)), float(np.std(e, ddof=1)/sqrt(n))
    squares = e*e
    mse, mse_se = float(np.mean(squares)), float(np.std(squares, ddof=1)/sqrt(n))
    total = float(squares.sum())
    # Log-scale interval on the mean squared error: positive and asymmetric. Heavy-tailed errors
    # still make it optimistic, hence the dominance flag.
    if mse > 0:
        factor = np.exp(stats.t.ppf(0.5+confidence/2, n-1)*mse_se/mse)
        rmse_interval = (sqrt(mse/factor), sqrt(mse*factor))
    else:
        rmse_interval = (0., 0.)
    largest_share = float(squares.max()/total) if total > 0 else 0.
    spread = float(np.sum((f-f.mean())**2))
    model_sd = float(np.std(f, ddof=1))
    absolute = np.sort(np.abs(e))
    q, q_interval = _iid_quantiles(absolute, np.array(ERROR_LEVELS), 1-confidence)
    centered_y, centered_f = (y-y.mean())**2, (f-f.mean())**2
    moments = {"mean": _paired(y, f, n, confidence),
               "variance": _paired(centered_y, centered_f, n, confidence),
               "raw": {q_: _paired(y**q_, f**q_, n, confidence) for q_ in orders}}
    order_rmse = np.sqrt(np.mean((T-f[:, None])**2, axis=0))
    order_rmse.setflags(write=False)

    selection = getattr(surrogate, "order_selection", None)
    statuses = list(selection.statuses) if selection is not None and len(selection.statuses) == n_cells else None
    per_cell = []
    for cell in np.unique(k):
        inside = k == cell
        ec = e[inside]
        entry = {"cell": int(cell), "count": int(inside.sum()), "order": int(surrogate.orders[cell]),
                 "rmse": float(np.sqrt(np.mean(ec*ec))), "bias": float(np.mean(ec)),
                 "max_abs_error": float(np.max(np.abs(ec))),
                 "share_of_squared_error": float(np.sum(ec*ec)/total) if total > 0 else 0.,
                 "rmse_by_order": np.sqrt(np.mean((T[inside, :surrogate.orders[cell]+1]-f[inside, None])**2,
                                                  axis=0)).tolist()}
        if statuses is not None:
            entry["status"] = statuses[cell]
        per_cell.append(entry)
    per_cell.sort(key=lambda c: -c["share_of_squared_error"])

    failed = np.flatnonzero(~ok)
    failed_cells = np.bincount(ids[failed], minlength=n_cells)
    diagnostics = {"elapsed_seconds": perf_counter()-started, "batch_size": batch_size, "threads": threads,
                   "points_drawn": len(points), "failed_points": failed.tolist(),
                   "failed_cells": {int(c): int(failed_cells[c]) for c in np.flatnonzero(failed_cells)},
                   "rmse_interval_method": "log-scale t interval on the mean squared error",
                   **sampling}
    for array in (points, truths, predictions, ids):
        array.setflags(write=False)
    return ValidationReport(
        "completed" if n == len(points) else "incomplete", "global" if cells is None else "cells", cells, name,
        seed, budget, len(points), n, float(confidence), bias, _interval(bias, bias_se, n, confidence),
        sqrt(mse), rmse_interval, largest_share, largest_share > DOMINANCE_LIMIT,
        sqrt(mse)/model_sd if model_sd > 0 else np.nan, 1-total/spread if spread > 0 else np.nan,
        {level: (float(v), tuple(map(float, iv))) for level, v, iv in zip(ERROR_LEVELS, q, q_interval)},
        float(absolute[-1]), moments, per_cell, order_rmse,
        None if tolerance is None else _tolerance(tolerance, tolerance_level, relative, absolute, model_sd,
                                                  confidence),
        failures, points, truths, predictions, ids, diagnostics)
