"""Reusable, immutable query geometry, independent of Taylor coefficients."""
from dataclasses import dataclass
import numpy as np
from . import _core
from .optimizer import _integer


def _threads(value):
    value = _integer(value, "threads", 0)
    if value > 1024:
        raise ValueError("threads must be in [0, 1024]")
    return value


def _queries(surrogate, x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != surrogate.dimension:
        raise ValueError("queries must have shape (n, dimension)")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite query")
    if surrogate.distribution is not None and not np.all(surrogate.distribution.contains(x)):
        raise ValueError("query is nonfinite or outside the declared input support")
    return x


def _clamp(surrogate, x):
    """Queries beyond the surrogate's cap moved to the nearest point on it (in the law's normal scores);
    x itself when there is no cap or no query lies beyond it."""
    cap = getattr(surrogate, "_cap", None)
    if cap is None or not len(x):
        return x
    radius, capped = cap
    if not isinstance(capped, np.ndarray):                  # a cap in the plane of supplied directions
        return capped.clamp(x, radius)
    law = surrogate.distribution
    z = law.normal_scores(x, capped)
    r = np.sqrt(np.einsum("ij,ij->i", z, z))
    beyond = r > radius
    if not beyond.any():
        return x
    x = np.array(x, dtype=np.float64, order="C", copy=True)
    x[np.ix_(beyond, np.flatnonzero(capped))] = law.from_normal_scores(z[beyond]*(radius/r[beyond])[:, None], capped)
    return x


def _immutable(array):
    # A bytes owner prevents callers from re-enabling writes to cached geometry.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _moment_estimate(xp, values, ids, n_cells, orders, backend):
    """One reduction path for host/device prepared IID samples."""
    from .surrogate import MomentEstimate
    orders = tuple(_integer(q, "moment order", 0) for q in orders)
    if not orders or len(set(orders)) != len(orders):
        raise ValueError("moment orders must be nonempty and distinct")
    n = len(values)
    if n < 2:
        raise ValueError("prepared moments require at least two IID points")
    mean = xp.mean(values)
    variance = xp.mean((values-mean)**2)
    statistics = [mean, variance, xp.sqrt(variance/(n-1))]
    for q in orders:
        powers = values**q
        raw = xp.mean(powers)
        statistics.extend([raw, xp.sqrt(xp.sum((powers-raw)**2)/(n*(n-1)))])
    summary = xp.stack(statistics)
    counts = xp.bincount(ids.astype(xp.int64), minlength=n_cells)
    if backend == "cuda":
        summary, counts = summary.get(), counts.get()
    if not np.isfinite(summary).all():
        raise FloatingPointError("nonfinite moment accumulation")
    raw = {q: float(summary[3+2*j]) for j, q in enumerate(orders)}
    errors = {q: float(summary[4+2*j]) for j, q in enumerate(orders)}
    counts.setflags(write=False)
    return MomentEstimate(n, raw, float(summary[0]), float(summary[1]), float(summary[2]),
                          counts, None, n, "iid", errors,
                          diagnostics={"backend": backend, "prepared_points": True})


@dataclass(frozen=True, init=False)
class PreparedPoints:
    """Points and nearest-cell IDs prepared by :meth:`SROM.prepare`.

    Owns immutable copies, preserving input order. Reusable with any surrogate
    with identical ordered anchors, including order/coefficient/basis changes.
    Coordinate caches and stable cell groups share an optional payload budget.
    Changed bases safely recompute coordinates during prediction. Call
    ``new_surrogate.prepare(prepared)`` to refresh caches without another lookup.
    Base storage is 8*N*D bytes for points plus sizeof(uintp)*N bytes for IDs.
    """
    points: np.ndarray
    cell_ids: np.ndarray
    _geometry_key: tuple
    _cap: object
    _distribution: object
    _plan: object
    _max_cache_bytes: int
    _optimized: bool

    @classmethod
    def _build(cls, surrogate, x, threads, cache_coordinates=True, group_by_cell=True,
               max_cache_bytes=64*1024**2):
        threads = _threads(threads)
        for flag in (cache_coordinates, group_by_cell):
            if not isinstance(flag, (bool, np.bool_)):
                raise ValueError('cache_coordinates and group_by_cell must be booleans')
        budget = _integer(max_cache_bytes, 'max_cache_bytes', 0)
        if budget > np.iinfo(np.intp).max:
            raise ValueError('max_cache_bytes exceeds platform integer range')
        if isinstance(x, cls):
            x._check(surrogate)
            points, ids = x.points, x.cell_ids
        else:
            points = _immutable(_clamp(surrogate, _queries(surrogate, x)))   # beyond the cap: stored clamped
            ids = np.empty(len(points), dtype=np.uintp)
            _core.assign_into(surrogate._atlas, points, ids, None, threads)
            ids = _immutable(ids)
        plan = _core.prepare_evaluation(surrogate._atlas, points, ids,
                                       cache_coordinates, group_by_cell, budget)
        storage = _core.prepared_storage(plan)
        result = object.__new__(cls)
        object.__setattr__(result, "points", points)
        object.__setattr__(result, "cell_ids", ids)
        object.__setattr__(result, "_geometry_key", surrogate._geometry_key)
        object.__setattr__(result, "_cap", getattr(surrogate, "cap", None))
        object.__setattr__(result, "_distribution", surrogate.distribution)
        object.__setattr__(result, "_plan", plan)
        object.__setattr__(result, "_max_cache_bytes", budget)
        object.__setattr__(result, "_optimized", storage['coordinates_cached'] or storage['grouped'])
        return result

    @property
    def cache_info(self):
        """Owned cache payload sizes and enabled features at preparation time.

        Excludes the original points/IDs, shared atlas geometry, allocation
        headers, construction temporaries and per-call evaluation workspace.
        Grouping gets budget priority; coordinates are cached only if they fit.
        Returned diagnostics are a fresh dictionary and cannot mutate the cache.
        """
        info = _core.prepared_storage(self._plan)
        info.update(max_cache_bytes=self._max_cache_bytes,
                    cache_bytes=info['coordinate_bytes']+info['grouping_bytes'])
        return info

    def __len__(self):
        return len(self.points)

    def _check(self, surrogate):
        if self._geometry_key != surrogate._geometry_key:
            raise ValueError("prepared points require identical ordered anchors; prepare again after spatial refinement")
        if self._cap != getattr(surrogate, "cap", None):
            raise ValueError("prepared points were clamped for a different cap; prepare them again")
        # The destination may declare a different input support.
        if (surrogate.distribution is not self._distribution and surrogate.distribution is not None
                and not np.all(surrogate.distribution.contains(self.points))):
            raise ValueError("prepared query is outside the declared input support")

    def predict(self, surrogate, *, threads=1):
        return surrogate.predict(self, threads=threads)

    def _predict_into(self, surrogate, output, *, prefixes=False, scratch=None, threads=1):
        self._check(surrogate)
        work = surrogate.make_scratch() if scratch is None else scratch
        threads = _threads(threads)
        if self._optimized:
            function = _core.predict_prepared_orders_into if prefixes else _core.predict_prepared_into
            function(surrogate._atlas, self._plan, self.points, self.cell_ids, output, work, threads)
        else:
            function = _core.predict_assigned_orders_into if prefixes else _core.predict_assigned_into
            function(surrogate._atlas, self.points, output, work, self.cell_ids, None, threads)
        return output

    def predict_truncations(self, surrogate, *, threads=1):
        return surrogate.predict_truncations(self, threads=threads)

    def moments(self, surrogate, *, orders=(1, 2), threads=1):
        """Empirical moments; caller must supply IID points, without importance weights."""
        return _moment_estimate(np, self.predict(surrogate, threads=threads), self.cell_ids,
                                len(surrogate.orders), orders, "cpu")

    def output_distribution(self, surrogate, *, thresholds=None,
                            probabilities=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99), confidence=0.95,
                            keep_sample=True, threads=1):
        """CDF values and quantiles of these points' outputs, treated as an IID sample of the law
        (see ``SROM.output_distribution``); caller must supply IID points."""
        from .output import prepared_output_distribution
        return prepared_output_distribution(self, surrogate, thresholds=thresholds, probabilities=probabilities,
                                            confidence=confidence, keep_sample=keep_sample, threads=threads)
