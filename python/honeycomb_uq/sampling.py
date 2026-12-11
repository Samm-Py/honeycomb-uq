"""Weighted draws per Voronoi cell: cell-stratified defensive importance sampling or IID.

Both samplers support estimators of I_k[h] = E[1{X in cell k} h(X)] from weighted
in-cell draws. The stratified sampler draws each cell from its own defensive
proposal q_k = beta*rho + (1-beta)*g_k, where rho is the joint input density, so
every cell receives draws and its probability mass is estimated directly. See
UQ_DESIGN.md, "Cell-stratified defensive importance sampling".
"""
from math import sqrt
from hashlib import sha256
import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from .optimizer import _integer


def _observation_stats(observations, zeros, n):
    """Mean and standard error of n per-draw observations: `observations` plus `zeros` zeros."""
    if n < 1:
        return np.nan, np.inf
    mean = float(np.sum(observations))/n
    if n < 2:
        return mean, np.inf
    squares = float(np.sum((observations-mean)**2)) + zeros*mean*mean
    return mean, sqrt(squares/(n-1)/n)


def _nearest_other_distances(anchors):
    """Nearest-other-anchor gaps for at least two anchors, using O(K) workspace.

    Direct coordinate differences avoid cancellation at large common offsets.
    Reuse at most 64*K doubles instead of a K*K*D broadcast temporary.
    """
    n = len(anchors)
    block = min(n, 64)
    workspace = np.empty((block, n))
    minimum = np.empty(n)
    rows = np.arange(block)
    for begin in range(0, n, block):
        end = min(begin+block, n)
        distances = workspace[:end-begin]
        cdist(anchors[begin:end], anchors, metric="sqeuclidean", out=distances)
        local = rows[:end-begin]
        distances[local, begin+local] = np.inf
        minimum[begin:end] = distances.min(axis=1)
    return np.sqrt(minimum, out=minimum)


class _CellSampler:
    """Shared storage and estimators; subclasses decide how draws are made."""

    def __init__(self, distribution, anchors, lookup, seed, batch_size, stream=0, lookup_weights=None):
        if distribution is None or not callable(getattr(distribution, "logpdf", None)):
            raise ValueError("cell sampling requires an input law with a joint logpdf (an Empirical distribution "
                             "has none: its statistics are exact averages over its points)")
        self.distribution = distribution
        self.anchors = np.array(anchors, dtype=np.float64, copy=True)
        if self.anchors.ndim != 2 or self.anchors.shape[1] != distribution.dimension:
            raise ValueError("anchors must have shape (n_cells, dimension)")
        self.anchors.setflags(write=False)
        # Same key as the surrogate's: anchors and the cell lookup metric.
        self._metric_weights = None if lookup_weights is None else np.asarray(lookup_weights, dtype=float)
        key = self.anchors.tobytes()+(b"" if self._metric_weights is None else self._metric_weights.tobytes())
        self._geometry_key = (self.anchors.shape, sha256(key).digest())
        self.lookup = lookup
        self.seed = _integer(seed, "seed", 0)
        self.stream = _integer(stream, "stream", 0)
        self.batch_size = _integer(batch_size, "batch_size")
        n = len(self.anchors)
        self._points = [np.empty((0, distribution.dimension)) for _ in range(n)]
        self._weights = [np.empty(0) for _ in range(n)]
        self.total_draws = 0

    @property
    def n_cells(self):
        return len(self.anchors)

    def points(self, k):
        """In-cell draws of cell k."""
        return self._points[k]

    def weights(self, k):
        """Importance weights of the in-cell draws of cell k (ones for IID)."""
        return self._weights[k]

    def estimate(self, k, values):
        """Estimate I_k[h] and its standard error from h at the in-cell draws of cell k."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self._weights[k].shape:
            raise ValueError("supply one value per in-cell draw")
        n = self.draws(k)
        return _observation_stats(self._weights[k]*values, n-len(values), n)

    def mass(self, k):
        """Estimated probability of cell k and its standard error."""
        return self.estimate(k, np.ones_like(self._weights[k]))

    def ess(self, k):
        """Effective sample size of cell k's in-cell weights."""
        w = self._weights[k]
        total = float(np.sum(w*w))
        return float(np.sum(w))**2/total if total > 0 else 0.0

    def _assign(self, x, weights, only=None):
        """Store positive-weight draws in the cells the lookup assigns them to."""
        keep = weights > 0
        x, weights = x[keep], weights[keep]
        if not len(x):
            return
        cells = np.asarray(self.lookup(x)).astype(np.intp)
        targets = range(self.n_cells) if only is None else [only]
        for k in targets:
            inside = cells == k
            if np.any(inside):
                self._points[k] = np.concatenate([self._points[k], x[inside]])
                self._weights[k] = np.concatenate([self._weights[k], weights[inside]])


class CellStratifiedSampler(_CellSampler):
    """Draw each cell from its own defensive proposal q_k = beta*rho + (1-beta)*g_k.

    ``g_k`` is a Gaussian at the anchor with isotropic standard deviation
    ``sigma_k = local_scale*h_k/sqrt(D)``, where ``h_k`` is the distance to the
    nearest other anchor; it is truncated to the support box of bounded product
    laws. Weights ``rho/q_k`` never exceed ``1/beta``. Each cell has its own random
    stream derived from the seed, the ``stream`` index, and the anchor ID, so
    growing one cell never changes another's draws and different ``stream`` values
    give independent draws. ``lookup`` maps points to cell IDs with the
    surrogate's own Euclidean assignment.

    In high dimension with a nearly degenerate correlated law, the isotropic local
    component lands where the input density is negligible and the sampler can be
    less efficient than IID; see UQ_DESIGN.md ("Defensive proposals").
    """

    def __init__(self, distribution, anchors, lookup, *, defensive_fraction=0.2, local_scale=1.0,
                 seed=0, stream=0, batch_size=8192, lookup_weights=None):
        super().__init__(distribution, anchors, lookup, seed, batch_size, stream, lookup_weights)
        beta = float(defensive_fraction)
        if not 0 < beta <= 1:
            raise ValueError("defensive_fraction must lie in (0, 1]")
        scale = float(local_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("local_scale must be positive and finite")
        self.defensive_fraction, self.local_scale = beta, scale
        n, d = self.anchors.shape
        # With a weighted cell metric, gaps are measured in it and each input's proposal width
        # is the cell-metric width divided by its weight (isotropic in metric coordinates).
        metric_anchors = self.anchors if self._metric_weights is None else self.anchors*self._metric_weights
        if n > 1:
            self.sigma = scale*_nearest_other_distances(metric_anchors)/sqrt(d)
        else:
            self.sigma = np.full(1, np.nan)  # one cell covers the whole support: sample rho
        self._widths = None if self._metric_weights is None else self.sigma[:, None]/self._metric_weights
        self._beta = np.full(n, beta if n > 1 else 1.0)
        bounds = np.asarray(distribution.bounds, dtype=float)
        self._lower, self._upper = bounds[:, 0], bounds[:, 1]
        self._bounded = bool(np.isfinite(bounds).any())
        self._rngs = [np.random.default_rng(np.random.SeedSequence([self.seed, self.stream, k]))
                      for k in range(n)]
        self._draws = np.zeros(n, dtype=np.int64)

    def draws(self, k):
        """Proposal draws made for cell k, including those landing in other cells."""
        return int(self._draws[k])

    def _width(self, k):
        return self.sigma[k] if self._widths is None else self._widths[k]

    def _local(self, k):
        a = (self._lower-self.anchors[k])/self._width(k)
        b = (self._upper-self.anchors[k])/self._width(k)
        return a, b

    def _local_sample(self, k, count, rng):
        if not self._bounded:
            return self.anchors[k] + self._width(k)*rng.standard_normal((count, len(self.anchors[k])))
        a, b = self._local(k)
        return stats.truncnorm.rvs(a, b, loc=self.anchors[k], scale=self._width(k),
                                   size=(count, len(a)), random_state=rng)

    def _local_logpdf(self, k, x):
        if not self._bounded:
            z = (x-self.anchors[k])/self._width(k)
            if self._widths is None:
                return -0.5*np.sum(z*z, axis=1) - x.shape[1]*np.log(self.sigma[k]*sqrt(2*np.pi))
            return -0.5*np.sum(z*z, axis=1) - np.sum(np.log(self._widths[k]*sqrt(2*np.pi)))
        a, b = self._local(k)
        return np.sum(stats.truncnorm.logpdf(x, a, b, loc=self.anchors[k], scale=self._width(k)), axis=1)

    def grow(self, cells, draws):
        """Add ``draws`` proposal draws to each listed cell."""
        draws = _integer(draws, "draws", 0)
        for k in cells:
            k = _integer(k, "cell", 0)
            if k >= self.n_cells:
                raise ValueError(f"cell {k} is outside 0..{self.n_cells-1}")
            rng, beta, remaining = self._rngs[k], self._beta[k], draws
            while remaining:
                count = min(remaining, self.batch_size)
                from_rho = rng.random(count) < beta
                x = np.empty((count, self.anchors.shape[1]))
                x[from_rho] = self.distribution.sample(int(from_rho.sum()), rng)
                if beta < 1:
                    x[~from_rho] = self._local_sample(k, int(count-from_rho.sum()), rng)
                log_rho = self.distribution.logpdf(x)
                inside = np.isfinite(log_rho)
                weights = inside.astype(np.float64)  # beta == 1: q_k = rho
                if beta < 1:
                    with np.errstate(divide="ignore"):
                        log_q = np.logaddexp(np.log(beta)+log_rho[inside],
                                             np.log1p(-beta)+self._local_logpdf(k, x[inside]))
                    weights[inside] = np.exp(log_rho[inside]-log_q)
                self._assign(x, weights, only=k)
                self._draws[k] += count
                self.total_draws += count
                remaining -= count

    def acceptance(self, k):
        """Fraction of cell k's proposal draws that landed in cell k."""
        return len(self._weights[k])/self._draws[k] if self._draws[k] else 0.0

    def diagnostics(self):
        masses = [self.mass(k) for k in range(self.n_cells)]
        mass_sum = sum(m for m, _ in masses)
        return {
            "sampler": "stratified", "defensive_fraction": self.defensive_fraction,
            "local_scale": self.local_scale, "seed": self.seed, "total_draws": int(self.total_draws),
            "draws": self._draws.tolist(), "in_cell": [len(w) for w in self._weights],
            "acceptance": [self.acceptance(k) for k in range(self.n_cells)],
            "ess": [self.ess(k) for k in range(self.n_cells)],
            "max_weight": [float(w.max()) if len(w) else 0.0 for w in self._weights],
            "mass": [m for m, _ in masses], "mass_standard_error": [s for _, s in masses],
            "mass_sum_minus_one": mass_sum-1,
            "mass_sum_standard_error": sqrt(sum(s*s for _, s in masses)),
        }


class IIDSampler(_CellSampler):
    """One shared IID sample from the joint input law; every weight is one."""

    def __init__(self, distribution, anchors, lookup, *, seed=0, stream=0, batch_size=8192, lookup_weights=None):
        super().__init__(distribution, anchors, lookup, seed, batch_size, stream, lookup_weights)
        self._rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.stream]))

    def draws(self, k):
        """Every cell shares the whole sample."""
        return int(self.total_draws)

    def grow(self, cells, draws):
        """Add ``draws`` shared draws; every cell receives its share, so ``cells`` is unused."""
        del cells
        remaining = _integer(draws, "draws", 0)
        while remaining:
            count = min(remaining, self.batch_size)
            x = self.distribution.sample(count, self._rng)
            self._assign(x, np.ones(count))
            self.total_draws += count
            remaining -= count

    def diagnostics(self):
        masses = [self.mass(k) for k in range(self.n_cells)]
        return {
            "sampler": "iid", "seed": self.seed, "total_draws": int(self.total_draws),
            "in_cell": [len(w) for w in self._weights], "ess": [self.ess(k) for k in range(self.n_cells)],
            "mass": [m for m, _ in masses], "mass_standard_error": [s for _, s in masses],
        }


def cell_sampler(surrogate, kind="stratified", *, threads=1, **options):
    """Sampler over a surrogate's cells, assigning draws with its own lookup."""
    def lookup(x):
        return surrogate.assign(x, threads=threads)
    anchors = surrogate.input_srom.support
    options.setdefault("lookup_weights", getattr(surrogate, "_lookup_weights", None))
    if kind == "stratified":
        return CellStratifiedSampler(surrogate.distribution, anchors, lookup, **options)
    if kind == "iid":
        return IIDSampler(surrogate.distribution, anchors, lookup, **options)
    raise ValueError("sampler must be 'stratified' or 'iid'")
