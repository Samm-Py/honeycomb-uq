"""Joint input laws. Sampling coordinates are also the physical distance coordinates."""
from dataclasses import dataclass
import numpy as np
from scipy import linalg, optimize, special, stats


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class Normal:
    mean: float
    std: float

    def __post_init__(self):
        _positive(self.std, "std")
        if not np.isfinite(self.mean):
            raise ValueError("mean must be finite")

    @property
    def scipy(self):
        return stats.norm(loc=self.mean, scale=self.std)

    @property
    def bounds(self):
        return (-np.inf, np.inf)


@dataclass(frozen=True)
class Uniform:
    lower: float
    upper: float

    def __post_init__(self):
        if not np.isfinite([self.lower, self.upper]).all() or self.upper <= self.lower:
            raise ValueError("uniform bounds must be finite and increasing")

    @property
    def scipy(self):
        return stats.uniform(loc=self.lower, scale=self.upper - self.lower)

    @property
    def bounds(self):
        return (self.lower, self.upper)


@dataclass(frozen=True)
class Lognormal:
    """``log X ~ Normal(log_mean, log_std)``: the parameters describe the logarithm.

    Use ``from_mean_std`` or ``from_mean_cv`` for the arithmetic mean and spread of
    ``X`` itself. Support (0, inf).
    """
    log_mean: float
    log_std: float

    def __post_init__(self):
        _positive(self.log_std, "log_std")
        if not np.isfinite(self.log_mean):
            raise ValueError("log_mean must be finite")

    @classmethod
    def from_mean_std(cls, mean, std):
        """The lognormal with arithmetic mean ``mean`` and standard deviation ``std``."""
        _positive(mean, "mean")
        _positive(std, "std")
        variance = np.log1p((std/mean)**2)
        return cls(float(np.log(mean)-variance/2), float(np.sqrt(variance)))

    @classmethod
    def from_mean_cv(cls, mean, cv):
        """The lognormal with arithmetic mean ``mean`` and coefficient of variation ``cv``."""
        _positive(mean, "mean")
        _positive(cv, "cv")
        return cls.from_mean_std(mean, cv*mean)

    @property
    def scipy(self):
        return stats.lognorm(s=self.log_std, scale=np.exp(self.log_mean))

    @property
    def bounds(self):
        return (0., np.inf)


@dataclass(frozen=True)
class Gamma:
    """Gamma law with ``shape`` and ``scale`` (mean ``shape*scale``). Support (0, inf)."""
    shape: float
    scale: float

    def __post_init__(self):
        _positive(self.shape, "shape")
        _positive(self.scale, "scale")

    @classmethod
    def from_mean_std(cls, mean, std):
        """The gamma law with this mean and standard deviation."""
        _positive(mean, "mean")
        _positive(std, "std")
        return cls(float((mean/std)**2), float(std*std/mean))

    @property
    def scipy(self):
        return stats.gamma(a=self.shape, scale=self.scale)

    @property
    def bounds(self):
        return (0., np.inf)


@dataclass(frozen=True)
class Exponential:
    """Exponential law with mean ``scale`` (rate ``1/scale``). Support [0, inf)."""
    scale: float

    def __post_init__(self):
        _positive(self.scale, "scale")

    @property
    def scipy(self):
        return stats.expon(scale=self.scale)

    @property
    def bounds(self):
        return (0., np.inf)


@dataclass(frozen=True)
class Beta:
    """Beta law with shapes ``alpha`` and ``beta``, rescaled to [lower, upper]."""
    alpha: float
    beta: float
    lower: float = 0.
    upper: float = 1.

    def __post_init__(self):
        _positive(self.alpha, "alpha")
        _positive(self.beta, "beta")
        if not np.isfinite([self.lower, self.upper]).all() or self.upper <= self.lower:
            raise ValueError("beta bounds must be finite and increasing")

    @classmethod
    def from_mean_std(cls, mean, std, lower=0., upper=1.):
        """The beta law on [lower, upper] with this mean and standard deviation."""
        width = upper-lower
        if not np.isfinite([mean, std, lower, upper]).all() or width <= 0 or std <= 0:
            raise ValueError("beta mean/std/bounds must be finite, with std > 0 and lower < upper")
        m, v = (mean-lower)/width, (std/width)**2
        if not 0 < m < 1 or v >= m*(1-m):
            raise ValueError("no beta law on these bounds has this mean and standard deviation")
        common = m*(1-m)/v-1
        return cls(float(m*common), float((1-m)*common), float(lower), float(upper))

    @property
    def scipy(self):
        return stats.beta(self.alpha, self.beta, loc=self.lower, scale=self.upper-self.lower)

    @property
    def bounds(self):
        return (self.lower, self.upper)


@dataclass(frozen=True)
class Triangular:
    """Triangular law on [lower, upper] with peak at ``mode``.

    No shape is assumed: ``symmetric(mean, std)`` is the only moment-based
    constructor, and its name states the assumption.
    """
    lower: float
    mode: float
    upper: float

    def __post_init__(self):
        if not np.isfinite([self.lower, self.mode, self.upper]).all() or self.upper <= self.lower:
            raise ValueError("triangular bounds must be finite and increasing")
        if not self.lower <= self.mode <= self.upper:
            raise ValueError("triangular mode must lie within [lower, upper]")

    @classmethod
    def symmetric(cls, mean, std):
        """The symmetric triangular law (mode = mean) with this standard deviation."""
        _positive(std, "std")
        if not np.isfinite(mean):
            raise ValueError("mean must be finite")
        half = float(np.sqrt(6)*std)
        return cls(float(mean)-half, float(mean), float(mean)+half)

    @property
    def scipy(self):
        width = self.upper-self.lower
        return stats.triang((self.mode-self.lower)/width, loc=self.lower, scale=width)

    @property
    def bounds(self):
        return (self.lower, self.upper)


@dataclass(frozen=True)
class Gumbel:
    """Gumbel law of maxima (right-skewed) with ``location`` and ``scale``: mean
    ``location + gamma*scale`` (Euler's gamma), standard deviation ``pi*scale/sqrt(6)``.
    Support (-inf, inf). Use ``from_mean_std`` for the mean and spread of ``X``.
    """
    location: float
    scale: float

    def __post_init__(self):
        _positive(self.scale, "scale")
        if not np.isfinite(self.location):
            raise ValueError("location must be finite")

    @classmethod
    def from_mean_std(cls, mean, std):
        """The Gumbel law of maxima with this mean and standard deviation."""
        _positive(std, "std")
        if not np.isfinite(mean):
            raise ValueError("mean must be finite")
        scale = float(std*np.sqrt(6)/np.pi)
        return cls(float(mean-np.euler_gamma*scale), scale)

    @property
    def scipy(self):
        return stats.gumbel_r(loc=self.location, scale=self.scale)

    @property
    def bounds(self):
        return (-np.inf, np.inf)


@dataclass(frozen=True)
class Weibull:
    """Weibull law with ``shape`` k and ``scale`` lambda: CDF ``1 - exp(-(x/lambda)**k)``.
    Support [0, inf). Use ``from_mean_std`` for the mean and spread of ``X``.
    """
    shape: float
    scale: float

    def __post_init__(self):
        _positive(self.shape, "shape")
        _positive(self.scale, "scale")

    @classmethod
    def from_mean_std(cls, mean, std):
        """The Weibull law with this mean and standard deviation: the shape solves the
        coefficient of variation, ``Gamma(1 + 2/k)/Gamma(1 + 1/k)**2 - 1 = (std/mean)**2``.
        """
        _positive(mean, "mean")
        _positive(std, "std")
        cv2 = (std/mean)**2

        def excess(log_shape):                       # decreasing in the shape
            k = np.exp(log_shape)
            return np.expm1(special.gammaln(1+2/k)-2*special.gammaln(1+1/k))-cv2

        shape = float(np.exp(optimize.brentq(excess, np.log(.02), np.log(1e8), xtol=1e-14, rtol=1e-15)))
        return cls(shape, float(mean*np.exp(-special.gammaln(1+1/shape))))

    @property
    def scipy(self):
        return stats.weibull_min(c=self.shape, scale=self.scale)

    @property
    def bounds(self):
        return (0., np.inf)


MARGINALS = (Normal, Uniform, Lognormal, Gamma, Exponential, Beta, Triangular, Gumbel, Weibull)


class Independent:
    def __init__(self, marginals):
        self.marginals = tuple(marginals)
        if not self.marginals or not all(isinstance(m, MARGINALS) for m in self.marginals):
            raise ValueError("supply a nonempty sequence of marginals: "+", ".join(m.__name__ for m in MARGINALS))
        self.dimension = len(self.marginals)
        self._laws = tuple(m.scipy for m in self.marginals)

    def sample(self, size, seed=None):
        size = _sample_size(size)
        rng = np.random.default_rng(seed)
        return np.column_stack([law.rvs(size=size, random_state=rng) for law in self._laws])

    def cdf(self, grid):
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 2 or grid.shape[0] != self.dimension:
            raise ValueError("CDF grid must have shape (dimension, grid_size)")
        return np.array([law.cdf(row) for law, row in zip(self._laws, grid)])

    def quantiles(self, probabilities):
        return np.array([law.ppf(probabilities) for law in self._laws])

    def raw_moments(self, orders):
        return np.array([[law.moment(q) for q in orders] for law in self._laws])

    def absolute_moments(self, orders):
        """``E|X_a|^q`` for each input and order, shape ``(dimension, len(orders))``.

        Never zero for a nondegenerate law, unlike odd raw moments; the input-SROM
        optimizer uses these as natural scales for moment residuals.
        """
        out = np.empty((self.dimension, len(orders)))
        for a, (marginal, law) in enumerate(zip(self.marginals, self._laws)):
            for j, q in enumerate(orders):
                if q % 2 == 0 or marginal.bounds[0] >= 0:
                    out[a, j] = law.moment(q)
                elif q == 1 and isinstance(marginal, Normal):
                    z = marginal.mean/marginal.std
                    out[a, j] = (marginal.std*np.sqrt(2/np.pi)*np.exp(-z*z/2)
                                 + marginal.mean*(1-2*special.ndtr(-z)))
                else:
                    out[a, j] = law.expect(lambda x, q=q: np.abs(x)**q)
        return out

    def cross_moments(self):
        means = self.raw_moments([1])[:, 0]
        result = np.outer(means, means)
        np.fill_diagonal(result, self.raw_moments([2])[:, 0])
        return result

    @property
    def bounds(self):
        return np.array([m.bounds for m in self.marginals], dtype=float)

    def contains(self, x):
        bounds = self.bounds
        return np.all((x >= bounds[:, 0]) & (x <= bounds[:, 1]) & np.isfinite(x), axis=-1)

    def _points(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim < 1 or x.shape[-1] != self.dimension:
            raise ValueError("points must have shape (..., dimension)")
        if not np.isfinite(x).all():
            raise ValueError("points must be finite")
        return x

    def logpdf(self, x):
        """Joint log density at points of shape (..., dimension); -inf outside the support."""
        x = self._points(x)
        return np.sum([law.logpdf(x[..., a]) for a, law in enumerate(self._laws)], axis=0)

    def transform_uniform(self, u):
        """Map points of the unit cube, shape (n, dimension), to this law (inverse marginal CDFs).

        Used for randomized quasi-Monte Carlo; values are clipped away from 0 and 1.
        """
        u = _unit_points(u, self.dimension)
        return np.column_stack([law.ppf(u[:, a]) for a, law in enumerate(self._laws)])

    @property
    def unbounded(self):
        """Boolean mask of the coordinates whose support is unbounded on at least one side."""
        return ~np.all(np.isfinite(self.bounds), axis=1)

    def _coordinates(self, coordinates):
        return np.arange(self.dimension) if coordinates is None else np.arange(self.dimension)[coordinates]

    def normal_scores(self, x, coordinates=None):
        """Standard-normal scores ``Phi^-1(F_a(x_a))`` of the chosen coordinates (a mask or indices; all by
        default), shape ``(n, m)``. Closed forms for normal and lognormal marginals; otherwise the CDF or,
        in the upper half, the survival function, so far tails keep their precision."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        columns = []
        for a in self._coordinates(coordinates):
            marginal, law, v = self.marginals[a], self._laws[a], x[:, a]
            if isinstance(marginal, Normal):
                columns.append((v-marginal.mean)/marginal.std)
            elif isinstance(marginal, Lognormal):
                columns.append((np.log(np.maximum(v, np.finfo(float).tiny))-marginal.log_mean)/marginal.log_std)
            else:
                lower, upper = law.cdf(v), law.sf(v)
                columns.append(np.where(lower < .5, special.ndtri(np.clip(lower, 1e-300, 1.)),
                                        -special.ndtri(np.clip(upper, 1e-300, 1.))))
        return np.column_stack(columns) if columns else np.empty((len(x), 0))

    def from_normal_scores(self, z, coordinates=None):
        """Inverse of ``normal_scores``: values of the chosen coordinates with these scores, shape ``(n, m)``."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        columns = []
        for j, a in enumerate(self._coordinates(coordinates)):
            marginal, law, v = self.marginals[a], self._laws[a], z[:, j]
            if isinstance(marginal, Normal):
                columns.append(marginal.mean+marginal.std*v)
            elif isinstance(marginal, Lognormal):
                columns.append(np.exp(marginal.log_mean+marginal.log_std*v))
            else:
                columns.append(np.where(v < 0, law.ppf(special.ndtr(v)), law.isf(special.ndtr(-v))))
        return np.column_stack(columns) if columns else np.empty((len(z), 0))


class MultivariateNormal(Independent):
    """Nonsingular Gaussian with dependent sampling and raw E[XX^T] statistics."""
    def __init__(self, mean, covariance):
        mean = np.array(mean, dtype=float, copy=True)
        cov = np.array(covariance, dtype=float, copy=True)
        if mean.ndim != 1 or not mean.size or cov.shape != (mean.size, mean.size):
            raise ValueError("Gaussian mean/covariance shapes disagree")
        if not np.isfinite(mean).all() or not np.isfinite(cov).all():
            raise ValueError("Gaussian parameters must be finite")
        if not np.allclose(cov, cov.T, rtol=1e-12, atol=1e-14):
            raise ValueError("covariance must be symmetric")
        cov = (cov + cov.T) / 2
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance must be positive definite; singular laws are unsupported") from exc
        super().__init__([Normal(mu, np.sqrt(var)) for mu, var in zip(mean, np.diag(cov))])
        for value in (mean, cov, chol):
            value.setflags(write=False)
        self.mean, self.covariance, self._chol = mean, cov, chol

    def sample(self, size, seed=None):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((_sample_size(size), self.dimension)) @ self._chol.T + self.mean

    def cross_moments(self):
        return self.covariance + np.outer(self.mean, self.mean)

    def transform_uniform(self, u):
        """Map unit-cube points to the joint law: mean + L Phi^-1(u), never marginal by marginal."""
        u = _unit_points(u, self.dimension)
        return special.ndtri(u) @ self._chol.T + self.mean

    @property
    def unbounded(self):
        return np.ones(self.dimension, bool)

    def _whole(self, coordinates):
        if coordinates is not None and not np.array_equal(self._coordinates(coordinates), np.arange(self.dimension)):
            raise ValueError("a correlated Gaussian has normal scores for all coordinates together only")

    def normal_scores(self, x, coordinates=None):
        """Whitened coordinates ``L^-1 (x - mean)``, the law's own standard-normal scores."""
        self._whole(coordinates)
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return linalg.solve_triangular(self._chol, (x-self.mean).T, lower=True).T

    def from_normal_scores(self, z, coordinates=None):
        self._whole(coordinates)
        return np.atleast_2d(np.asarray(z, dtype=float)) @ self._chol.T+self.mean

    def logpdf(self, x):
        """Joint Gaussian log density, never the product of marginal densities."""
        x = self._points(x)
        centered = (x - self.mean).reshape(-1, self.dimension).T
        z = linalg.solve_triangular(self._chol, centered, lower=True)
        log_det = np.sum(np.log(np.diag(self._chol)))
        values = -0.5*np.sum(z*z, axis=0) - log_det - 0.5*self.dimension*np.log(2*np.pi)
        return values.reshape(x.shape[:-1])



class Empirical:
    """The empirical distribution of N points: each point has probability 1/N.

    Pass draws from any input distribution, measured data or draws from a generator, and the
    workflow runs on them as they are. Two recipes: data smoothed by a kernel density estimate,
    ``Empirical(scipy.stats.gaussian_kde(data.T).resample(10**6, seed=0).T)``; and draws from a
    known but non-standard density (two modes, a ring), ``Empirical(my_generator(10**6))``.

    The support is the points' bounding box, bounded in every coordinate, so a surrogate has no
    cap and no clamp. Every average over the distribution is an exact average over the points,
    never a resample: the cells' probabilities (``coverage_anchors``), ``SROM.moments`` and
    ``SROM.output_distribution``, whose standard errors are then the points' own, ``s/sqrt(N)``.
    Statistics are those of the points: draws from a generator differ from its distribution by
    about that standard error, and nothing beyond the most extreme point is represented. With N
    near the run budget, running the model at every point is the better answer.

    There is no density, no map from the unit cube and no normal scores, so randomized QMC, the
    cell-stratified sampler and Sobol indices refuse this distribution. ``sample`` resamples the
    points with replacement, for code that asks for IID draws.
    """
    def __init__(self, points):
        points = np.array(points, dtype=float, copy=True)
        if points.ndim == 1:
            points = points[:, None]
        if points.ndim != 2 or points.shape[1] < 1 or points.shape[0] < 2:
            raise ValueError("points must have shape (N, dimension) with at least two points")
        if not np.isfinite(points).all():
            raise ValueError("points must be finite")
        spread = points.std(axis=0)
        if np.any(spread <= 0):
            raise ValueError("every input must vary over the points (a constant input has zero spread)")
        self.points = points
        self.size, self.dimension = points.shape
        self.mean = points.mean(axis=0)
        centred = points-self.mean
        self.covariance = centred.T @ centred/self.size        # the empirical law's own covariance (divisor N)
        for value in (self.points, self.mean, self.covariance):
            value.setflags(write=False)

    def sample(self, size, seed=None):
        """IID draws: the points resampled with replacement."""
        rng = np.random.default_rng(seed)
        return self.points[rng.integers(self.size, size=_sample_size(size))]

    def resample_rows(self, stream, rows):
        """IID rows from a caller's generator (consumed once per row), for row-major streams."""
        return self.points[stream.integers(self.size, size=rows)]

    def cdf(self, grid):
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 2 or grid.shape[0] != self.dimension:
            raise ValueError("CDF grid must have shape (dimension, grid_size)")
        columns = np.sort(self.points, axis=0)
        return np.array([np.searchsorted(columns[:, a], row, side="right")/self.size
                         for a, row in enumerate(grid)])

    def quantiles(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=float)
        return np.quantile(self.points, probabilities, axis=0, method="inverted_cdf").T

    def raw_moments(self, orders):
        return np.array([[np.mean(self.points[:, a]**q) for q in orders] for a in range(self.dimension)])

    def absolute_moments(self, orders):
        return np.array([[np.mean(np.abs(self.points[:, a])**q) for q in orders] for a in range(self.dimension)])

    def cross_moments(self):
        return self.points.T @ self.points/self.size

    @property
    def bounds(self):
        return np.column_stack([self.points.min(axis=0), self.points.max(axis=0)])

    def contains(self, x):
        bounds = self.bounds
        return np.all((x >= bounds[:, 0]) & (x <= bounds[:, 1]) & np.isfinite(x), axis=-1)

    @property
    def unbounded(self):
        return np.zeros(self.dimension, bool)

    def _refuse(self, what):
        raise ValueError(f"an Empirical distribution has no {what}: its statistics are exact averages over its "
                         "points (SROM.moments and output_distribution use them automatically)")

    def transform_uniform(self, u):
        self._refuse("map from the unit cube (randomized QMC)")

    def normal_scores(self, x, coordinates=None):
        self._refuse("normal scores (it is bounded, so a surrogate needs no cap)")

    def from_normal_scores(self, z, coordinates=None):
        self._refuse("normal scores (it is bounded, so a surrogate needs no cap)")


def _unit_points(u, dimension):
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != dimension:
        raise ValueError("unit-cube points must have shape (n, dimension)")
    if not np.isfinite(u).all() or np.any(u < 0) or np.any(u > 1):
        raise ValueError("unit-cube points must lie in [0, 1]")
    tiny = np.finfo(float).tiny
    return np.clip(u, tiny, 1-np.finfo(float).epsneg)


def _sample_size(size):
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 0:
        raise ValueError("sample size must be a nonnegative integer")
    return int(size)
