"""Variance-based sensitivity indices of a finished surrogate (no original-model calls).

Sobol indices use the Saltelli pick-freeze design with the Janon first-order and
Jansen total estimators, or a rank-based given-data first-order estimator. The
scheme follows the input law: independent laws use column swaps; correlated
Gaussians use exact conditional partners (dependent-input indices, which need not
sum to one). See UQ_DESIGN.md, "Sensitivity analysis".
"""
from dataclasses import dataclass, field
from math import sqrt
from time import perf_counter
import numpy as np
from scipy import linalg
from scipy.stats import qmc
from . import _core
from .distributions import Independent, MultivariateNormal
from .optimizer import _integer
from .prepared import _threads, _clamp


@dataclass(frozen=True)
class SobolIndices:
    """Sobol indices with standard errors; ``total`` is None for the rank estimator.

    For correlated Gaussian inputs (``scheme="gaussian_dependent"``) these are
    dependent-input indices: first order ``Var(E[Y|X_i])/Var(Y)`` includes effects
    carried through correlated inputs, total ``E[Var(Y|X_-i)]/Var(Y)`` is the
    input's own contribution, and the indices need not sum to one. Estimates are
    reported as computed (no clipping); they are NaN when the variance is zero.
    """
    first_order: np.ndarray
    first_order_standard_error: np.ndarray
    total: np.ndarray | None
    total_standard_error: np.ndarray | None
    variance: float
    variance_standard_error: float | None
    estimator: str
    scheme: str
    sampler: str
    n_samples: int
    replicates: int
    evaluations: int
    seed: int
    diagnostics: dict = field(default_factory=dict)


def dependence_scheme(law):
    """``"independent"`` or ``"gaussian_dependent"``; other dependent laws are rejected."""
    if isinstance(law, MultivariateNormal):
        covariance = np.asarray(law.covariance)
        off_diagonal = covariance-np.diag(np.diag(covariance))
        return "gaussian_dependent" if np.any(off_diagonal != 0) else "independent"
    if isinstance(law, Independent):
        return "independent"
    raise ValueError("Sobol indices need an independent law or a multivariate normal: exact conditional "
                     "sampling is available only for those (see UQ_DESIGN.md, sensitivity limitation); an Empirical "
                     "distribution's inputs are dependent in general, and its points offer no conditional draws")


class _RowSums:
    """Streaming sums and cross-products of per-row observation vectors, one set per input."""

    def __init__(self, d, k):
        self.rows, self.sums, self.products = 0, np.zeros((d, k)), np.zeros((d, k, k))

    def add(self, i, observations):
        self.sums[i] += observations.sum(axis=0)
        self.products[i] += observations.T @ observations

    def moments(self, i):
        mean = self.sums[i]/self.rows
        return mean, self.products[i]/self.rows-np.outer(mean, mean)


def _delta(value, gradient, covariance, rows):
    return float(sqrt(max(gradient @ covariance @ gradient, 0.)/rows)) if np.isfinite(value) else np.nan


def _janon(first, i):
    """First order from (Y Y', (Y+Y')/2, (Y^2+Y'^2)/2), Y and Y' sharing only X_i."""
    m, cov = first.moments(i)
    numerator, denominator = m[0]-m[1]**2, m[2]-m[1]**2
    if not denominator > 0:
        return np.nan, np.nan
    value = numerator/denominator
    gradient = np.array([1., 2*m[1]*(numerator-denominator)/denominator, -numerator/denominator])/denominator
    return value, _delta(value, gradient, cov, first.rows)


def _jansen(total, i):
    """Total from ((f(A)-f(T_i))^2/2, f(A), f(B), f(A)^2, f(B)^2), pooled variance."""
    m, cov = total.moments(i)
    centre = (m[1]+m[2])/2
    variance = (m[3]+m[4])/2-centre**2
    if not variance > 0:
        return np.nan, np.nan, variance, np.nan
    value = m[0]/variance
    d_variance = np.array([0., -centre, -centre, .5, .5])
    gradient = np.array([1/variance, 0., 0., 0., 0.])-value/variance*d_variance
    return value, _delta(value, gradient, cov, total.rows), variance, _delta(variance, d_variance, cov, total.rows)


def _gaussian_partners(law):
    """Matheron coefficients: first-order partners A + (B_i - A_i) directions[i]; the total
    partner of input i replaces column i of A by B_i - sum_j weights[i, j] (A_j - B_j)."""
    sigma = np.asarray(law.covariance)
    precision = linalg.cho_solve((law._chol, True), np.eye(law.dimension))
    directions = sigma/np.diag(sigma)[:, None]              # row i: Sigma[i, :]/Sigma_ii
    weights = precision/np.diag(precision)[:, None]         # row i: Q[i, :]/Q_ii
    np.fill_diagonal(weights, 0.)
    return directions, weights


def _iid_rows(law, stream, rows):
    """IID rows of the law from one stream, consumed row-major, so splitting a request into
    batches does not change the sample."""
    if isinstance(law, MultivariateNormal):
        return stream.standard_normal((rows, law.dimension)) @ law._chol.T+law.mean
    if callable(getattr(law, "resample_rows", None)):          # an Empirical law: its points, resampled
        return law.resample_rows(stream, rows)
    return law.transform_uniform(stream.random((rows, law.dimension)))


class _FunctionTarget:
    """A vectorized model function standing in for a surrogate (references for surrogate indices)."""

    def __init__(self, function, distribution):
        if not callable(function):
            raise TypeError("function must be callable on an (n, dimension) array")
        if distribution is None:
            raise ValueError("model sensitivity indices require an input distribution")
        self.function, self.distribution = function, distribution


def _evaluator(surrogate, backend, threads):
    if isinstance(surrogate, _FunctionTarget):
        if backend != "cpu":
            raise ValueError("model functions are evaluated as given; backend must be 'cpu'")
        def evaluate(x):
            x = np.ascontiguousarray(x, dtype=np.float64)
            y = np.asarray(surrogate.function(x), dtype=np.float64).reshape(-1)
            if y.shape != (len(x),) or not np.isfinite(y).all():
                raise ValueError("model function must return one finite value per row")
            return y
        return evaluate
    if backend == "cpu":
        # Internal draws lie in the law's support by construction, so the public support
        # check is skipped; the core still rejects nonfinite queries.
        scratch, threads = surrogate.make_scratch(), _threads(threads)
        def evaluate(x):
            out = np.empty(len(x))
            _core.predict_into(surrogate._atlas, _clamp(surrogate, np.ascontiguousarray(x)), out, scratch, None, None,
                               threads)
            return out
        return evaluate
    if backend == "cuda":
        import cupy
        device = surrogate.to_gpu()
        return lambda x: cupy.asnumpy(device.predict(x))
    raise ValueError("backend must be 'cpu' or 'cuda'")


class _UpdateLookup:
    """Evaluate partners that differ from A in one column or along one direction, with
    O(anchors) lookup per point from A's distances.

    Assignments always equal full lookup (see nearest_after_column_update and
    nearest_after_direction_update in atlas.hpp).
    """

    def __init__(self, surrogate, threads):
        self.surrogate, self.threads = surrogate, _threads(threads)
        self.anchors = len(surrogate.input_srom.support)
        self.scratch = surrogate.make_scratch()

    def rows(self, batch_rows, budget=64*1024**2):
        return max(1, min(batch_rows, budget//(8*self.anchors)))

    def base(self, A):
        out = np.empty((len(A), self.anchors))
        _core.squared_distances_into(self.surrogate._atlas, A, out, self.threads)
        return out

    def _predict(self, partner, ids):
        out = np.empty(len(partner))
        _core.predict_assigned_into(self.surrogate._atlas, partner, out, self.scratch, ids, None, self.threads)
        clamped = _clamp(self.surrogate, partner)
        if clamped is not partner:      # partners beyond the cap: evaluated at their clamped points
            moved = np.flatnonzero(np.any(clamped != partner, axis=1))
            values = np.empty(len(moved))
            _core.predict_into(self.surrogate._atlas, np.ascontiguousarray(clamped[moved]), values, self.scratch,
                               None, None, self.threads)
            out[moved] = values
        return out

    def evaluate(self, partner, A, distances, column, values):
        """partner equals A except column, which holds values."""
        ids = np.empty(len(A), dtype=np.uintp)
        _core.assign_column_into(self.surrogate._atlas, A, distances, column, values, ids, self.threads)
        return self._predict(partner, ids)

    def evaluate_direction(self, partner, A, distances, direction, steps):
        """partner = A + outer(steps, direction), as rounded by NumPy."""
        ids = np.empty(len(A), dtype=np.uintp)
        _core.assign_direction_into(self.surrogate._atlas, A, distances, direction, steps, partner, ids,
                                    self.threads)
        return self._predict(partner, ids)


def _pick_freeze(law, scheme, rows_total, draw, evaluate, batch_rows, updates=None):
    d = law.dimension
    gaussian = scheme == "gaussian_dependent"
    if gaussian:
        directions, weights = _gaussian_partners(law)
    first, total = _RowSums(d, 3), _RowSums(d, 5)
    shift, evaluations, done = None, 0, 0
    if updates is not None:
        batch_rows = updates.rows(batch_rows)
    while done < rows_total:
        rows = min(batch_rows, rows_total-done)
        A, B = (np.ascontiguousarray(M, dtype=np.float64) for M in draw(rows))
        fA, fB = evaluate(A), evaluate(B)
        if shift is None:   # Sobol estimators are shift invariant; centring avoids cancellation
            shift = float(np.mean(fA))
        yA, yB = fA-shift, fB-shift
        # Row i: the replacement column of the total partner T_i, which differs from A only there.
        replacement = np.ascontiguousarray((B-(A-B) @ weights.T).T if gaussian else B.T)
        distances = updates.base(A) if updates is not None else None
        partner = A.copy()
        for i in range(d):
            partner[:, i] = replacement[i]
            if updates is not None:
                yT = updates.evaluate(partner, A, distances, i, replacement[i])-shift
            else:
                yT = evaluate(partner)-shift
            partner[:, i] = A[:, i]
            # Independent inputs: T_i shares only X_i with B, so it is also the first-order partner.
            if gaussian:
                steps = B[:, i]-A[:, i]
                F = A+np.outer(steps, directions[i])
                yF = (updates.evaluate_direction(F, A, distances, directions[i], steps) if updates is not None
                      else evaluate(F))-shift
            else:
                yF = yT
            first.add(i, np.column_stack([yB*yF, (yB+yF)/2, (yB*yB+yF*yF)/2]))
            total.add(i, np.column_stack([(yA-yT)**2/2, yA, yB, yA*yA, yB*yB]))
        evaluations += rows*(2+d*(2 if gaussian else 1))
        first.rows += rows
        total.rows += rows
        done += rows
    S, Se, T, Te = (np.empty(d) for _ in range(4))
    variance = variance_se = np.nan
    for i in range(d):
        S[i], Se[i] = _janon(first, i)
        T[i], Te[i], variance, variance_se = _jansen(total, i)
    return S, Se, T, Te, float(variance), float(variance_se), evaluations, shift


def _rank_estimate(x, y):
    """Gamboa-Klein-Lagnoux rank estimator of all first-order indices from one sample."""
    n = len(y)
    mean, second = float(np.mean(y)), float(np.mean(y*y))
    variance = second-mean*mean
    out = np.empty(x.shape[1])
    if not variance > 0:
        out[:] = np.nan
        return out, variance
    for i in range(x.shape[1]):
        order = np.argsort(x[:, i], kind="stable")
        neighbour = np.empty(n, dtype=np.intp)
        neighbour[order[:-1]] = order[1:]
        neighbour[order[-1]] = order[-1]
        out[i] = (float(np.mean(y*y[neighbour]))-mean*mean)/variance
    return out, variance


def sobol_indices(surrogate, *, n_samples=16384, seed=0, estimator="pick_freeze", sampler="iid",
                  replicates=None, batch_rows=8192, threads=1, backend="cpu", lookup="auto"):
    """Sobol indices of the surrogate under its input law (see ``SROM.sobol_indices``)."""
    started = perf_counter()
    law = surrogate.distribution
    if law is None:
        raise ValueError("Sobol indices require a declared input distribution")
    n = _integer(n_samples, "n_samples", 16)
    seed = _integer(seed, "seed", 0)
    batch_rows = _integer(batch_rows, "batch_rows")
    if estimator not in ("pick_freeze", "rank"):
        raise ValueError("estimator must be 'pick_freeze' or 'rank'")
    if sampler not in ("iid", "rqmc"):
        raise ValueError("sampler must be 'iid' or 'rqmc'")
    if estimator == "rank" and sampler != "iid":
        raise ValueError("the rank estimator uses IID samples")
    if sampler == "rqmc" and n & (n-1):
        raise ValueError("randomized QMC needs n_samples to be a power of two")
    if lookup not in ("auto", "column", "full"):
        raise ValueError("lookup must be 'auto', 'column', or 'full'")
    if lookup == "column" and backend != "cpu":
        raise ValueError("column-update lookup runs on the CPU backend")
    use_column = (lookup == "column" or (lookup == "auto" and backend == "cpu")) and \
        not isinstance(surrogate, _FunctionTarget)
    default_replicates = {"iid": 1, "rqmc": 8}[sampler] if estimator == "pick_freeze" else 10
    replicates = default_replicates if replicates is None else _integer(replicates, "replicates")
    d = law.dimension
    evaluate = _evaluator(surrogate, backend, threads)
    if estimator == "rank":
        # Valid for any law that can be sampled: no conditional sampling is needed.
        scheme = "given_data"
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
        x = law.sample(n, rng)
        y = evaluate(x)
        y = y-float(np.mean(y))
        S, variance = _rank_estimate(x, y)
        chunks = [_rank_estimate(x[part], y[part])[0] for part in np.array_split(np.arange(n), replicates)]
        Se = np.std(chunks, axis=0, ddof=1)/sqrt(replicates) if replicates > 1 else np.full(d, np.nan)
        return SobolIndices(S, Se, None, None, float(variance), None, "rank", scheme, "iid", n, replicates,
                            n, seed, {"elapsed_seconds": perf_counter()-started, "backend": backend,
                                      "standard_errors": "subsample spread (approximate)"})
    scheme = dependence_scheme(law)
    runs = []
    for r in range(replicates):
        if sampler == "iid":
            # Separate row-major A and B streams: the sample does not depend on batch_rows
            # (or on the memory cap the update lookup applies to it).
            streams = [np.random.default_rng(np.random.SeedSequence([seed, 1, r, side])) for side in (0, 1)]
            def draw(rows, streams=streams):
                return tuple(_iid_rows(law, stream, rows) for stream in streams)
        else:
            points = qmc.Sobol(2*d, scramble=True, seed=np.random.default_rng(np.random.SeedSequence([seed, 2, r])))
            def draw(rows, points=points):
                u = points.random(rows)
                return law.transform_uniform(u[:, :d]), law.transform_uniform(u[:, d:])
        runs.append(_pick_freeze(law, scheme, n, draw, evaluate, batch_rows,
                                 _UpdateLookup(surrogate, threads) if use_column else None))
    evaluations = sum(run[6] for run in runs)
    if replicates == 1:
        S, Se, T, Te, variance, variance_se, _, shift = runs[0]
        errors = "delta method"
    else:
        stack = lambda k: np.array([run[k] for run in runs])
        S, T = stack(0).mean(axis=0), stack(2).mean(axis=0)
        Se, Te = stack(0).std(axis=0, ddof=1)/sqrt(replicates), stack(2).std(axis=0, ddof=1)/sqrt(replicates)
        variance = float(stack(4).mean())
        variance_se = float(stack(4).std(ddof=1)/sqrt(replicates))
        shift = runs[0][7]
        errors = "replicate spread"
    if not variance > 0:
        S = Se = T = Te = np.full(d, np.nan)
    diagnostics = {"elapsed_seconds": perf_counter()-started, "backend": backend, "threads": threads,
                   "lookup": "column_update" if use_column else "full",
                   "batch_rows": batch_rows, "output_shift": shift, "standard_errors": errors,
                   "evaluations_per_row": 2+d*(1 if scheme == "independent" else 2),
                   "zero_variance": not variance > 0}
    return SobolIndices(S, Se, T, Te, variance, variance_se, "pick_freeze", scheme, sampler, n, replicates,
                        evaluations, seed, diagnostics)


@dataclass(frozen=True)
class ShapleyEffects:
    """Normalized Shapley effects (they sum to one) with standard errors.

    ``effects * variance`` gives the unnormalized effects. ``method`` is
    ``"exact"`` (every subset, equivalent to all permutations) or
    ``"random_permutations"``; ``n_permutations`` is None for the exact method.
    """
    effects: np.ndarray
    standard_error: np.ndarray
    variance: float
    variance_standard_error: float
    method: str
    scheme: str
    n_permutations: int | None
    n_outer: int
    n_inner: int
    n_variance: int
    evaluations: int
    seed: int
    diagnostics: dict = field(default_factory=dict)


def _output_variance(law, n, seed, evaluate, batch_rows):
    """Unbiased output variance from a separate IID sample, with its standard error."""
    stream = np.random.default_rng(np.random.SeedSequence([seed, 4]))
    y = np.concatenate([evaluate(_iid_rows(law, stream, min(batch_rows, n-i))) for i in range(0, n, batch_rows)])
    y = y-float(np.mean(y))
    variance = float(np.sum(y*y)/(n-1))
    return variance, float(sqrt(max(float(np.mean(y**4))-variance**2, 0.)/n))


def _subset_weights(d):
    """Subsets as masks (each nonempty proper subset, by size) and the Shapley coefficients a[i, K]
    with Shapley_i * Var = sum_K a[i, K] c(K) + Var/d, where c(K) = E[Var(Y | X_-K)]."""
    from itertools import combinations
    from math import factorial
    weight = [factorial(s)*factorial(d-s-1)/factorial(d) for s in range(d)]
    masks, coefficients = [], []
    for size in range(1, d):
        for members in combinations(range(d), size):
            mask = np.zeros(d, dtype=bool)
            mask[list(members)] = True
            masks.append(mask)
            coefficients.append(np.where(mask, weight[size-1], -weight[size]))
    return np.array(masks, dtype=bool).reshape(-1, d), np.array(coefficients).reshape(-1, d).T


def _evaluate_rows(evaluate, points, batch_rows):
    flat = points.reshape(-1, points.shape[-1])
    parts = [evaluate(flat[i:i+batch_rows]) for i in range(0, len(flat), batch_rows)]
    return (np.concatenate(parts) if parts else np.empty(0)).reshape(points.shape[:-1])


def _streams(seed, tag):
    return [np.random.default_rng(np.random.SeedSequence([seed, tag, part])) for part in range(3)]


def _shapley_exact(law, gaussian, n_outer, n_inner, seed, evaluate, batch_rows):
    """Per outer draw o, l[o, i] = sum_K a[i, K] s2_o(K), where s2_o(K) is the inner sample variance
    with X_-K fixed at W_o. All subsets share W_o and the inner draws (common random numbers)."""
    d = law.dimension
    masks, coefficients = _subset_weights(d)
    if gaussian:
        precision = linalg.cho_solve((law._chol, True), np.eye(d))
        regressions = [linalg.solve(precision[np.ix_(m, m)], precision[np.ix_(m, ~m)], assume_a="pos")
                       for m in masks]
    _, outer_stream, inner_stream = _streams(seed, 5)
    per_chunk = max(1, batch_rows//max(1, len(masks)*n_inner))
    rows = []
    for start in range(0, n_outer, per_chunk):
        outer = min(per_chunk, n_outer-start)
        W = _iid_rows(law, outer_stream, outer)
        Z = _iid_rows(law, inner_stream, outer*n_inner).reshape(outer, n_inner, d)
        points = np.broadcast_to(W[:, None, None, :], (outer, n_inner, len(masks), d)).copy()
        for k, m in enumerate(masks):
            if gaussian:   # Matheron: X_K = Z_K - Q_KK^-1 Q_K,-K (W_-K - Z_-K)
                points[:, :, k, m] = Z[:, :, m]-(W[:, None, ~m]-Z[:, :, ~m]) @ regressions[k].T
            else:
                points[:, :, k, m] = Z[:, :, m]
        values = _evaluate_rows(evaluate, points, batch_rows)
        rows.append(np.var(values, axis=1, ddof=1) @ coefficients.T)
    return np.concatenate(rows) if rows else np.zeros((n_outer, d)), len(masks)*n_outer*n_inner


def _shapley_random(law, gaussian, n_permutations, n_outer, n_inner, seed, evaluate, batch_rows):
    """Song-Nelson-Staum random permutations in blocks of d cyclic rotations (every input takes
    every position once per block; each rotation is still a uniform permutation). Returns D[p, i],
    the contribution of input i in permutation p excluding the final Var term, which every input
    receives in 1/d of each block.

    Within a permutation the steps share the outer draws and the inner noise (common random
    numbers), so consecutive c(J) estimates are positively correlated and their differences
    less noisy. For correlated Gaussians, with Q_pi = U^T U the permuted precision (U upper
    triangular), the draw of X_J (J the first j permuted inputs) given X_-J = W_-J is
    W_J + (U^-1)[:j, :j] (eta - U (W - mu))[:j]: one factorization per permutation, then a
    cumulative sum gives every step in O(d^2) per inner draw.
    """
    d = law.dimension
    if gaussian:
        mean = np.asarray(law.mean, dtype=float)
        precision = linalg.cho_solve((law._chol, True), np.eye(d))
        identity = np.eye(d)
    order_stream, outer_stream, inner_stream = _streams(seed, 3)
    contributions = np.zeros((n_permutations, d))
    per_chunk = max(1, batch_rows//max(1, n_outer*n_inner*(d-1)))
    steps = np.arange(d-1)
    for start in range(0, n_permutations, per_chunk):
        chunk = np.arange(start, min(start+per_chunk, n_permutations))
        orders = np.empty((len(chunk), d), dtype=np.intp)
        for row, p in enumerate(chunk):
            if p % d == 0:
                base_order = order_stream.permutation(d)
            orders[row] = np.roll(base_order, -(p % d))
        W = _iid_rows(law, outer_stream, len(chunk)*n_outer).reshape(len(chunk), n_outer, d)
        if gaussian:
            eta = inner_stream.standard_normal((len(chunk), n_outer, n_inner, d))
            points = np.empty((len(chunk), n_outer, n_inner, d-1, d))
            for row, order in enumerate(orders):
                # Finite by construction; SciPy's finiteness checks would cost more than the solves.
                U = linalg.cholesky(precision[np.ix_(order, order)], lower=False, check_finite=False)
                inverse = linalg.solve_triangular(U, identity, lower=False, check_finite=False)
                w = (W[row]-mean)[:, order]
                g = eta[row]-(w @ U.T)[:, None, :]
                E = np.cumsum(inverse*g[:, :, None, :], axis=-1)    # E[k, j] = sum_{m<=j} U^-1[k, m] g[m]
                permuted = W[row][:, None, None, order]+np.swapaxes(np.triu(E), -1, -2)[:, :, :d-1, :]
                points[row][..., order] = permuted
        else:
            Z = _iid_rows(law, inner_stream, len(chunk)*n_outer*n_inner).reshape(len(chunk), n_outer, n_inner, d)
            rank = np.empty_like(orders)
            np.put_along_axis(rank, orders, np.arange(d)[None, :], axis=1)
            inside = rank[:, None, :] <= steps[None, :, None]                # (p, step, input)
            points = np.where(inside[:, None, None], Z[:, :, :, None, :], W[:, :, None, None, :])
        values = _evaluate_rows(evaluate, points, batch_rows)                 # (p, o, h, d-1)
        cost = np.c_[np.zeros(len(chunk)), np.var(values, axis=2, ddof=1).mean(axis=1)]   # c(J_0..J_{d-1})
        rows = chunk[:, None]
        contributions[rows, orders[:, :-1]] = np.diff(cost, axis=1)
        contributions[chunk, orders[:, -1]] = -cost[:, -1]
    return contributions, n_permutations*n_outer*n_inner*(d-1)


def shapley_effects(surrogate, *, n_permutations=2048, seed=0, n_outer=None, n_inner=3, n_variance=65536,
                    exact_permutations=False, batch_rows=8192, threads=1, backend="cpu"):
    """Shapley effects of the surrogate under its input law (see ``SROM.shapley_effects``)."""
    started = perf_counter()
    law = surrogate.distribution
    if law is None:
        raise ValueError("Shapley effects require a declared input distribution")
    m = _integer(n_permutations, "n_permutations", 2)
    seed = _integer(seed, "seed", 0)
    n_inner = _integer(n_inner, "n_inner", 2)
    n_variance = _integer(n_variance, "n_variance", 16)
    batch_rows = _integer(batch_rows, "batch_rows")
    if not isinstance(exact_permutations, (bool, np.bool_)):
        raise ValueError("exact_permutations must be True or False")
    d = law.dimension
    exact = bool(exact_permutations)
    if exact and d > 12:
        raise ValueError("exact permutations enumerate 2^d subsets; use them for at most 12 inputs")
    scheme = dependence_scheme(law)
    gaussian = scheme == "gaussian_dependent"
    subsets = 2**d-2
    if n_outer is None:   # exact: match the random-permutation budget m (d-1) outer draws
        n_outer = max(2, -(-m*(d-1)//subsets)) if exact and subsets else (2 if exact else 1)
    n_outer = _integer(n_outer, "n_outer", 2 if exact else 1)
    evaluate = _evaluator(surrogate, backend, threads)
    variance, variance_se = _output_variance(law, n_variance, seed, evaluate, batch_rows)
    # Shapley_i = mean(terms[:, i])/Var + 1/d. Independent units: outer draws (exact) or
    # rotation blocks (random), whose spread gives the standard errors.
    if exact:
        terms, evaluations = _shapley_exact(law, gaussian, n_outer, n_inner, seed, evaluate, batch_rows)
        units = terms
    else:
        m = max(2, -(-m//d))*d       # whole rotation blocks, at least two for standard errors
        terms, evaluations = _shapley_random(law, gaussian, m, n_outer, n_inner, seed, evaluate, batch_rows)
        units = terms.reshape(-1, d, d).mean(axis=1)
    zero = not variance > 0
    if zero:
        effects = errors = np.full(d, np.nan)
    else:
        mean = terms.mean(axis=0)
        effects = mean/variance+1/d
        errors = np.sqrt(units.var(axis=0, ddof=1)/len(units)/variance**2
                         + (mean/variance*variance_se/variance)**2)
    diagnostics = {"elapsed_seconds": perf_counter()-started, "backend": backend, "threads": threads,
                   "batch_rows": batch_rows, "common_random_numbers": True, "zero_variance": zero,
                   "subsets": subsets if exact else None,
                   "standard_errors": ("outer-draw" if exact else "rotation-block")+" spread plus variance delta method"}
    return ShapleyEffects(effects, errors, variance, variance_se, "exact" if exact else "random_permutations",
                          scheme, None if exact else m, n_outer, n_inner, n_variance, evaluations+n_variance, seed,
                          diagnostics)


def model_sobol_indices(function, distribution, **options):
    """Sobol indices of any vectorized model ``function(x) -> (n,)`` under ``distribution``.

    The same estimators, schemes, and standard errors as ``SROM.sobol_indices`` (all of
    its options except ``lookup``, ``threads``, and ``backend``), for references against
    which surrogate indices are compared. Every partner point calls ``function``:
    pick-freeze costs ``N(d+2)`` evaluations (``N(2d+2)`` for correlated Gaussians).
    """
    if any(key in options for key in ("lookup", "backend", "threads")):
        raise ValueError("lookup, backend, and threads apply to surrogates only")
    return sobol_indices(_FunctionTarget(function, distribution), lookup="full", **options)


def model_shapley_effects(function, distribution, **options):
    """Shapley effects of any vectorized model ``function(x) -> (n,)`` under ``distribution``
    (the options of ``SROM.shapley_effects`` except ``threads`` and ``backend``)."""
    if any(key in options for key in ("backend", "threads")):
        raise ValueError("backend and threads apply to surrogates only")
    return shapley_effects(_FunctionTarget(function, distribution), **options)
