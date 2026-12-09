"""Budgeted, smoothed joint SROM optimization. No response model is called here."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import minimize, OptimizeResult
from scipy.special import ndtr


@dataclass(frozen=True)
class InputSROM:
    support: np.ndarray
    probabilities: np.ndarray
    diagnostics: dict | None = None

    def __post_init__(self):
        x = np.array(self.support, dtype=float, order="C", copy=True)
        p = np.array(self.probabilities, dtype=float, order="C", copy=True)
        if x.ndim != 2 or not all(x.shape) or p.shape != (len(x),):
            raise ValueError("support must be (anchors, dimension) and probabilities (anchors,)")
        if not np.isfinite(x).all() or not np.isfinite(p).all() or np.any(p < 0):
            raise ValueError("support and nonnegative probabilities must be finite")
        if not np.isclose(p.sum(), 1., rtol=0, atol=1e-8):
            raise ValueError("probabilities must sum to one; invalid weights are not normalized")
        x.setflags(write=False); p.setflags(write=False)
        object.__setattr__(self, "support", x)
        object.__setattr__(self, "probabilities", p)


class _SmoothObjective:
    """Vectorized residuals and exact gradients in physical support coordinates."""
    def __init__(self, distribution, size, orders, grid, widths, weights, scales=None):
        self.d, self.m = distribution.dimension, size
        self.orders = np.array(orders, dtype=int)
        self.grid, self.widths = grid, widths
        self.pairs = np.triu_indices(self.d, 1)
        self.targets = {
            "cdf": distribution.cdf(grid),
            "moments": distribution.raw_moments(orders),
            "cross": distribution.cross_moments()[self.pairs],
        }
        self.weights = dict(zip(self.targets, weights))
        self.scales = {}
        if isinstance(scales, str):
            if scales != "absolute":
                raise ValueError("statistic_scales must be None, 'absolute', or a dict")
            scales = {name: 1. for name in self.targets}
        scales = {} if scales is None else scales
        if not isinstance(scales, dict) or set(scales) - set(self.targets):
            raise ValueError("statistic_scales keys must be cdf, moments, or cross")
        # Natural magnitudes: residuals become relative, so a statistic measured in large
        # units (a mean of squares near 1e7, say) cannot swamp the CDF and the others.
        second = np.diag(distribution.cross_moments())
        natural = {"cdf": 1., "moments": distribution.absolute_moments(self.orders),
                   "cross": np.sqrt(second[self.pairs[0]]*second[self.pairs[1]])}
        for name, target in self.targets.items():
            if not np.isfinite(target).all():
                raise ValueError(f"nonfinite target {name} statistics")
            scale = np.broadcast_to(np.asarray(scales.get(name, natural[name]), dtype=float), target.shape).copy()
            if not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("statistic scales must be finite and strictly positive")
            self.scales[name] = scale

    def unpack(self, z):
        return z[:self.m*self.d].reshape(self.m, self.d), z[self.m*self.d:]

    def evaluate(self, z):
        x, p = self.unpack(z)
        loss = 0.
        gp = np.zeros(self.m)
        gx = np.zeros_like(x)
        # Only CDF and marginal-moment features need an anchor axis. Cross
        # statistics/gradients use matrix products, not a (D*(D-1)/2, K)
        # feature array or one Python iteration per coordinate pair.
        if self.weights["cdf"]:
            diff = (self.grid[:, :, None] - x.T[:, None, :]) / self.widths[:, None, None]
            feature = ndtr(diff)
            error = feature @ p - self.targets["cdf"]
            residual = self.weights["cdf"] * error / self.scales["cdf"]**2
            loss += 0.5 * self.weights["cdf"] * np.sum((error/self.scales["cdf"])**2)
            gp += np.einsum("dg,dgm->m", residual, feature)
            density = np.exp(-0.5*diff**2) / np.sqrt(2*np.pi) / self.widths[:, None, None]
            gx -= np.einsum("dg,dgm->md", residual, density) * p[:, None]
        if self.weights["moments"]:
            feature = x.T[:, None, :] ** self.orders[None, :, None]
            error = feature @ p - self.targets["moments"]
            residual = self.weights["moments"] * error / self.scales["moments"]**2
            loss += 0.5 * self.weights["moments"] * np.sum((error/self.scales["moments"])**2)
            gp += np.einsum("dq,dqm->m", residual, feature)
            derivative = self.orders[None, :, None] * x.T[:, None, :] ** (self.orders[None, :, None]-1)
            gx += np.einsum("dq,dqm->md", residual, derivative) * p[:, None]
        if self.weights["cross"] and self.d > 1:
            error = (x.T @ (p[:, None]*x))[self.pairs] - self.targets["cross"]
            residual = self.weights["cross"] * error / self.scales["cross"]**2
            loss += 0.5 * self.weights["cross"] * np.sum((error/self.scales["cross"])**2)
            matrix = np.zeros((self.d, self.d))
            matrix[self.pairs] = residual
            matrix[(self.pairs[1], self.pairs[0])] = residual
            product = x @ matrix
            gx += product * p[:, None]
            gp += 0.5*np.einsum("md,md->m", x, product)
        return float(loss), np.concatenate([gx.ravel(), gp])

    def residual_summary(self, z, discrete=False):
        x, p = self.unpack(z)
        diff = (self.grid[:, :, None] - x.T[:, None, :]) / self.widths[:, None, None]
        statistics = {
            "cdf": ((diff >= 0) if discrete else ndtr(diff)) @ p,
            "moments": (x.T[:, None, :] ** self.orders[None, :, None]) @ p,
            "cross": (x.T @ (p[:, None]*x))[self.pairs],
        }
        result = {}
        for name, statistic in statistics.items():
            error = statistic - self.targets[name]
            result[name] = {
                "weighted_sse": float(0.5*self.weights[name]*np.sum((error/self.scales[name])**2)),
                "max_absolute_error": float(np.max(np.abs(error))) if error.size else 0.,
            }
        return result


class _StopOptimization(Exception):
    pass


class _ProbabilityObjective:
    """Cache fixed-support features; cross terms still use O(D**2 + K*D) space."""
    def __init__(self, objective, support):
        self.objective, self.support = objective, support
        self.features = {}
        if objective.weights["cdf"]:
            diff = ((objective.grid[:, :, None] - support.T[:, None, :])
                    / objective.widths[:, None, None])
            self.features["cdf"] = ndtr(diff)
        if objective.weights["moments"]:
            self.features["moments"] = support.T[:, None, :] ** objective.orders[None, :, None]

    def evaluate(self, probabilities):
        obj, x, p = self.objective, self.support, probabilities
        loss, gradient = 0., np.zeros(obj.m)
        for name, feature in self.features.items():
            error = feature @ p - obj.targets[name]
            residual = obj.weights[name]*error/obj.scales[name]**2
            loss += .5*obj.weights[name]*np.sum((error/obj.scales[name])**2)
            gradient += np.einsum("dq,dqm->m", residual, feature)
        if obj.weights["cross"] and obj.d > 1:
            error = (x.T @ (p[:, None]*x))[obj.pairs] - obj.targets["cross"]
            residual = obj.weights["cross"]*error/obj.scales["cross"]**2
            loss += .5*obj.weights["cross"]*np.sum((error/obj.scales["cross"])**2)
            matrix = np.zeros((obj.d, obj.d))
            matrix[obj.pairs] = residual
            matrix[(obj.pairs[1], obj.pairs[0])] = residual
            gradient += .5*np.einsum("md,md->m", x, x @ matrix)
        return float(loss), gradient


def _slsqp_workspace_bytes(variables):
    # Conservative estimate for one equality and simple bounds, covering the
    # quadratic work arrays in both the older Fortran and newer C SciPy SLSQP.
    # This is solver workspace, not a bound on total process RSS.
    return 8*(16*variables*variables + 128*variables + 128)


def _project_simplex(values):
    # A component more than one below the maximum cannot be active on the
    # unit simplex. Clipping that tail prevents overflow in subtraction/sums.
    with np.errstate(over="ignore"):
        shifted = np.maximum(values - np.max(values), -1.)
    ordered = np.sort(shifted)[::-1]
    thresholds = (np.cumsum(ordered)-1)/np.arange(1, len(values)+1)
    active = np.flatnonzero(ordered > thresholds)
    return np.maximum(shifted-thresholds[active[-1]], 0.)


def _spg_workspace_bytes(size):
    # Conservative linear allowance for iterates, gradients, line-search and
    # sorting scratch. Objective feature storage is accounted for separately.
    return 8*(32*size + 128)


def _simplex_spg(fun, initial, *, max_iterations, gradient_tolerance, callback):
    """Spectral projected gradient with a safeguarded nonmonotone line search.

    Uses matrix-free value/gradient callbacks and O(K) solver workspace. The
    ten-value Armijo window follows the SPG approach of Birgin et al. (2000).
    No Gram matrix, Hessian factorization, or interior probability map is used.
    Every trial is feasible and goes through the caller's work-budget checks.
    """
    p = np.array(initial, dtype=float, copy=True)
    value, gradient = fun(p)
    history = [value]
    alpha = 1./max(1., float(np.max(gradient)-np.min(gradient)))
    iterations = 0

    def result(status, message):
        return OptimizeResult(x=p, fun=value, jac=gradient, nit=iterations,
                              success=status == 0, status=status, message=message)

    while True:
        if np.max(np.abs(p-_project_simplex(p-gradient))) <= gradient_tolerance:
            return result(0, "Probability projected stationarity tolerance reached")
        if iterations >= max_iterations:
            return result(9, "Probability iteration budget exhausted")
        with np.errstate(over="ignore", invalid="ignore"):
            proposed = p-alpha*gradient
        if not np.isfinite(proposed).all():
            return result(8, "Probability spectral step overflowed before stationarity")
        direction = _project_simplex(proposed)-p
        slope = float(gradient @ direction)
        if not np.isfinite(slope) or slope >= 0. or not np.any(direction):
            return result(8, "Probability step stagnated before stationarity")
        step = 1.
        reference = max(history)
        for _ in range(50):
            trial = p + step*direction
            # Roundoff in a convex combination can leave a tiny negative at a
            # simplex boundary. Normalize without excluding exact zero weights.
            trial = np.maximum(trial, 0.)
            trial /= trial.sum()
            if np.array_equal(trial, p):
                return result(8, "Probability line search stagnated before stationarity")
            new_value, new_gradient = fun(trial)
            if new_value <= reference + 1e-4*step*slope:
                break
            # Quadratic interpolation, safeguarded to reduce the trial step.
            curvature = 2.*(new_value-value-step*slope)
            candidate = -slope*step*step/curvature if curvature > 0. else .5*step
            step = float(np.clip(candidate, .1*step, .5*step))
        else:
            return result(8, "Probability line search failed before stationarity")
        displacement, change = trial-p, new_gradient-gradient
        sy = float(displacement @ change)
        ss = float(displacement @ displacement)
        alpha = float(np.clip(ss/sy, 1e-16, 1e16)) if sy > 0. and np.isfinite(sy) else 1e16
        p, value, gradient = trial, new_value, new_gradient
        history.append(value)
        history = history[-10:]
        iterations += 1
        callback(p)


def _stationarity(z, gradient, dimension, bounds, optimize_locations):
    """Infinity norm of unit-step projected gradients in unit-box coordinates."""
    size = len(z)//(dimension+1)
    nlocations = size*dimension
    p, gp = z[nlocations:], gradient[nlocations:]
    residual = float(np.max(np.abs(p-_project_simplex(p-gp))))
    if optimize_locations:
        x = z[:nlocations].reshape(-1, dimension)
        span = bounds[:, 1]-bounds[:, 0]
        unit = (x-bounds[:, 0])/span
        gx = gradient[:nlocations].reshape(x.shape)*span
        residual = max(residual, float(np.max(np.abs(unit-np.clip(unit-gx, 0., 1.)))))
    return residual


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _auto_objective_backend(objective, moving, iterations, evaluations, seconds):
    """Cheap workload policy; small fits do not even import the GPU runtime.

    This is a benchmark-informed heuristic, not a hardware-independent crossover.
    Weight magnitudes affect the fit, but only enabled groups affect kernel work.
    """
    if not moving:
        return "numpy", "fixed_support_probability_fit"
    if iterations < 10 or evaluations < 32 or (seconds is not None and seconds < 10.):
        return "numpy", "short_work_budget"
    obj = objective
    work = obj.m*obj.d*(
        4*obj.grid.shape[1]*bool(obj.weights["cdf"])
        + 2*len(obj.orders)*bool(obj.weights["moments"])
        + obj.d*bool(obj.weights["cross"] and obj.d > 1))
    if work < 4_000_000:
        return "numpy", "small_objective_workload"
    return "torch-cuda", "large_objective_workload"


def _make_torch_objective(objective):
    try:
        from ._torch_objective import TorchObjective
    except ImportError as error:
        raise ImportError("GPU objective evaluation requires a separately installed "
                          "CUDA-enabled PyTorch") from error
    return TorchObjective(objective)


def optimize_input_srom(distribution, size, *, seed=0, moment_orders=(1, 2),
                        cdf_grid_size=17, smoothing_widths=None,
                        objective_weights=(1., 1., 1.), statistic_scales=None,
                        support_bounds=None, quantile_bounds=(0.001, 0.999),
                        initial_support=None, optimize_locations=True,
                        max_iterations=150, max_evaluations=500, max_seconds=None,
                        tolerance=1e-9, cancellation=None, method="auto",
                        max_solver_bytes=64*1024**2, gradient_tolerance=1e-5,
                        objective_backend="auto", probability_method="auto"):
    """Fit locations/probabilities with analytic gradients and bounded work.

    ``method='auto'`` uses joint SLSQP for small fits when its estimated workspace
    fits ``max_solver_bytes`` and the probability policy selects SLSQP; otherwise
    it uses alternating location/probability updates.
    ``'slsqp'`` and ``'alternating'`` select either backend explicitly. The
    alternating backend uses L-BFGS-B in unit-box location coordinates and
    probability-only SLSQP or spectral projected gradient (SPG), retaining
    nonnegativity/simplex constraints. ``probability_method='auto'`` retains
    SLSQP for fewer than 256 anchors when its workspace fits, and otherwise
    uses linear-workspace SPG.
    Select ``'slsqp'`` or ``'spg'`` explicitly to compare probability solvers.
    Fixed-support fitting always solves only for probabilities.

    ``objective_backend='auto'`` uses NumPy for small/short/fixed-support fits
    and tries compiled float64 CUDA kernels for larger location fits. It falls
    back to NumPy if GPU setup or execution is unavailable. GPU acceleration
    requires separately installed CUDA-enabled PyTorch. Explicit ``'numpy'``
    avoids GPU discovery; ``'torch-cuda'`` requires GPU execution and propagates
    backend failures. Cached probability updates remain on NumPy. Disk caches follow
    PyTorch's ``TORCHINDUCTOR_CACHE_DIR`` / ``TRITON_CACHE_DIR`` settings.

    Statistic residuals are relative by default: each marginal moment of order q
    is divided by ``E|X_a|^q`` and each cross-moment by
    ``sqrt(E[X_a^2] E[X_b^2])``; CDF residuals are already probabilities. This keeps
    statistics in large units (heavy tails, large offsets) from swamping the rest.
    ``statistic_scales="absolute"`` restores unit scales; a dict sets scales per
    group (missing groups keep the default). Scales never change sampling or the
    distance metric.
    Budgets include setup/compilation and are checked between evaluations; an
    active compilation or numerical kernel may finish after the deadline. A stopped
    solve returns the best feasible iterate, never labels it converged.
    """
    started = perf_counter()
    size = _integer(size, "size")
    max_iterations = _integer(max_iterations, "max_iterations")
    max_evaluations = _integer(max_evaluations, "max_evaluations")
    cdf_grid_size = _integer(cdf_grid_size, "cdf_grid_size", 2)
    orders = tuple(_integer(q, "moment order") for q in moment_orders)
    if not orders or len(set(orders)) != len(orders):
        raise ValueError("moment_orders must be nonempty and distinct")
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be positive and finite, or None for work-only budgets")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if method not in ("auto", "slsqp", "alternating"):
        raise ValueError("method must be auto, slsqp, or alternating")
    if objective_backend not in ("auto", "numpy", "torch-cuda"):
        raise ValueError("objective_backend must be auto, numpy, or torch-cuda")
    if probability_method not in ("auto", "slsqp", "spg"):
        raise ValueError("probability_method must be auto, slsqp, or spg")
    max_solver_bytes = _integer(max_solver_bytes, "max_solver_bytes")
    if not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError("gradient_tolerance must be positive and finite")
    weights = np.asarray(objective_weights, dtype=float)
    if weights.shape != (3,) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.any(weights):
        raise ValueError("objective_weights must have three finite nonnegative entries, at least one positive")
    qlo, qhi = quantile_bounds
    if not 0 < qlo < qhi < 1:
        raise ValueError("quantile_bounds must lie strictly between 0 and 1")
    d = distribution.dimension
    joint_bytes = _slsqp_workspace_bytes(size*(d+1))
    probability_slsqp_bytes = _slsqp_workspace_bytes(size)
    probability_solver = probability_method
    if probability_solver == "auto":
        probability_solver = ("slsqp" if size < 256 and probability_slsqp_bytes <= max_solver_bytes
                              else "spg")
    probability_bytes = (probability_slsqp_bytes if probability_solver == "slsqp"
                         else _spg_workspace_bytes(size))
    # L-BFGS-B with maxcor=10: floating-point and integer work arrays, plus
    # linear-size vectors. The two block solvers are not active simultaneously.
    location_bytes = 8*(32*size*d + 1200)
    chosen = "probabilities" if not optimize_locations else method
    if chosen == "auto":
        chosen = ("slsqp" if joint_bytes <= max_solver_bytes and probability_solver == "slsqp"
                  else "alternating")
    if chosen == "slsqp" and probability_method != "auto":
        if method == "auto":
            chosen = "alternating"
        else:
            raise ValueError("probability_method applies to alternating or fixed-support fitting; "
                             "joint method='slsqp' has no separate probability subproblem")
    workspace_bytes = (joint_bytes if chosen == "slsqp" else probability_bytes
                       if chosen == "probabilities" else max(probability_bytes, location_bytes))
    if workspace_bytes > max_solver_bytes:
        raise ValueError(f"estimated {chosen} solver workspace ({workspace_bytes} bytes) exceeds "
                         "max_solver_bytes; use method='auto' or increase the explicit limit")
    marginal_bounds = distribution.bounds
    finite_bounds = distribution.quantiles([qlo, qhi])
    bounds = np.where(np.isfinite(marginal_bounds), marginal_bounds, finite_bounds)
    if support_bounds is not None:
        bounds = np.array(support_bounds, dtype=float)
    if bounds.shape != (d, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("support_bounds must be finite increasing pairs for each input")
    if np.any(bounds[:, 0] < marginal_bounds[:, 0]) or np.any(bounds[:, 1] > marginal_bounds[:, 1]):
        raise ValueError("optimization bounds must lie inside the input support")
    grid = distribution.quantiles(np.linspace(qlo, qhi, cdf_grid_size))
    if smoothing_widths is None:
        quartiles = distribution.quantiles([.25, .75])
        widths = .15*(quartiles[:, 1]-quartiles[:, 0])
    else:
        widths = np.broadcast_to(np.asarray(smoothing_widths, dtype=float), (d,)).copy()
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("smoothing widths must be positive and finite")
    if initial_support is None:
        x0 = np.clip(distribution.sample(size, seed), bounds[:, 0], bounds[:, 1])
    else:
        x0 = np.array(initial_support, dtype=float, copy=True)
    if x0.shape != (size, d) or not np.isfinite(x0).all() or np.any(x0 < bounds[:, 0]) or np.any(x0 > bounds[:, 1]):
        raise ValueError("initial_support must be finite, correctly shaped, and within optimization bounds")
    obj = _SmoothObjective(distribution, size, orders, grid, widths, weights, statistic_scales)
    z0 = np.concatenate([x0.ravel(), np.full(size, 1/size)])
    nlocations = size*d
    lower = np.r_[np.tile(bounds[:, 0], size) if optimize_locations else x0.ravel(), np.zeros(size)]
    upper = np.r_[np.tile(bounds[:, 1], size) if optimize_locations else x0.ravel(), np.ones(size)]
    best, best_loss, best_gradient = None, np.inf, None
    evaluations = 0
    full_evaluations = probability_evaluations = 0
    initial_loss = None
    deadline = np.inf if max_seconds is None else started + max_seconds
    iterations = location_iterations = probability_iterations = rounds = 0
    compiled_objective = None
    objective_first_evaluation_seconds = None
    selected_objective_backend, objective_selection_reason = (
        _auto_objective_backend(obj, optimize_locations, max_iterations, max_evaluations, max_seconds)
        if objective_backend == "auto" else (objective_backend, "explicit_request"))
    objective_backend_fallback = None

    def check_limits(evaluation=True):
        if cancellation is not None and cancellation():
            raise _StopOptimization("cancelled")
        if perf_counter() >= deadline:
            raise _StopOptimization("time_budget_exhausted")
        if evaluation and evaluations >= max_evaluations:
            raise _StopOptimization("evaluation_budget_exhausted")

    def evaluate(z, cached=None):
        nonlocal evaluations, full_evaluations, probability_evaluations
        nonlocal best, best_loss, best_gradient, initial_loss
        nonlocal compiled_objective, objective_first_evaluation_seconds
        nonlocal selected_objective_backend, objective_backend_fallback
        check_limits()
        evaluations += 1
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if cached is None:
                full_evaluations += 1
                if selected_objective_backend == "torch-cuda":
                    first = compiled_objective is None
                    setup_started = perf_counter() if first else None
                    try:
                        if first:
                            compiled_objective = _make_torch_objective(obj)
                        value, gradient = compiled_objective.evaluate(z)
                        if (objective_backend == "auto" and
                                (not np.isfinite(value) or not np.isfinite(gradient).all())):
                            raise RuntimeError("GPU objective returned nonfinite values")
                    except (ImportError, OSError, RuntimeError) as error:
                        if objective_backend != "auto":
                            raise
                        objective_backend_fallback = f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"[:500]
                        selected_objective_backend = "numpy"
                        compiled_objective = None
                        # The failed request already consumes an evaluation.
                        # Retrying on CPU must honor remaining time/work limits.
                        check_limits()
                        evaluations += 1
                        full_evaluations += 1
                        value, gradient = obj.evaluate(z)
                    finally:
                        if first:
                            objective_first_evaluation_seconds = perf_counter() - setup_started
                else:
                    value, gradient = obj.evaluate(z)
            else:
                probability_evaluations += 1
                value, gradient = cached.evaluate(z[nlocations:])
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise _StopOptimization("nonfinite_objective")
        feasible = (np.all(z >= lower) and np.all(z <= upper)
                    and abs(z[nlocations:].sum()-1.) <= 1e-8)
        if feasible and value < best_loss:
            best, best_loss = z.copy(), value
            best_gradient = (gradient.copy() if cached is None else
                             np.r_[np.zeros(nlocations), gradient] if not optimize_locations else None)
        elif cached is None and best is not None and np.array_equal(z, best):
            best_gradient = gradient.copy()
        if initial_loss is None:
            initial_loss = value
        return value, gradient

    def iteration_callback(block):
        def callback(_):
            nonlocal iterations, location_iterations, probability_iterations
            iterations += 1
            if block == "locations":
                location_iterations += 1
            elif block == "probabilities":
                probability_iterations += 1
            check_limits(evaluation=False)
        return callback

    def probability_step(z, steps):
        check_limits()
        support, p = obj.unpack(z)
        cached = _ProbabilityObjective(obj, support)
        def fun(current):
            return evaluate(np.r_[support.ravel(), current], cached)
        if probability_solver == "spg":
            return _simplex_spg(fun, p, max_iterations=steps,
                                gradient_tolerance=gradient_tolerance,
                                callback=iteration_callback("probabilities"))
        return minimize(fun, p, jac=True, method="SLSQP", bounds=[(0., 1.)]*size,
                        constraints=[{"type": "eq", "fun": lambda p: p.sum()-1.,
                                      "jac": lambda p: np.ones(size)}],
                        callback=iteration_callback("probabilities"),
                        options={"maxiter": steps, "ftol": tolerance})

    solver_message = ""
    try:
        # Always establish a feasible starting candidate before entering the solver.
        evaluate(z0)
        if chosen == "slsqp":
            equality_jac = np.r_[np.zeros(nlocations), np.ones(size)]
            result = minimize(evaluate, z0, jac=True, method="SLSQP", bounds=list(zip(lower, upper)),
                              constraints=[{"type": "eq", "fun": lambda z: z[nlocations:].sum()-1.,
                                            "jac": lambda z: equality_jac}],
                              callback=iteration_callback("joint"),
                              options={"maxiter": max_iterations, "ftol": tolerance})
            solver_message = str(result.message)
            status = "converged" if result.success else ("iteration_budget_exhausted" if result.status == 9 else "solver_stopped")
        elif chosen == "probabilities":
            result = probability_step(z0, max_iterations)
            solver_message = str(result.message)
            status = "converged" if result.success else ("iteration_budget_exhausted" if result.status == 9 else "solver_stopped")
        else:
            span = bounds[:, 1]-bounds[:, 0]
            if not np.isfinite(span).all():
                raise ValueError("alternating location scaling requires finite support-bound widths")
            unit_bounds = [(0., 1.)]*nlocations
            status = "iteration_budget_exhausted"
            # Bound each block so one subproblem cannot consume all the work.
            # The budget counts the sum of inner solver iterations, not rounds.
            while iterations < max_iterations:
                if best_gradient is not None and _stationarity(best, best_gradient, d, bounds, True) <= gradient_tolerance:
                    status, solver_message = "converged", "Projected stationarity tolerance reached"
                    break
                before_loss, before_iterations = best_loss, iterations
                support, p = obj.unpack(best.copy())
                def location_fun(unit):
                    x = np.clip(bounds[:, 0] + unit.reshape(size, d)*span, bounds[:, 0], bounds[:, 1])
                    value, gradient = evaluate(np.r_[x.ravel(), p])
                    with np.errstate(over="ignore", invalid="ignore"):
                        scaled_gradient = (gradient[:nlocations].reshape(size, d)*span).ravel()
                    if not np.isfinite(scaled_gradient).all():
                        raise _StopOptimization("nonfinite_objective")
                    return value, scaled_gradient
                result = minimize(location_fun, ((support-bounds[:, 0])/span).ravel(), jac=True,
                                  method="L-BFGS-B", bounds=unit_bounds,
                                  callback=iteration_callback("locations"),
                                  options={"maxiter": min(20, max_iterations-iterations),
                                           "ftol": tolerance, "gtol": gradient_tolerance, "maxcor": 10})
                solver_message = "Locations: " + str(result.message)
                if iterations < max_iterations:
                    result = probability_step(best.copy(), min(20, max_iterations-iterations))
                    solver_message += "; probabilities: " + str(result.message)
                rounds += 1
                # Re-evaluate both gradients together after probability updates;
                # cached probability gradients alone cannot certify stationarity.
                evaluate(best.copy())
                if _stationarity(best, best_gradient, d, bounds, True) <= gradient_tolerance:
                    status, solver_message = "converged", "Projected stationarity tolerance reached"
                    break
                if iterations == before_iterations or best_loss >= before_loss:
                    status = "solver_stopped"
                    solver_message += "; no further feasible decrease (stationarity not reached)"
                    break
    except _StopOptimization as stop:
        status = str(stop)
    if best is None:
        raise RuntimeError(f"SROM optimization stopped without a feasible finite fit: {status}")
    support, probabilities = obj.unpack(best)
    if (chosen == "probabilities" and probability_solver == "spg" and status == "converged"
            and _stationarity(best, best_gradient, d, bounds, False) > gradient_tolerance):
        status = "solver_stopped"
        solver_message += "; best feasible candidate has not reached stationarity"
    probability_label = "SLSQP" if probability_solver == "slsqp" else "SPG"
    diagnostics = {
        "status": status, "converged": status == "converged", "solver_message": solver_message,
        "objective": best_loss, "initial_objective": initial_loss,
        "evaluations": evaluations, "iterations": iterations,
        "full_evaluations": full_evaluations, "probability_evaluations": probability_evaluations,
        "location_iterations": location_iterations, "probability_iterations": probability_iterations,
        "alternating_rounds": rounds,
        "projected_gradient_norm": (_stationarity(best, best_gradient, d, bounds, optimize_locations)
                                    if best_gradient is not None else None),
        "seed": seed, "starts": 1,
        "method": {"slsqp": "SLSQP", "probabilities": probability_label+"-probabilities",
                   "alternating": "alternating-L-BFGS-B/"+probability_label}[chosen],
        "requested_method": method, "optimize_locations": bool(optimize_locations),
        "probability_method": None if chosen == "slsqp" else probability_solver,
        "requested_probability_method": probability_method,
        "probability_solver_workspace_bytes_estimate": 0 if chosen == "slsqp" else probability_bytes,
        "probability_slsqp_workspace_bytes_estimate": probability_slsqp_bytes,
        "objective_backend": selected_objective_backend, "probability_objective_backend": "numpy",
        "requested_objective_backend": objective_backend,
        "objective_backend_selection_reason": objective_selection_reason,
        "objective_backend_fallback": objective_backend_fallback,
        "objective_first_evaluation_seconds": objective_first_evaluation_seconds,
        "solver_workspace_bytes_estimate": workspace_bytes,
        "joint_slsqp_workspace_bytes_estimate": joint_bytes,
        "location_coordinates": "unit_box" if chosen == "alternating" else "physical",
        "smoothing_widths": widths.tolist(), "support_bounds": bounds.tolist(),
        "cdf_grids": grid.tolist(), "quantile_bounds": [qlo, qhi],
        "moment_orders": list(orders), "objective_weights": weights.tolist(),
        "statistic_scales": {k: v.tolist() for k, v in obj.scales.items()},
        "smooth_residuals": obj.residual_summary(best),
        "discrete_residuals": obj.residual_summary(best, discrete=True),
        "positive_weight_count": int(np.count_nonzero(probabilities > 0)),
        "duplicate_location_count": int(size-len(np.unique(support, axis=0))),
        "budgets": {"max_iterations": max_iterations, "max_evaluations": max_evaluations,
                    "max_seconds": max_seconds, "tolerance": tolerance,
                    "max_solver_bytes": max_solver_bytes, "gradient_tolerance": gradient_tolerance},
    }
    diagnostics["elapsed_seconds"] = perf_counter() - started
    return InputSROM(support, probabilities, diagnostics)
