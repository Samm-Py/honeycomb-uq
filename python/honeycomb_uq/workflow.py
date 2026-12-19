"""The SROM-TSE workflow: from an input distribution, a target and the cost of a TSE of each order, to a surrogate
with its own error estimate, choosing the anchors, the order and the number of cells along the way.

The model is reached only through `jets` and `values` (see `Problem`). The steps, with their names in the code:

1. First step, the go/no-go (called the pilot in the paper): the TSE at the mean to order P and K0 - 1 runs at
   K0 = max(16, 2m + 1) coverage anchors (power q = 4, one at the mean, whose value the TSE gives; m the cells'
   dimension, the rank for reduced cells, so the cross-check always has its 2m neighbours). The anchor estimate e_p
   (RMS), sigma_hat from the anchors' values weighted by their cells, and the term sizes (RMS of each homogeneous term)
   relative to sigma_hat. The order p* of least e_p is chosen, and the expansion is accepted (a go) if e_{p*} and the
   term-size estimate (the larger of the next two terms, the last two at the top; a zero estimate is never small) are
   both within eps. A go delivers the expansion shifted in each cell by its miss at the anchor, reported with the
   larger of the two estimates.
2. Rule: K(p) = max(1, (e_p/eps)^(d_eff/(p+1))) from the anchor estimate alone, the order of least
   N(p) = (max(K, K0) - K0) c(p) + (K0 - 1) (c(p) - c(0)), ties to the lower.
3. Build: the cap alpha = min(1e-4, (eps/4)^2) for laws with unbounded coordinates; coverage anchors with
   q = max(2, p+1), nested on every earlier anchor (the first build on the K0 go/no-go anchors, the mean anchor
   keeping its TSE). Reduced cells (rank given): local PCA per cell (variance fraction 0.999, capped at the rank), the
   law's leading directions for cells too far out to sample; kept anchors keep their directions. The expansion at the
   mean keeps all `rank` of the law's leading directions: cells cut the dominant directions, so each needs more
   directions than the whole law (the variance fraction at the mean kept 3 on a 120-input model whose cells keep 4).
4. Checks: the cross-check (at the 2m nearest anchors, m the dimension or, with stencil "rank", the cell's rank)
   scored where the surrogate is evaluated (inside the cap, and clamped beyond it); the floor estimate beyond the cap;
   accept if sqrt(e^2 + F^2) <= eps, e the in-cap estimate: the cross-check, or (variant `in_cap`) the larger of it
   and a term estimate of the built cells.
5. Rebuild: otherwise the larger part decides; the floor is reported, or K' = K (e/eps)^(d_eff/(p+1)) is asked for
   and the requested anchors are added in whole batches of B, at least one. Budget: if K' exceeds it, the error the
   budget buys is predicted, e (K/budget)^((p+1)/d_eff), the budget is filled, the checks run, and the surrogate is
   delivered with its checked estimate and the K' that eps would need.
6. Order (variant, order_rule "adaptive"): at a rebuild, lowering the order (truncation, free), staying, and raising
   it by one are compared, each with the cells it needs (the order-(p+1) error predicted as e_p^2/e_{p-1} from the
   cross-check at p and p-1), and the cheapest is taken; raising costs c(p+1) - c(p) per anchor with a derivative tool
   that can resume at a point (`resumable`), c(p+1) with one that must start over. Anchors keep their highest
   coefficients, so lowering and raising back costs nothing.
7. Reduction floor (reduced cells; off by default): the error no cell or order can remove, F_red, measured with the
   first step's runs, relative to sigma_hat. With `floor_tse`, from TSEs of order `floor_order` along discarded
   directions at each first-step node (the paper's setting: four directions per node, order 4); with `floor_check`
   (variant), from pairs of runs at draws x of the law and at their projections onto its leading directions,
   F_red = RMS(f(x) - f(x_proj))/sigma_hat. It joins every estimate, (e^2 + F_cap^2 + F_red^2)^(1/2), and when it
   alone reaches eps the floor is reported at once.
8. TSE pilot (variant, first_step "pilot"): in place of steps 1-2, K0 coverage anchors placed as the go/no-go's (one
   at the mean), each with a TSE of order q (P by default), K0 = 2m + 1 by default (m the dimension or the rank: the
   cross-check's 2m neighbours and the cell). The checks of step 4 at every order up to q, by truncation, decide: the
   pilot is accepted at the lowest order within eps; otherwise the order of least new runs (K(p) - K0) c(p),
   K(p) = K0 (e_p/eps)^(d_eff/(p+1)) as in step 5, ties to the lower, and the rebuilds of step 5 nest on the pilot's
   anchors, which keep their order-q TSEs. With `min_accept` above K0 the pilot is never accepted itself: the first
   rebuild comes first.

9. Failed runs: a run fails when the model raises or returns a non-finite value or derivative (a batch that raises is
   retried point by point, so one failure does not sink the others). A failed run at the mean stops the workflow: the
   first step expands about it. A failed node of the first step, a failed new anchor, or a failed raise of a kept
   anchor's order drops that anchor: its neighbours' cells take over its inputs, the cells' probabilities are
   recounted on draws of the law, and the cross-check runs on the anchors that remain. A failed TSE step of the
   reduction floor (step 7) is dropped too: its node's other steps share the node's weight in the floor and in
   sigma_hat. A failed run is charged like any other. Failed anchors count against the budget, so a model that keeps
   failing still ends. Reduced cells keep the directions fitted before the runs. No region is blocked: a refinement
   may place anchors near a failed one again. Each build and the first step record their failed points (`failed`,
   only when there are any). Where no run fails, every output is as it would be without this step. When nothing is
   left to drop (every first-step node, or every floor step), the workflow stops. Not covered: the pilot of step 8.
   Two safeguards, so that a programming mistake never passes for a failed simulation: errors that signal one
   (BUG_ERRORS: TypeError, AttributeError, ...) propagate, never dropped; and every drop issues a FailedRunWarning
   naming the point and the error, so it shows in any log.

10. Supplied directions (`directions`, a D x r basis B; any input law): every cell along B. The anchors lie on the plane
   through the mean spanned by B, placed by coverage of the law of the projection (coverage_anchors with cap_in_plane),
   so a cell is its cell in the plane extended unchanged along the discarded directions (a prism), and the cap and the
   clamp act in the plane (its scores; the radius from the chi law of r degrees for Gaussian inputs, from the inputs'
   draws widened along the plane and projected otherwise). The checks measure distances at draws projected onto the
   plane, which is all the surrogate reads (for non-Gaussian inputs they predict at the draws themselves, inside the
   support, and take the slope beyond the cap on the cells' own polynomials, since the cap's edge can leave a bounded
   support); m = r (the first step's 2r + 1 nodes, the cross-check over the 2r nearest anchors); the reduction floor
   from TSEs along discarded directions at the first step's nodes, as for reduced cells (step 7). Anchors on the plane
   give the response frozen there, f(Px), so the floor is RMS(f(x) - f(Px)), which can exceed the best function of the
   plane coordinates (an active subspace's bound): a term that changes the response's average across the discarded
   directions adds to it.

The method never sees the true error: a study may pass `score`, called on every surrogate it builds.
"""
import dataclasses
import warnings
from math import ceil, comb, exp
import numpy as np
from scipy import stats
import honeycomb_uq as ss
from honeycomb_uq.prepared import _clamp
from honeycomb_uq.surrogate import lookup_weights

CHECK_K = 16                                    # the go/no-go's fewest anchors (`nodes`)
TAIL = 2000


@dataclasses.dataclass
class Problem:
    """What a user supplies: the model and input law, the target, the jet costs c(p) in runs (timed, or coefficient
    counts) for p = 0..P, the batch size B and the budget in cells; for many inputs, the rank of reduced cells."""
    model: object
    law: object
    eps: float
    costs: list
    d_eff: float
    P: int
    B: int = 1
    budget: int = 128
    rank: int | None = None
    stencil: str = "dimension"
    in_cap: str | None = None                  # None: the cross-check; "terms_last" or "terms_next": the term check
    seed: int = 0
    order_rule: str = "fixed"                  # or "adaptive": the order may change at rebuilds
    resumable: bool = True                     # the derivative tool resumes at a point (residual method, tapes)
    ask: str = "combined"                      # rebuilds aim at the share of eps the floor leaves (adopted
                                               # the default); "in-cap": at eps
    floor_check: int = 0                       # reduced cells: pairs of runs measuring the reduction floor (0: off)
    floor_tse: int = 0                         # reduced cells: discarded directions per pilot node whose TSEs
                                               # measure the floor instead of the pairs (0: off; 2026-11-01)
    floor_order: int = 4                       # the order q of those TSEs
    first_step: str = "go/no-go"               # or "pilot" (step 8)
    pilot_order: int | None = None             # the pilot's TSE order q (None: P)
    pilot_K: int | None = None                 # the pilot's anchors K0 (None: 2m + 1)
    min_accept: int = 0                        # the pilot may be accepted at K0 only if K0 >= min_accept (cells)
    directions: object = None                  # supplied directions B (D x r): every cell along them (step 10)


def metric(law):
    """The standardized cell metric W (diagonal)."""
    weights = lookup_weights("standardized", law, law.dimension)[0]
    return np.ones(law.dimension) if weights is None else np.asarray(weights, dtype=float)


def supplied(problem):
    """The supplied directions B (D x r, physical units), or None."""
    return None if problem.directions is None else np.asarray(problem.directions, dtype=float)


def cells_dimension(problem):
    """m, the cells' dimension: the input's, the rank of reduced cells, or the number of supplied directions."""
    if problem.directions is not None:
        return supplied(problem).shape[1]
    return problem.law.dimension if problem.rank is None else problem.rank


def plane(problem):
    """The plane through the mean along the supplied directions (step 10), or None."""
    from .anchors import _Plane
    return None if problem.directions is None else _Plane(problem.law, supplied(problem), metric(problem.law))


def along(problem):
    """Anchor placement along the supplied directions, with the cap in their plane (step 10); {} otherwise."""
    return {} if problem.directions is None else {"directions": supplied(problem), "cap_in_plane": True}


def project(problem, x):
    """Draws projected onto the plane of the supplied directions (what the surrogate reads); x itself otherwise."""
    geometry = plane(problem)
    return x if geometry is None else geometry.embed(geometry.scores(x))


def law_draws(law, n, seed):
    """Draws to average over: an Empirical law's own points, all of them (exact averages), or n draws of
    any other law."""
    points = getattr(law, "points", None)
    return np.asarray(points) if points is not None else law.sample(n, seed)


def values(model, x):
    """Model values; order-0 jets where a model has no values method."""
    return model.values(x) if hasattr(model, "values") else model.jets(x, 0)[:, 0]


def coefficient_costs(d, P, rank=None):
    """c(p) = the number of Taylor coefficients, for a model where nothing meaningful can be timed."""
    m = d if rank is None else rank
    return [comb(m+p, p) for p in range(P+1)]


MEASURED_SLOPE = 85.1   # runs per Taylor coefficient: the fit of the paper's cost study


def measured_costs(d, P, rank=None):
    """c(p) = 1 + (N - 1)/85.1, N the number of Taylor coefficients: the paper's cost, measured for the residual method
    on the GPU (held-out ranks 5-9 within 6%)."""
    m = d if rank is None else rank
    return [1+(comb(m+p, p)-1)/MEASURED_SLOPE for p in range(P+1)]


def timed_costs(model, points, P, repeats=5):
    """c(p) for p = 0..P timed on `model` itself: the best of `repeats` timings of its TSEs of order p at `points`
    (n by d), over the same for plain runs (`values` where the model has it, else order-0 TSEs), so c(0) = 1. Give
    enough points that one call takes well over a millisecond, at inputs typical of the study."""
    from time import perf_counter
    x = np.ascontiguousarray(points, dtype=float)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("points must have shape (n, d), n >= 1")
    if int(repeats) < 1:
        raise ValueError("repeats must be at least 1")

    def best(call):
        times = []
        for _ in range(int(repeats)):
            start = perf_counter()
            call()
            times.append(perf_counter()-start)
        return min(times)
    plain = best(lambda: values(model, x))
    return [1.0]+[best(lambda p=p: model.jets(x, p))/plain for p in range(1, int(P)+1)]


def nodes(problem):
    """The go/no-go's anchors, K0 = max(16, 2m + 1), m the cells' dimension (the rank for reduced cells)."""
    return max(CHECK_K, 2*cells_dimension(problem)+1)


def runs(costs, p, K, resumable=True, K0=CHECK_K):
    """N(p, K) of the rule (step 2): new anchors pay a full jet; the K0 - 1 kept go/no-go anchors pay only their derivatives
    with a tool that can resume at a point, and a full jet with one that must start over."""
    kept = costs[p]-costs[0] if resumable else costs[p]
    return (max(K, K0)-K0)*costs[p]+(K0-1)*kept


def cap_for(eps, law):
    """The cap the rule sets for this target, or None for a law bounded in every coordinate."""
    return min(1e-4, (eps/4)**2) if np.asarray(law.unbounded).any() else None


def _cap(law, alpha):
    """The cap's normal-score radius and the mask of the coordinates it covers, the unbounded ones: the surrogate's
    own cap (anchors._cap_geometry), which it clamps beyond. (Until 2026-12-11 the draws below took a ball over all d
    scores, chi(d), which differs where bounded coordinates sit beside unbounded ones.)"""
    from .anchors import _cap_geometry
    _, radius, capped = _cap_geometry(law, alpha)
    return radius, capped


def tail_draws(law, alpha, n, seed, plane=None):
    """Draws of the law conditioned beyond the cap: the capped coordinates' normal scores of radius beyond the cap's
    (from the tail of the chi law of as many degrees as capped coordinates), in uniformly random directions; the
    other coordinates from their own law. With supplied directions (`plane`), points of the plane beyond its cap
    (its own scores, the chi law of r degrees): the surrogate reads nothing else; for non-Gaussian inputs, inputs
    whose projections lie beyond it (anchors._Plane.tail)."""
    if plane is not None and not plane.gaussian:
        return plane.tail(alpha, n, seed)
    rng = np.random.default_rng(seed)
    if plane is not None:
        r = plane.rank
        radius = stats.chi(r).isf(alpha*rng.uniform(size=n))
        z = rng.standard_normal((n, r))
        return plane.embed(z*(radius/np.linalg.norm(z, axis=1))[:, None])
    d = law.dimension
    _, capped = _cap(law, alpha)
    radius = stats.chi(int(capped.sum())).isf(alpha*rng.uniform(size=n))
    z = rng.standard_normal((n, d))
    s = np.ascontiguousarray(z[:, capped])     # C order: row sums in the same order as on z itself
    z[:, capped] = s*(radius/np.linalg.norm(s, axis=1))[:, None]
    return law.from_normal_scores(z)


def importance_draws(law, alpha, n, seed, plane=None):
    """Draws reaching the cap's edge, weights (summing to one) that restore the law, and which lie inside the cap;
    plain draws when the law has no cap. The capped coordinates' normal scores are widened until they reach the edge
    (std r_cap/(sqrt(m)+2), m the capped coordinates, at least 1, halved toward 1 while the effective sample size is
    below a fifth of the draws); the other coordinates are drawn from their own law."""
    if alpha is None:
        x = law_draws(law, n, seed)
        return x, np.full(len(x), 1./len(x)), np.ones(len(x), bool)
    if plane is not None:                       # supplied directions: the same, in the plane's own scores
        return _plane_importance_draws(plane, alpha, n, seed)
    d = law.dimension
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, d))
    radius, capped = _cap(law, alpha)
    width = max(1., radius/(np.sqrt(int(capped.sum()))+2))
    while True:
        z = u.copy()
        z[:, capped] = width*u[:, capped]
        s = np.ascontiguousarray(z[:, capped])
        logw = np.sum(np.log(width)-s**2/2+s**2/(2*width**2), axis=1)
        wts = np.exp(logw-logw.max())
        wts /= wts.sum()
        if 1/np.sum(wts**2) >= n/5 or width < 1.01:
            x = law.from_normal_scores(z)
            return x, wts, np.linalg.norm(law.normal_scores(x, capped), axis=1) <= radius
        width = 1+(width-1)/2


def _plane_importance_draws(plane, alpha, n, seed):
    """importance_draws in the plane of supplied directions: its r scores widened until they reach the plane's cap
    (radius from the chi law of r degrees), weighted back to its law, embedded on the plane; for other laws, the
    inputs' normal scores widened along the plane (anchors._Plane.importance)."""
    if not plane.gaussian:
        return plane.importance(alpha, n, seed)
    r = plane.rank
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, r))
    radius = float(stats.chi(r).isf(alpha))
    width = max(1., radius/(np.sqrt(r)+2))
    while True:
        z = width*u
        logw = np.sum(np.log(width)-z**2/2+z**2/(2*width**2), axis=1)
        wts = np.exp(logw-logw.max())
        wts /= wts.sum()
        if 1/np.sum(wts**2) >= n/5 or width < 1.01:
            return plane.embed(z), wts, np.linalg.norm(z, axis=1) <= radius
        width = 1+(width-1)/2


def gradient(surrogate, x, lower, upper, h=1e-6, own=None):
    """Central differences of the surrogate's polynomials at x (not clamped: x lies on the cap); one-sided ones where
    a step would leave the support (bounds per coordinate; the upper side added 2026-10-25 for the fin's Case 2, whose
    bounded marginals sit beside unbounded ones: unchanged wherever every upper bound is infinite).

    With `own(k, z)`, cell k's polynomial at the points z, a difference whose step lands in another cell than x is
    taken on x's own cell polynomial (2026-12-11): the surrogate jumps across a cell boundary, and such a difference
    was the jump over the step, up to 1e4 times the gradient. Every other difference is unchanged."""
    g = np.empty_like(x)
    at = surrogate.predict(x)
    home = None if own is None else surrogate.predict(x, return_cells=True)[1].astype(np.int64)
    for i in range(x.shape[1]):
        step = np.zeros(x.shape[1])
        step[i] = h*max(1., float(np.abs(x[:, i]).max()))
        ahead_ok = x[:, i]+step[i] < upper[i]
        back = x[:, i]-step[i] > lower[i]
        if ahead_ok.all():
            ahead = surrogate.predict(x+step)
        else:
            ahead = np.full(len(x), np.nan)
            ahead[ahead_ok] = surrogate.predict(x[ahead_ok]+step)
        g[:, i] = (ahead-at)/step[i]
        if back.any():
            g[back, i] = (ahead[back]-surrogate.predict(x[back]-step))/(2*step[i])
        only_back = back & ~ahead_ok
        if only_back.any():
            g[only_back, i] = (at[only_back]-surrogate.predict(x[only_back]-step))/step[i]
        g[~back & ~ahead_ok, i] = 0.
        if own is None:
            continue
        crossed = np.zeros(len(x), bool)
        if ahead_ok.any():
            crossed[ahead_ok] |= surrogate.predict(x[ahead_ok]+step, return_cells=True)[1].astype(np.int64) != \
                home[ahead_ok]
        if back.any():
            crossed[back] |= surrogate.predict(x[back]-step, return_cells=True)[1].astype(np.int64) != home[back]
        for j in np.flatnonzero(crossed):                   # the same difference, on x's own cell polynomial
            k, z = home[j], x[j:j+1]
            if ahead_ok[j] and back[j]:
                g[j, i] = float(own(k, z+step)[0]-own(k, z-step)[0])/(2*step[i])
            elif ahead_ok[j]:
                g[j, i] = float(own(k, z+step)[0]-own(k, z)[0])/step[i]
            else:
                g[j, i] = float(own(k, z)[0]-own(k, z-step)[0])/step[i]
    return g


def nearest(x, anchors, w):
    """Voronoi cells in the cell metric, without a (points, anchors, dimension) array."""
    xw, aw = x*w, anchors*w
    return np.argmin(-2*xw @ aw.T+np.sum(aw**2, axis=1)[None, :], axis=1)


def terms(row, anchor, basis, w, order, y, chunk=4000):
    """The homogeneous terms H_j(y), j = 0..order, of a cell's Taylor polynomial: full (basis None) or along the
    columns of `basis`, where y is projected as the surrogate does (the directional TSE), t = (W B)^+ W (y - a)."""
    m = len(w) if basis is None else basis.shape[1]
    alphas = ss.multi_indices(m, order)
    degrees = alphas.sum(1)
    project = None if basis is None else np.linalg.pinv(basis*w[:, None]).T
    out = np.zeros((len(y), order+1))
    for start in range(0, len(y), chunk):
        t = y[start:start+chunk]-anchor
        if project is not None:
            t = (t*w) @ project
        monomials = np.prod(t[:, None, :]**alphas[None, :, :], axis=2)
        for j in range(order+1):
            out[start:start+chunk, j] = monomials[:, degrees == j] @ row[:len(alphas)][degrees == j]
    return out


def truncate(row, basis, d, order):
    """The order-p part of a jet row: multi-indices are graded, so it is a prefix."""
    m = d if basis is None else basis.shape[1]
    return np.asarray(row)[:comb(m+order, order)]


def leading_directions(law, rank, w, n=20000):
    """The law's leading directions in the cell metric (physical coordinates), for cells too far out to sample."""
    cov = np.asarray(law.covariance) if hasattr(law, "covariance") else np.cov(law.sample(n, 5).T)
    _, vectors = np.linalg.eigh(cov*np.outer(w, w))
    return vectors[:, ::-1][:, :rank]/w[:, None]


def local_pca(inp, law, rank, w, seed, fraction=0.999):
    """Per-anchor bases (physical coordinates) and the selection's per-cell statuses (`fraction` 1: always `rank`)."""
    selection = ss.LocalPCA(variance_fraction=fraction, max_directions=rank, geometry_samples=8192,
                            max_geometry_samples=2**19, seed=seed,
                            fallback_directions=leading_directions(law, rank, w)).select(inp, law)
    return [np.asarray(b) for b in selection.bases], [c["status"] for c in selection.diagnostics["cells"]]


def jets(model, anchors, bases, order):
    """Jet rows at the anchors: full jets, or directional ones (ragged over ranks, one request per rank)."""
    if bases is None:
        return list(model.jets(anchors, order))
    rows = [None]*len(anchors)
    for r in sorted({b.shape[1] for b in bases}):
        idx = [k for k, b in enumerate(bases) if b.shape[1] == r]
        out = model.directional_jets(anchors[idx], np.stack([bases[k] for k in idx]), order)
        for k, row in zip(idx, out):
            rows[k] = np.asarray(row)
    return rows


def usable(output):
    """A run's output is usable: every value and derivative finite (step 9)."""
    try:
        return bool(np.all(np.isfinite(np.asarray(output, dtype=float))))
    except (TypeError, ValueError):
        return False


BUG_ERRORS = (TypeError, AttributeError, NameError, IndexError, KeyError, NotImplementedError, AssertionError)


class FailedRunWarning(RuntimeWarning):
    """Step 9: a run failed and was dropped (the point and the error in the message)."""


def dropped(kind, x, reason):
    """Step 9: say that a failed run was dropped, so it shows in any log."""
    warnings.warn(f"a failed run ({kind}) at x = {np.round(np.asarray(x, dtype=float), 6).tolist()} was dropped: "
                  f"{reason}", FailedRunWarning, stacklevel=3)


def attempt(call, n):
    """Step 9: `call(idx)` runs the model at the points `idx` (indices into n) and returns one output per point. The
    batch is tried whole; if it raises, each point is tried alone. Returns the outputs, None where a run failed
    (raised, or returned a non-finite value or derivative), and each failure's reason. Errors in BUG_ERRORS are a
    programming mistake, not a failed simulation: they propagate."""
    if n == 0:
        return [], []
    try:
        outputs, reasons = list(call(list(range(n)))), [None]*n
    except BUG_ERRORS:
        raise
    except Exception:                               # one bad point must not sink the batch: try them one by one
        outputs, reasons = [], []
        for k in range(n):
            try:
                outputs.append(call([k])[0])
                reasons.append(None)
            except BUG_ERRORS:
                raise
            except Exception as error:
                outputs.append(None)
                reasons.append(f"{type(error).__name__}: {error}")
    for k, out in enumerate(outputs):
        if out is not None and not usable(out):
            outputs[k], reasons[k] = None, "non-finite output"
    return outputs, reasons


def recount(inp, anchors, law, w, seed, x=None):
    """The InputSROM on the anchors that remain after a drop (step 9): their cells' shares of draws of the law (`x`,
    or 50,000 fresh ones)."""
    x = law_draws(law, 50_000, 900+seed) if x is None else x
    share = np.bincount(nearest(x, anchors, w), minlength=len(anchors))/len(x)
    return dataclasses.replace(inp, support=np.asarray(anchors), probabilities=share)


def surrogate(inp, rows, bases, order, law, cap=True):
    """SROM-TSE from jet rows (truncated to `order`), clamped beyond the cap unless cap=False."""
    inp = inp if cap else dataclasses.replace(inp, diagnostics={**(inp.diagnostics or {}), "cap": None})
    d = law.dimension
    rows = [truncate(r, None if bases is None else bases[k], d, order) for k, r in enumerate(rows)]
    return ss.SROM.from_jets(inp, rows, order=order, directions=bases, distribution=law)


def term_estimate(sizes, p, P):
    """The go/no-go's term-size estimate of the error of order p: the larger of the next two terms, the last two
    standing in at the top."""
    return max(sizes[p+1], sizes[p+2]) if p+2 <= P else max(sizes[P-1], sizes[P])


def reduction_floor(model, law, mu, basis, w, pairs, seed):
    """RMS of f(x) - f(x_proj) at `pairs` draws x of the law, x_proj the point a polynomial along `basis` at mu sees
    (the directional TSE's projection): 2 `pairs` runs, no derivatives. The anchors cannot stand in: an anchor
    is near its cell's mean, which averages the discarded directions away."""
    x = law.sample(pairs, seed)
    t = ((x-mu)*w) @ np.linalg.pinv(basis*w[:, None]).T
    return float(np.sqrt(np.mean((values(model, x)-values(model, mu+t @ basis.T))**2)))


def reduction_floor_tse(model, law, mu, basis, w, nodes, probabilities, per, q, seed, steps=False):
    """F_red from TSEs along discarded directions (step 7):
    a draw's difference f(x) - f(Px) is a change along its discarded part v = x - Px alone, so at each node y_k
    (already run) `per` discarded parts v of independent draws give D = sum_j c_j |v|^j, c_j the order-`q` TSE along
    v / |v|; F_red = (sum_k w_k mean D^2)^(1/2), w_k the cells' probabilities. q coefficients per step, no runs, and
    the cost does not grow with the number of discarded directions (each v is one draw of all of them). Exact in
    expectation when v is independent of the kept coordinates (Gaussian laws along their leading directions) and the
    series converges over the step. When it does not, the estimate can miss either way: too high when the response
    ripples along long steps (a weak but oscillating dependence on wide discarded directions), too low when the
    sideways change keeps accelerating (all terms of one sign). The RMS of the last term over F_red is returned beside
    it and flags both. With `steps`, also each step's change D and weight (for a spread from the steps' ends)."""
    Pi = basis @ np.linalg.pinv(basis*w[:, None])*w[None, :]
    draws = law.sample(len(nodes)*per, seed)
    v = (draws-mu) @ (np.eye(law.dimension)-Pi).T
    length = np.linalg.norm(v, axis=1)
    unit = v/np.maximum(length, 1e-300)[:, None]
    at = np.repeat(nodes, per, axis=0)
    got, why = attempt(lambda idx: jets(model, at[idx], [unit[i][:, None] for i in idx], q), len(at))
    ok = np.array([g is not None for g in got])
    for i in np.flatnonzero(~ok):
        dropped("reduction floor step", at[i], why[i])
    if not ok.any():
        raise RuntimeError(f"every TSE step of the reduction floor failed: the floor cannot be estimated (the steps "
                           f"are TSEs of order {q}; a tool that stops below it needs a lower floor_order)")
    rows = np.full((len(at), q+1), np.nan)
    for i, g in enumerate(got):
        if g is not None:
            rows[i] = g
    terms = rows[:, 1:q+1]*length[:, None]**np.arange(1, q+1)
    wts = np.repeat(np.asarray(probabilities, dtype=float), per)/per
    if not ok.all():                            # step 9: drop the failed steps; their node's others carry its weight
        terms, wts = np.where(ok[:, None], terms, 0.), step_weights(probabilities, per, ok)
    floor = float(np.sqrt(wts @ terms.sum(axis=1)**2))
    last = float(np.sqrt(wts @ terms[:, -1]**2)/max(floor, 1e-300))
    change = terms.sum(axis=1)
    change[~ok] = np.nan                                                # a failed step has no change
    return (floor, last, change, wts) if steps else (floor, last)


def step_weights(weights, per, ok):
    """Step 9: the weight of each step that did not fail, `per` steps a node, the node's weight shared by its steps that
    remain; nodes whose every step failed leave theirs to the others (renormalized)."""
    node = np.repeat(np.arange(len(weights)), per)
    count = np.bincount(node[ok], minlength=len(weights))
    wts = np.where(ok, np.asarray(weights, dtype=float)[node]/np.maximum(count[node], 1), 0.)
    return wts/wts.sum()


def floor_runs(problem, K0):
    """What the reduction floor costs in runs: 2 per pair, or per TSE step its q coefficients at the cells' cost per
    first-order coefficient, (c(1) - c(0))/r, plus a run where the tool must start over."""
    if problem.rank is None and problem.directions is None:
        return 0.
    if problem.floor_tse:
        c = problem.costs
        step = problem.floor_order*(c[1]-c[0])/cells_dimension(problem)+(0. if problem.resumable else c[0])
        return K0*problem.floor_tse*step
    return 2.*problem.floor_check


def reduction_floors(problem, model, law, w, nodes, probabilities, sigma_hat, values, share):
    """The reduction floor (relative to sigma_hat), for the TSE estimator its last-term share (None otherwise), and
    sigma_hat itself: with the TSE estimator, from the node values and the values the TSEs predict at the steps'
    ends, f(y_k) + D_k, weighted by the nodes' shares (nodes near the kept directions miss the
    response's spread across them); unchanged otherwise. 0 when off."""
    if (problem.rank is None and problem.directions is None) or not (problem.floor_check or problem.floor_tse):
        return 0., None, sigma_hat
    if problem.floor_check and problem.floor_tse:
        raise ValueError("measure the reduction floor with the pairs or the TSEs, not both")
    mu = np.asarray(law.raw_moments([1]))[:, 0]
    basis = supplied(problem) if problem.directions is not None else \
        local_pca(ss.InputSROM(mu[None, :], [1.]), law, problem.rank, w, 100+problem.seed, fraction=1.)[0][0]
    if problem.floor_check:
        return reduction_floor(model, law, mu, basis, w, problem.floor_check, 500+problem.seed)/sigma_hat, None, \
            sigma_hat
    per = problem.floor_tse
    floor, last, change, _ = reduction_floor_tse(model, law, mu, basis, w, nodes, probabilities, per,
                                                 problem.floor_order, 500+problem.seed, steps=True)
    tips, wts = np.repeat(np.asarray(values, dtype=float), per)+change, np.repeat(np.asarray(share), per)/per
    ok = np.isfinite(change)
    if not ok.all():                                                    # step 9: failed steps left out
        tips, wts = np.where(ok, tips, 0.), step_weights(share, per, ok)
    sigma = float(np.sqrt(wts @ (tips-wts @ tips)**2))
    return floor/sigma, last, sigma


def go_no_go(problem, x):
    """The anchor estimate and the term sizes for the expansion about the fixed anchor (full, or along the law's leading
    directions for reduced cells), and the decision. `x`: plain draws of the law for the cell moments. The fixed
    anchor, which coverage_anchors places first, is the mean, or for an Empirical law the data point nearest it;
    the expansion is taken there, so the cell it serves is the cell it centres."""
    model, law, P, K0 = problem.model, problem.law, problem.P, nodes(problem)
    w = metric(law)
    inp = ss.coverage_anchors(law, K0, seed=problem.seed, locality_warning=None, **along(problem))
    anchors = np.asarray(inp.support)
    k_mean = 0                                                          # the fixed anchor comes first
    centre = anchors[k_mean].copy()                                     # the expansion point
    if getattr(law, "points", None) is None:
        assert np.array_equal(centre, np.asarray(law.raw_moments([1]))[:, 0]), \
            "the fixed anchor of a law without points is its mean"
    basis = supplied(problem)
    if problem.rank is not None:
        basis = local_pca(ss.InputSROM(centre[None, :], [1.]), law, problem.rank, w, 100+problem.seed,
                          fraction=1.)[0][0]
    try:
        jet = jets(model, centre[None, :], None if basis is None else [basis], P)[0]
    except BUG_ERRORS:
        raise
    except Exception as error:
        raise RuntimeError(f"the run at the expansion point (the input mean, or for data the point nearest it) "
                           f"failed ({type(error).__name__}: {error}); the pilot expands the model there, so the "
                           "workflow cannot go on") from error
    if not usable(jet):
        raise RuntimeError("the run at the expansion point (the input mean, or for data the point nearest it) "
                           "returned non-finite values or derivatives; the pilot expands the model there, so the "
                           "workflow cannot go on")
    others = np.arange(K0) != k_mean
    rest = np.flatnonzero(others)
    got, why = attempt(lambda idx: values(model, anchors[rest[idx]]), len(rest))     # K0 - 1 runs
    vals = np.empty(K0)
    for k, v in zip(rest, got):
        vals[k] = np.nan if v is None else v
    vals[k_mean] = jet[0]
    failed = [{"x": anchors[k].tolist(), "reason": r} for k, v, r in zip(rest, got, why) if v is None]
    for f in failed:
        dropped("pilot node", f["x"], f["reason"])
    attempted = K0
    if failed:                                                          # step 9: drop the failed nodes
        keep = np.flatnonzero(np.isfinite(vals))
        anchors, vals, k_mean = anchors[keep], vals[keep], int(np.flatnonzero(keep == k_mean)[0])
        inp = recount(inp, anchors, law, w, problem.seed, x)
        K0 = len(anchors)
        others = np.arange(K0) != k_mean
    at = np.abs(np.cumsum(terms(jet, centre, basis, w, P, anchors), axis=1)-vals[:, None])
    cells = nearest(x, anchors, w)
    share = np.bincount(cells, minlength=K0)/len(x)
    sigma_hat = float(np.sqrt(share @ (vals-share @ vals)**2))
    if not sigma_hat > 0:
        raise ValueError("the go/no-go's cells hold no spread of the response (one cell holds the law): the cells do "
                         "not localize this law; check its locality ratio (anchor_budget) before any run")
    r_x, r_a = np.linalg.norm((x-centre)*w, axis=1), np.linalg.norm((anchors-centre)*w, axis=1)
    use = others & (r_a > 0) & (share > 0)
    e = []
    for p in range(P+1):
        coef = np.zeros(K0)
        coef[use] = at[use, p]/r_a[use]**(p+1)
        coef[k_mean] = share[use] @ coef[use]/share[use].sum()
        moment = np.array([np.mean(r_x[cells == k]**(2*(p+1))) if share[k] > 0 else 0. for k in range(K0)])
        e.append(float(np.sqrt(share @ (coef**2*moment))/sigma_hat))
    H = terms(jet, centre, basis, w, P, x)
    sizes = (np.sqrt(np.mean(H**2, axis=0))/sigma_hat).tolist()
    floor_red, floor_last, sigma = reduction_floors(problem, model, law, w, anchors, inp.probabilities, sigma_hat,
                                                    vals, share)
    if sigma != sigma_hat:                      # the TSE floor's steps widen sigma_hat: the estimates follow it
        e, sizes = [v*sigma_hat/sigma for v in e], [v*sigma_hat/sigma for v in sizes]
    best = int(np.argmin(e))
    term = term_estimate(sizes, best, P)
    out = {"inp": inp, "anchors": anchors, "values": vals, "k_mean": k_mean, "jet": jet, "basis": basis,
           "sigma_hat": sigma, "sigma_hat_nodes": sigma_hat, "e": e, "sizes": sizes, "best": best, "term": term,
           "floor_red": floor_red, "floor_last": floor_last}
    if failed:
        out.update(failed=failed, attempted=attempted)
    return out


def first_runs(problem, first):
    """The first step's runs under this problem's costs: (K0 - 1) c(0) + c(P) for the go/no-go, K0 c(q) for the pilot,
    and the reduction floor (step 7: the pairs, or the TSEs along discarded directions) when it is measured."""
    c = problem.costs
    K0 = first["K0"] if "K0" in first else len(first["anchors"])
    tried = first.get("attempted", K0)                                  # step 9: failed nodes are charged too
    spent = K0*c[first["order"]] if "K0" in first else (tried-1)*c[0]+c[problem.P]
    return float(spent+floor_runs(problem, K0))


def cost_order(problem, K0):
    """The pilot's order before any run (the rate argument with every error
    constant set to one): the order of least c(p) max(K0, eps^(-d_eff/(p+1))), the cells the rate asks for, never
    fewer than the pilot's own; ties to the lower order."""
    return min((problem.costs[p]*max(K0, problem.eps**(-problem.d_eff/(p+1))), p) for p in range(problem.P+1))[1]


def pilot(problem, x):
    """Step 8's pilot, before any target: the anchors and their order-q TSEs (rows kept as a build keeps them, so
    the first build nests on them), sigma_hat from `x` (plain draws of the law) and, for reduced cells, the reduction
    floor (step 7)."""
    model, law = problem.model, problem.law
    w = metric(law)
    m = cells_dimension(problem)
    K0 = problem.pilot_K or 2*m+1
    q = problem.P if problem.pilot_order is None else problem.pilot_order
    inp = ss.coverage_anchors(law, K0, seed=problem.seed, locality_warning=None, **along(problem))
    anchors = np.asarray(inp.support)
    bases = None if problem.rank is None else local_pca(inp, law, problem.rank, w, 100+problem.seed)[0]
    if problem.directions is not None:
        bases = [supplied(problem)]*K0
    rows = jets(model, anchors, bases, q)
    vals = np.array([r[0] for r in rows])
    share = np.bincount(nearest(x, anchors, w), minlength=K0)/len(x)
    sigma_hat = float(np.sqrt(share @ (vals-share @ vals)**2))
    if not sigma_hat > 0:
        raise ValueError("the pilot's cells hold no spread of the response (one cell holds the law): the cells do "
                         "not localize this law; check its locality ratio (anchor_budget) before any run")
    floor_red, floor_last, sigma = reduction_floors(problem, model, law, w, anchors, inp.probabilities, sigma_hat,
                                                    vals, share)
    return {"inp": inp, "anchors": anchors, "rows_full": rows, "row_orders": [q]*K0, "bases": bases, "K0": K0,
            "order": q, "sigma_hat": sigma, "sigma_hat_nodes": sigma_hat, "floor_red": floor_red,
            "floor_last": floor_last}


def pilot_choice(problem, pil, alpha, draws, tail, cache):
    """Step 8's decision for this target: the checks of the pilot at every order up to q (builds at K0 cells nested
    on all of the pilot's anchors: no new runs), the order accepted (the lowest within eps) or chosen, with its state,
    row and the cells the rule asks for (None when accepted)."""
    eps, K0, floor_red = problem.eps, pil["K0"], pil["floor_red"]
    per, options = [], []
    for p in range(pil["order"]+1):
        key = (problem.seed, problem.rank, alpha, ("pilot", K0, pil["order"], p))
        if cache is not None and key in cache:
            state, est = cache[key]
        else:
            state = build(problem, None, p, K0, alpha, pil)
            est = checks(problem, state, draws, tail)
            if cache is not None:
                cache[key] = (state, est)
        e_in = est["check"] if problem.in_cap is None else max(est["check"], est[problem.in_cap])
        floors = float(np.hypot(est["floor"], floor_red))
        row = {"K": K0, "order": p, **est, "floor_red": floor_red, "in_cap": e_in,
               "combined": float(np.hypot(e_in, floors)), "new_runs": 0., "fallback_cells": state["fallback_cells"],
               "angles_deg": state["angles_deg"], "pilot": True}
        wanted = K0*power(e_in/goal(problem, floors), problem.d_eff/(p+1))
        per.append((state, row, wanted, floors))
        options.append(((max(wanted, K0)-K0)*problem.costs[p], p))
    can_accept = K0 >= problem.min_accept
    within = [p for p, (_, row, _, _) in enumerate(per) if can_accept and row["combined"] <= eps]
    p = within[0] if within else min(options)[1]
    state, row, wanted, floors = per[p]
    return p, state, row, None if within else wanted, floors, [r for _, r, _, _ in per]


def power(ratio, exponent):
    """ratio**exponent, capped near the largest float where it would overflow: a law that cannot localize (d_eff of
    order 100) asks for more cells than any budget, and the count must report that rather than raise. Exactly
    ratio**exponent otherwise, so finite counts are unchanged."""
    try:
        return ratio**exponent
    except OverflowError:
        return exp(700.)


def plan(problem, e):
    """The rule (step 2): (order, K(p)) of least N(p), ties to the lower order."""
    K = [max(1., power(e[p]/problem.eps, problem.d_eff/(p+1))) for p in range(problem.P+1)]
    p = min((runs(problem.costs, q, K[q], problem.resumable, nodes(problem)), q) for q in range(problem.P+1))[1]
    return p, K[p]


def build(problem, gng, p, K, alpha, previous):
    """SROM-TSE of order p at K cells, nested on the previous build's anchors (the go/no-go's on the first)."""
    model, law = problem.model, problem.law
    d, w = law.dimension, metric(law)
    fixed = gng["anchors"] if previous is None else previous["anchors"]
    inp = ss.coverage_anchors(law, K, power=float(max(2, p+1)), seed=problem.seed, fixed=fixed, cap=alpha,
                              locality_warning=None, **along(problem))
    anchors = np.asarray(inp.support)
    kept = len(fixed)
    assert np.array_equal(anchors[:kept], fixed), "kept anchors must come first, unmoved"
    bases, statuses, angles = None, [], []
    if problem.rank is not None:
        fresh, statuses = local_pca(inp, law, problem.rank, w, 100+problem.seed)
        if previous is None:
            bases = list(fresh)
            bases[gng["k_mean"]] = gng["basis"]
        else:
            bases = list(previous["bases"])+list(fresh[kept:])
            angles = [principal_angle(previous["bases"][k], fresh[k], w) for k in range(kept)]
    elif problem.directions is not None:                                # step 10: every cell along B
        bases = [supplied(problem)]*K
    if previous is None:                                                # the go/no-go anchors: their runs so far
        full = [np.array([v]) for v in gng["values"]]+[None]*(K-kept)
        orders = [0]*kept+[-1]*(K-kept)
        full[gng["k_mean"]], orders[gng["k_mean"]] = gng["jet"], problem.P
    else:                                                               # rows kept at their highest order
        full = list(previous["rows_full"])+[None]*(K-kept)
        orders = list(previous["row_orders"])+[-1]*(K-kept)
    todo = [k for k in range(K) if orders[k] < p]
    raised = [(k, orders[k]) for k in todo if orders[k] >= 0]
    sub = None if bases is None else [bases[k] for k in todo]
    new, why = attempt(lambda idx: jets(model, anchors[[todo[i] for i in idx]],
                                        None if sub is None else [sub[i] for i in idx], p), len(todo))
    failed = []
    for k, row, reason in zip(todo, new, why):
        if row is None:                                                 # step 9: dropped below
            failed.append({"x": anchors[k].tolist(), "reason": reason, "raise": orders[k] >= 0})
            dropped("raise of a kept anchor" if orders[k] >= 0 else "new anchor", anchors[k], reason)
            continue
        if orders[k] == 0 and gng is not None and k < len(gng["values"]):
            assert np.allclose(row[0], gng["values"][k], rtol=1e-8, atol=1e-10), \
                "jets at the go/no-go anchors must reproduce their runs"
        full[k], orders[k] = row, p
    new_anchors = K-kept                                                # attempted: failed runs are charged too
    if failed:
        gone = {k for k, row in zip(todo, new) if row is None}
        keep = [k for k in range(K) if k not in gone]
        anchors, full, orders = anchors[keep], [full[k] for k in keep], [orders[k] for k in keep]
        bases = None if bases is None else [bases[k] for k in keep]
        statuses = [statuses[k] for k in keep] if len(statuses) == K else statuses
        inp, K = recount(inp, anchors, law, w, problem.seed), len(keep)
    rows = [truncate(r, None if bases is None else bases[k], d, p) for k, r in enumerate(full)]
    state = {"inp": inp, "anchors": anchors, "rows": rows, "rows_full": full, "row_orders": orders, "bases": bases,
             "order": p, "K": K, "alpha": alpha, "raised": raised, "new_anchors": new_anchors,
             "srom": surrogate(inp, rows, bases, p, law), "loose": surrogate(inp, rows, bases, p, law, cap=False),
             "fallback_cells": statuses.count("fallback"),
             "angles_deg": {"median": float(np.median(angles)), "max": float(np.max(angles))} if angles else None}
    if failed:
        state["failed"] = failed
    return state


def build_runs(problem, state):
    """The runs a build spends: full jets at its new anchors, and the new degrees at the anchors it raised (all of
    the jet with a tool that must start over)."""
    c, p = problem.costs, state["order"]
    raised = sum((c[p]-c[old]) if problem.resumable else c[p] for _, old in state["raised"])
    return float(state["new_anchors"]*c[p]+raised)


def principal_angle(a, b, w):
    """Largest principal angle (degrees) between span(a) and span(b) in the cell metric."""
    qa, _ = np.linalg.qr(a*w[:, None])
    qb, _ = np.linalg.qr(b*w[:, None])
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(s.min(), -1., 1.))))


def cross_check(state, points, cells, wts, w, stencil):
    """The cross-check (step 4) with weighted draws, relative to sigma_hat from the anchors' values; returns (e, sigma_hat)."""
    anchors, rows, bases, p = state["anchors"], state["rows"], state["bases"], state["order"]
    K, d = anchors.shape
    vals = np.array([r[0] for r in rows])
    dist = np.linalg.norm((anchors[:, None, :]-anchors[None, :, :])*w, axis=2)
    np.fill_diagonal(dist, np.inf)
    r_x = np.linalg.norm((points-anchors[cells])*w, axis=1)
    share = np.bincount(cells, weights=wts, minlength=K)
    total = 0.
    for k in range(K):
        basis = None if bases is None else bases[k]
        width = d if (basis is None or stencil == "dimension") else basis.shape[1]
        near = np.argsort(dist[k])[:min(2*width, K-1)]
        miss = np.abs(terms(rows[k], anchors[k], basis, w, p, anchors[near]).sum(axis=1)-vals[near])
        theta2 = np.mean((miss/dist[k, near]**(p+1))**2)
        mine = cells == k
        total += theta2*float(wts[mine] @ r_x[mine]**(2*(p+1)))
    sigma_hat = float(np.sqrt(share @ (vals-share @ vals)**2))
    return float(np.sqrt(total)/sigma_hat), sigma_hat


def term_estimates(pred, cells, wts, inside, K, p, sigma_hat):
    """The term check's estimates of the built cells, relative to sigma_hat: (A) the last term, (sum_k t_{k,p}^2)^(1/2);
    (B) one term further, (sum_k (t_{k,p}^2/t_{k,p-1})^2)^(1/2), A at p = 1 and in a cell whose t_{k,p-1} vanishes;
    t_{k,j} = (E[H_{k,j}(X)^2; X in cell k inside the cap])^(1/2), from the surrogate's truncations; none at p = 0."""
    if p == 0:
        return 0., 0.

    def size2(j):
        H_j = pred[inside, j]-pred[inside, j-1]
        return np.bincount(cells[inside], weights=wts[inside]*H_j**2, minlength=K)
    top = size2(p)
    last = float(np.sqrt(top.sum())/sigma_hat)
    if p == 1:
        return last, last
    lower = size2(p-1)
    nxt = np.where(lower > 0, top**2/np.where(lower > 0, lower, 1.), top)
    return last, float(np.sqrt(nxt.sum())/sigma_hat)


def checks(problem, state, draws, tail):
    """The cross-check (scored where the surrogate is evaluated), the floor estimate and the term estimates."""
    law, alpha, p, K = problem.law, state["alpha"], state["order"], state["K"]
    w = metric(law)
    x, wts, inside = draws
    srom = state["srom"]
    geometry = plane(problem)
    if geometry is not None and not geometry.gaussian:
        # Supplied directions, non-Gaussian inputs: the draws are the inputs themselves (inside their support), the
        # surrogate gives the same value at their projections, and the error model measures distances in the plane.
        def on_plane(z):
            return geometry.embed(geometry.scores(z))
    else:
        def on_plane(z):
            return z
    pred, cells = srom.predict_truncations(x, return_cells=True)
    cells = cells.astype(int)
    x = on_plane(x)
    probe = np.flatnonzero(inside)[:300]                                # the cell polynomials are the surrogate
    mine = [terms(state["rows"][cells[i]], state["anchors"][cells[i]],
                  None if state["bases"] is None else state["bases"][cells[i]], w, p, x[i:i+1]).sum() for i in probe]
    assert np.allclose(mine, pred[probe, p], rtol=1e-8, atol=1e-10), "cell polynomial != surrogate"
    if alpha is None:
        check, sigma_hat = cross_check(state, x, cells, wts, w, problem.stencil)
        floor = 0.
    else:
        _, cells_t = srom.predict_truncations(tail, return_cells=True)
        tail = on_plane(tail)
        xc = _clamp(srom, tail)
        check, sigma_hat = cross_check(state, np.vstack([x[inside], xc]),
                                       np.concatenate([cells[inside], cells_t]).astype(int),
                                       np.concatenate([wts[inside], np.full(len(tail), alpha/len(tail))]), w,
                                       problem.stencil)
        def own(k, z):                                                  # cell k's polynomial (the cells' own)
            return terms(state["rows"][k], state["anchors"][k], None if state["bases"] is None else state["bases"][k],
                         w, p, z).sum(axis=1)
        if geometry is not None and not geometry.gaussian:
            # The cap's edge in the plane can leave a bounded or one-sided support, where the surrogate does not
            # predict: take each point's slope toward its tail point on its own cell's polynomial, which needs none.
            anchors = state["anchors"]
            home = np.argmin((((xc[:, None, :]-anchors[None, :, :])*w)**2).sum(axis=2), axis=1)
            length = np.linalg.norm(tail-xc, axis=1)
            unit = (tail-xc)/np.maximum(length, 1e-300)[:, None]
            h = 1e-6*np.maximum(1., np.abs(xc).max(axis=1))
            slope = np.empty(len(xc))
            for k in np.unique(home):
                j = home == k
                slope[j] = (own(k, xc[j]+h[j, None]*unit[j])-own(k, xc[j]-h[j, None]*unit[j]))/(2*h[j])
            floor = float(np.sqrt(alpha*np.mean((slope*length)**2))/sigma_hat)
        else:
            g = gradient(state["loose"], xc, [m.bounds[0] for m in law.marginals],
                         [m.bounds[1] for m in law.marginals], own=own)
            floor = float(np.sqrt(alpha*np.mean(np.einsum("ij,ij->i", g, tail-xc)**2))/sigma_hat)
    last, nxt = term_estimates(pred, cells, wts, inside, K, p, sigma_hat)
    lower = None
    if p >= 1:                                                          # one order lower: a truncation, free
        view = {**state, "order": p-1, "rows": [truncate(r, None if state["bases"] is None else state["bases"][k],
                                                           law.dimension, p-1) for k, r in enumerate(state["rows"])]}
        if alpha is None:
            lower = cross_check(view, x, cells, wts, w, problem.stencil)[0]
        else:
            lower = cross_check(view, np.vstack([x[inside], xc]), np.concatenate([cells[inside], cells_t]).astype(int),
                                np.concatenate([wts[inside], np.full(len(tail), alpha/len(tail))]), w,
                                problem.stencil)[0]
    return {"check": check, "floor": floor, "sigma_hat": sigma_hat, "terms_last": last, "terms_next": nxt,
            "check_lower": lower}


def mean_expansion(problem, gng, order):
    """The go/no-go's expansion about the mean, truncated to `order` (what a go delivered before the shift; kept for
    the comparison)."""
    law = problem.law
    mu = np.asarray(law.raw_moments([1]))[:, 0]
    basis = gng["basis"]
    row = truncate(gng["jet"], basis, law.dimension, order)
    return ss.SROM.from_jets(ss.InputSROM(mu[None, :], [1.]), [row], order=order,
                             directions=None if basis is None else [basis], distribution=law)


def recentre(row, m, order, delta):
    """The polynomial sum_a row[a] t^a (graded multi-indices in m coordinates) re-expanded about each row of `delta`:
    the coefficients in s = t - delta, exact for a polynomial. One coordinate at a time, each a univariate Taylor
    shift: the coefficient of a moves to a - j e_i with weight C(a_i, j) delta_i^j."""
    alphas = ss.multi_indices(m, order)
    index = {tuple(a): k for k, a in enumerate(alphas)}
    out = np.tile(np.asarray(row, dtype=float)[:len(alphas)], (len(delta), 1))
    for i in range(m):
        shifted = np.zeros_like(out)
        for j in range(order+1):
            src = np.flatnonzero(alphas[:, i] >= j)
            lowered = alphas[src].copy()
            lowered[:, i] -= j
            dst = [index[tuple(a)] for a in lowered]                    # distinct for a fixed (i, j)
            weight = np.array([comb(int(a), j) for a in alphas[src, i]], dtype=float)
            shifted[:, dst] += out[:, src]*weight*delta[:, i:i+1]**j
        out = shifted
    return out


def shifted_expansion(problem, gng, order):
    """What a go delivers (step 1): on the go/no-go's cells, the expansion about the mean
    truncated to `order` and shifted in each cell by its miss at the anchor, s_k(x) = T(x) + f(a_k) - T(a_k);
    unclamped, as the go is. Cell k's row is T re-expanded about a_k with f(a_k) as its value, so the SROM's own
    predictions, moments and Sobol' indices are the shifted surrogate's."""
    law, basis, anchors = problem.law, gng["basis"], gng["anchors"]
    mu, w = np.asarray(law.raw_moments([1]))[:, 0], metric(law)
    row = truncate(gng["jet"], basis, law.dimension, order)
    delta = anchors-mu if basis is None else ((anchors-mu)*w) @ np.linalg.pinv(basis*w[:, None]).T
    rows = recentre(row, delta.shape[1], order, delta)
    rows[:, 0] = gng["values"]
    return surrogate(gng["inp"], list(rows), None if basis is None else [basis]*len(anchors), order, law, cap=False)


def go_estimate(gng):
    """A go's reported estimate: the larger of e_{p*} (with the reduction floor, as `decide` takes it) and the term
    estimate."""
    return float(max(np.hypot(gng["e"][gng["best"]], gng.get("floor_red", 0.)), gng["term"]))


def batches(K, wanted, B):
    """The rebuild's cell count: the requested anchors in whole batches of B, at least one batch."""
    return K+B*max(1, ceil((wanted-K)/B))


TERM_ZERO = 1e-12   # term estimates at or below this (relative to sigma_hat) are zero: "a zero estimate is never small"
                    # survives rounding (a mean off by 1e-16 turns a term that vanishes
                    # by symmetry into ~1e-15; no go/no-go of the paper's studies, 50,044 of them, lies in (0, 1e-10])


def decide(problem, gng):
    """The go decision for this problem's target, from a go/no-go that does not depend on it."""
    best, floor = gng["best"], gng.get("floor_red", 0.)
    return bool(np.hypot(gng["e"][best], floor) <= problem.eps and TERM_ZERO < gng["term"] <= problem.eps)


def goal(problem, floor):
    """What a rebuild aims the in-cap estimate at: eps, or with the floor-aware ask the share of eps the floor leaves,
    (eps^2 - floor^2)^(1/2) (eps when the floor is at or above it: cells cannot meet the target then)."""
    eps = problem.eps
    return eps if problem.ask == "in-cap" or floor >= eps else float(np.sqrt(eps**2-floor**2))


def choose_order(problem, state, est, e_in, K, made=()):
    """The adaptive order: lower (truncation, free), stay, or raise by one, each with the cells it needs; the cheapest
    in new runs (ties: stay, then lower), never a build the path has made (`made`, its (K, order) pairs: builds are
    deterministic, so going back repeats the same choices forever; staying adds cells, so it is always open). Returns
    the order, its cell count, and the predicted order-(p+1) error."""
    p, c, eps = state["order"], problem.costs, goal(problem, est["floor"])
    e = {p: e_in}
    if p >= 1 and est["check_lower"]:
        e[p-1] = est["check_lower"]
        if p+1 <= problem.P:
            e[p+1] = e_in**2/est["check_lower"]
    options = []
    for q, eq in e.items():
        need = K*power(eq/eps, problem.d_eff/(q+1))
        K_q = batches(K, need, problem.B) if (q == p or need > K) else K
        if (K_q, q) in made:
            continue
        raise_cost = sum((c[q]-c[o]) if problem.resumable else c[q] for o in state["row_orders"] if o < q)
        options.append(((K_q-K)*c[q]+raise_cost, 0 if q == p else (1 if q < p else 2), q, K_q))
    _, _, q, K_q = min(options)
    return q, K_q, e.get(p+1)


def run(problem, n=100_000, score=None, x_law=None, gng=None, cache=None):
    """The workflow end to end for one problem: the first step (the go/no-go and the rule, or the pilot of step 8),
    and every build. `score(srom)` (optional) is called on every surrogate delivered or built and its result stored;
    the method does not use it. A first step computed once can be passed (`gng`: neither depends on the target), and
    `cache` (a dict) shares builds between runs of the same case and seed whose paths agree so far (the checks also
    by stencil). `first_runs` in the result: the first step's runs ((K0 - 1) c(0) + c(P), or the pilot's K0 c(q); the
    pairs too); a go's `estimate`, the larger of its two."""
    law, eps = problem.law, problem.eps
    piloted = problem.first_step == "pilot"
    if gng is None:
        x = project(problem, law_draws(law, n, 7) if x_law is None else x_law)
        gng = pilot(problem, x) if piloted else go_no_go(problem, x)
    out = {"seed": problem.seed, "eps": eps, "B": problem.B, "budget": problem.budget, "first_step": problem.first_step,
           "first_runs": first_runs(problem, gng), "order_rule": problem.order_rule, "resumable": problem.resumable,
           "builds": []}
    if gng.get("failed"):
        out["first_failed"] = gng["failed"]
    if piloted:
        out.update(pilot_K=gng["K0"], pilot_order=gng["order"], sigma_hat_pilot=gng["sigma_hat"])
    else:
        go = decide(problem, gng)
        out.update(e=gng["e"], sizes=gng["sizes"], sigma_hat_go_no_go=gng["sigma_hat"], best=gng["best"],
                   term=gng["term"], go=go)
    floor_red = float(gng.get("floor_red", 0.))
    out["floor_red"] = floor_red
    out["floor_last"] = gng.get("floor_last")                  # the TSE estimator's last-term share (None: pairs)
    if floor_red >= eps:                        # the pairs ran before the jet: the reduction floor alone reaches eps
        out.update(outcome="floor reported", order=None, before_jet=True)
        return out, gng
    if not piloted and go:
        out.update(outcome="go", order=gng["best"], estimate=go_estimate(gng))
        if score is not None:
            out["score"] = score(shifted_expansion(problem, gng, gng["best"]))
        return out, gng
    alpha = cap_for(eps, law)
    draws = tail = None
    limited, state, history = False, None, ()
    lost = len(gng.get("failed", []))           # step 9: failed anchors count against the budget, so failures end
    if piloted:
        K0 = gng["K0"]
        draws = importance_draws(law, alpha, n, 7, plane(problem))
        tail = None if alpha is None else tail_draws(law, alpha, TAIL, 11, plane(problem))
        p, state, row, K1, floors, out["pilot"] = pilot_choice(problem, gng, alpha, draws, tail, cache)
        history = (("pilot", K0, gng["order"]),)
        if score is not None:
            key = (problem.seed, problem.rank, alpha, history+(p,), "score")
            if cache is None or key not in cache:
                scored = score(state["srom"])
                if cache is not None:
                    cache[key] = scored
            row["score"] = scored if cache is None else cache[key]
        out["builds"].append(row)
        out.update(order=p, alpha=alpha)
        if K1 is None:
            out.update(outcome="accepted", final_order=p)
            return out, state
        out["first"] = float(K1)
        if floors > row["in_cap"]:
            out.update(outcome="floor reported", final_order=p)
            return out, state
        if problem.budget <= K0:
            out.update(outcome="budget", needs=float(K1), final_order=p)
            return out, state
        K = batches(K0, K1, problem.B)
        if K > problem.budget:
            limited, K = True, problem.budget
            out["predicted_at_budget"] = float(row["in_cap"]*(K0/problem.budget)**((p+1)/problem.d_eff))
    else:
        p, K1 = plan(problem, gng["e"])
        out.update(order=p, first=float(K1), alpha=alpha)
        K0 = len(gng["anchors"])
        K = K0 if K1 <= K0 else batches(K0, K1, problem.B)
        if K+lost > problem.budget:
            limited, K = True, max(problem.budget-lost, K0)
            out["predicted_at_budget"] = float(gng["e"][p]*problem.budget**(-(p+1)/problem.d_eff))
    while True:
        history += ((K, p),)
        key = (problem.seed, problem.rank, alpha, history)
        if cache is not None and key in cache:
            state, scored = cache[key]
        else:
            state = build(problem, gng, p, K, alpha, state)
            scored = None if score is None else score(state["srom"])
            if cache is not None:
                cache[key] = (state, scored)
        lost += len(state.get("failed", []))
        K = state["K"]                                                  # fewer than asked if runs failed (step 9)
        check_key = key+(problem.stencil,)
        if cache is not None and check_key in cache:
            est = cache[check_key]
        else:
            if draws is None:
                draws = importance_draws(law, alpha, n, 7, plane(problem))
                tail = None if alpha is None else tail_draws(law, alpha, TAIL, 11, plane(problem))
            est = checks(problem, state, draws, tail)
            if cache is not None:
                cache[check_key] = est
        e_in = est["check"] if problem.in_cap is None else max(est["check"], est[problem.in_cap])
        floors = float(np.hypot(est["floor"], floor_red))                  # beyond the cap, and the reduction's
        row = {"K": K, "order": p, **est, "floor_red": floor_red, "in_cap": e_in,
               "combined": float(np.hypot(e_in, floors)),
               "new_runs": build_runs(problem, state), "fallback_cells": state["fallback_cells"],
               "angles_deg": state["angles_deg"]}
        if scored is not None:
            row["score"] = scored
        if state.get("failed"):
            row["failed"] = state["failed"]
        out["builds"].append(row)
        wanted = K*power(e_in/goal(problem, floors), problem.d_eff/(p+1))
        if row["combined"] <= eps:
            out["outcome"] = "accepted"
        elif limited:
            out.update(outcome="budget", needs=float(wanted))
        elif floors > e_in:
            out["outcome"] = "floor reported"
        else:
            if problem.order_rule == "adaptive":
                q, K_next, predicted = choose_order(problem, state, {**est, "floor": floors}, e_in, K, history)
                if q == p+1 and predicted:
                    row["predicted_next"] = float(predicted*(K/K_next)**((q+1)/problem.d_eff))
            else:
                q, K_next = p, batches(K, wanted, problem.B)
            if K_next+lost > problem.budget:
                if K+lost >= problem.budget and q == p:
                    out.update(outcome="budget", needs=float(wanted))
                    out["final_order"] = p
                    return out, state
                limited, K_next = True, max(problem.budget-lost, K)
                out["predicted_at_budget"] = float(e_in*(K/problem.budget)**((p+1)/problem.d_eff))
            p, K = q, K_next
            continue
        out["final_order"] = p
        return out, state
