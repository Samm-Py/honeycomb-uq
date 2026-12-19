"""Anchor placement by coverage: generalized k-means on samples of the input law.

Minimizes the average of ``d^power``, where ``d`` is the distance from a law sample
to its nearest anchor, by Lloyd iterations: assign samples to their nearest anchor
(the surrogate's Voronoi cells), then move each free anchor to the point minimizing
its cell's ``sum d^power``. ``power=2`` is plain k-means (the mean of the cell);
larger powers weight far points more and pull anchors toward tails and cell edges.
No model is called.
"""
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np
from scipy import linalg, special, stats
from . import _core
from .optimizer import InputSROM, _integer
from .sensitivity import _iid_rows


def _nearest(points, anchors, threads=0):
    """Nearest anchor ID and squared distance for each point, from the library's own C++ lookup
    (multithreaded, and assigning exactly as a surrogate on these anchors would, ties included)."""
    n, d = anchors.shape
    atlas = _core.make_cell_atlas_rows(np.ascontiguousarray(anchors), np.full(n, d, dtype=np.uintp),
                                       np.zeros(n, dtype=np.uintp), [np.zeros(1)]*n, np.empty(0), 1)
    ids = np.empty(len(points), dtype=np.uintp)
    squared = np.empty(len(points))
    _core.assign_into(atlas, np.ascontiguousarray(points), ids, squared, threads)
    return ids.astype(np.intp), squared


def _cell_cost(points, anchor, power, draw_weights=None):
    costs = np.sum((points-anchor)**2, axis=1)**(power/2)
    return float(np.sum(costs) if draw_weights is None else draw_weights @ costs)


def _move(points, anchor, power, inner, draw_weights=None):
    """Point minimizing sum |x - a|^power over the cell (each draw weighted by ``draw_weights``, if given):
    the mean for power 2; otherwise iteratively reweighted means (a gradient step on that sum) with
    backtracking, so the cost never rises."""
    if power == 2:
        return points.mean(axis=0) if draw_weights is None else draw_weights @ points/draw_weights.sum()
    d2 = np.sum((points-anchor)**2, axis=1)
    cost = _cell_cost(points, anchor, power, draw_weights)
    for repeat in range(inner):
        if repeat:
            d2 = np.sum((points-anchor)**2, axis=1)
        top = d2.max()
        if not top > 0:
            break
        weights = (d2/top)**(power/2-1)   # normalized, so large powers cannot overflow or underflow to zero
        if draw_weights is not None:
            weights = weights*draw_weights
        target = weights @ points/weights.sum()
        step, improved = 1., False
        for _ in range(30):
            candidate = anchor+step*(target-anchor)
            new = _cell_cost(points, candidate, power, draw_weights)
            if new <= cost:
                anchor, cost, improved = candidate, new, True
                break
            step /= 2
        if not improved:
            break
    return anchor


def _lloyd(x, size, fixed, power, stream, max_iterations, tolerance, inner_iterations, draw_weights=None):
    """Generalized Lloyd iterations in the coordinates of x (rows), with ``fixed`` anchors kept in place.
    ``draw_weights`` (mean one) weight each row, for draws that do not come from the law itself."""
    n_samples = len(x)
    weighted = draw_weights is not None
    anchors = [*fixed]
    if not anchors:
        anchors.append(x[stream.choice(n_samples, p=draw_weights/draw_weights.sum()) if weighted
                         else stream.integers(n_samples)])
    reach = _nearest(x, np.array(anchors))[1]**(power/2)
    while len(anchors) < size:
        mass = draw_weights*reach if weighted else reach
        pick = stream.choice(n_samples, p=mass/mass.sum()) if mass.sum() > 0 else stream.integers(n_samples)
        anchors.append(x[pick])
        reach = np.minimum(reach, np.sum((x-x[pick])**2, axis=1)**(power/2))
    anchors = np.array(anchors, dtype=float)
    free = np.arange(len(fixed), size)
    history, converged, reseeded = [], False, 0
    for _ in range(max_iterations):
        ids, squared = _nearest(x, anchors)
        cost = float(np.mean(draw_weights*squared**(power/2) if weighted else squared**(power/2)))
        history.append(cost)
        if len(history) > 1 and history[-2]-cost <= tolerance*history[-2]:
            converged = True
            break
        counts = np.bincount(ids, minlength=size)
        order = np.argsort(ids, kind="stable")          # group samples by cell once per iteration
        grouped, starts = x[order], np.concatenate([[0], np.cumsum(counts)])
        grouped_weights = draw_weights[order] if weighted else None
        loss = draw_weights*squared**(power/2) if weighted else squared
        for k in free:
            if counts[k]:
                cell = slice(starts[k], starts[k+1])
                anchors[k] = _move(grouped[cell], anchors[k], power, inner_iterations,
                                   grouped_weights[cell] if weighted else None)
            else:   # an empty cell restarts at the sample that currently costs the most
                anchors[k] = x[np.argmax(loss)]
                loss[np.argmax(loss)] = 0.
                reseeded += 1
    return anchors, history, converged, reseeded


def _importance_widths(distribution, power, covered):
    """Per-coordinate widths of the importance draws: sqrt(1 + power/covered) where the law is unbounded, 1 where
    it is bounded; None when every coordinate is bounded (plain draws). Coordinates are those of the law's
    normal-space transform, which for a correlated Gaussian mixes the inputs, all unbounded."""
    from .distributions import MultivariateNormal
    bounds = np.asarray(distribution.bounds, dtype=float)
    unbounded = np.ones(len(bounds), bool) if isinstance(distribution, MultivariateNormal) else \
        ~np.all(np.isfinite(bounds), axis=1)
    if not unbounded.any():
        return None
    return np.where(unbounded, np.sqrt(1+power/covered), 1.)


def _gaussian(distribution):
    """(mean, covariance) of a Gaussian law (independent normals, or MultivariateNormal); a ValueError otherwise."""
    from .distributions import Independent, MultivariateNormal, Normal
    if isinstance(distribution, MultivariateNormal):
        return np.asarray(distribution.mean, dtype=float), np.asarray(distribution.covariance, dtype=float)
    marginals = getattr(distribution, "marginals", None)
    if isinstance(distribution, Independent) and marginals and all(isinstance(m, Normal) for m in marginals):
        return np.array([m.mean for m in marginals], dtype=float), np.diag([m.std**2 for m in marginals])
    raise ValueError("not a Gaussian law (independent normals or MultivariateNormal)")


def _plane_law(distribution):
    """(mean, covariance, gaussian) of a law with a plane of supplied directions: a Gaussian law (independent normals
    or MultivariateNormal), independent marginals of any kind, or an Empirical law (its points' moments); a ValueError
    otherwise."""
    from .distributions import Empirical, Independent
    try:
        mean, covariance = _gaussian(distribution)
        return mean, covariance, True
    except ValueError:
        pass
    if type(distribution) is Independent:
        laws = [m.scipy for m in distribution.marginals]
        return np.array([law.mean() for law in laws]), np.diag([law.var() for law in laws]), False
    if isinstance(distribution, Empirical):
        mean = np.asarray(distribution.raw_moments([1]), dtype=float)[:, 0]
        return mean, np.asarray(distribution.cross_moments(), dtype=float)-np.outer(mean, mean), False
    raise ValueError("supplied directions need independent inputs, a MultivariateNormal or an Empirical law")


class _Plane:
    """The plane through the input law's mean spanned by supplied directions ``B`` (D x r, physical units).

    ``t = A (x - mean)``, ``A = (W B)^+ W``, are the coordinates of the W-orthogonal projection onto the plane (the
    coordinates a surrogate's TSEs along ``B`` read; ``A B = I``), and ``z = L^-1 t``, ``L`` the Cholesky factor of
    the covariance of ``t``, are the plane's own scores, of mean 0 and identity covariance. For a Gaussian law they are
    standard normal: ``|z|`` has the chi law of ``r`` degrees, so the cap's radius is exact. An Empirical law has no cap
    (it is bounded) and its points, projected, are the plane's own law exactly. For independent inputs of other kinds
    the law of ``z`` has no closed form: the cap's radius, its tail and the draws reaching it come from the
    inputs' normal scores, widened along the ``r`` normal-score directions that move ``t`` most to first order (``Q``)
    and weighted back, mapped to the inputs and projected (``_pool``, ``tail``, ``importance``). Those draws are
    returned as the inputs themselves, inside the support, not as their projections, which can leave a bounded or
    one-sided support: a surrogate along ``B`` gives the same value at both, and the workflow measures distances at the
    projections (workflow.checks)."""

    POOL = 200_000          # draws behind a non-Gaussian cap's radius and its tail

    def __init__(self, distribution, directions, weights=None):
        mean, covariance, self.gaussian = _plane_law(distribution)
        basis = np.asarray(directions, dtype=float)
        d, r = basis.shape
        w = np.ones(d) if weights is None else np.asarray(weights, dtype=float)
        self.mean, self.basis, self.rank = mean, basis, r
        self.A = np.linalg.pinv(basis*w[:, None])*w[None, :]
        self.L = np.linalg.cholesky(self.A @ covariance @ self.A.T)
        self.distribution = distribution
        if not self.gaussian:               # x - mean ~ S u near the mean, so t ~ A S u: widen u along its row space
            self.Q = np.linalg.qr((self.A*np.sqrt(np.diag(covariance))[None, :]).T)[0]
        self._pools = {}

    def radius(self, cap):
        """The cap's radius in the plane's scores: probability ``cap`` lies beyond it."""
        return float(stats.chi(self.rank).isf(cap)) if self.gaussian else self._pool(cap)[4]

    def widened(self, u, width):
        """Normal scores ``u`` (n x D) of the inputs widened by ``width`` along ``Q``, and their log weights back to
        the law (up to a constant): the density ratio of the ``r`` widened components alone."""
        v = u @ self.Q
        if width == 1:
            return u, np.zeros(len(u))
        vw = width*v
        return u+(width-1.)*(v @ self.Q.T), np.sum(np.log(width)-vw**2/2+vw**2/(2*width**2), axis=1)

    def scores_of_normal(self, u):
        """The plane scores of the inputs with normal scores ``u``."""
        return self.scores(self.distribution.from_normal_scores(u))

    def _pool(self, cap):
        """(inputs, scores, weights summing to one, their norms, the cap's radius) for a non-Gaussian law: POOL draws
        widened so that their plane radius is typically the cap's (from the Gaussian reference radius, then once more
        from the estimate), and the radius as the weighted quantile with probability ``cap`` beyond it. Fixed seed:
        every plane of this law, these directions and this cap gets the same radius. On Gaussian inputs forced through
        it the radius is within 0.2% of the exact one; on 20 lognormal inputs the probability beyond it is within about
        2% of ``cap`` (five pool seeds, 2026-12-18)."""
        key = float(cap)
        if key not in self._pools:
            radius = float(stats.chi(self.rank).isf(cap))
            for _ in range(2):
                rng = np.random.default_rng(np.random.SeedSequence([13, self.rank]))
                u = rng.standard_normal((self.POOL, len(self.mean)))
                uw, logw = self.widened(u, max(1., radius/np.sqrt(self.rank)))
                x = self.distribution.from_normal_scores(uw)
                z = self.scores(x)
                wts = np.exp(logw-logw.max())
                wts /= wts.sum()
                s = np.sqrt(np.einsum("ij,ij->i", z, z))
                order = np.argsort(s)[::-1]
                k = min(int(np.searchsorted(np.cumsum(wts[order]), key)), len(s)-1)
                radius = float(s[order[k]])
            self._pools[key] = (x, z, wts, s, radius)
        return self._pools[key]

    def tail(self, cap, n, seed):
        """``n`` inputs whose projections lie beyond a non-Gaussian cap: the pool's draws beyond it, drawn by their
        weights."""
        x, z, wts, s, radius = self._pool(cap)
        beyond = np.flatnonzero(s > radius)
        pick = np.random.default_rng(seed).choice(beyond, size=n, replace=True, p=wts[beyond]/wts[beyond].sum())
        return x[pick]

    def importance(self, cap, n, seed):
        """Inputs whose projections reach a non-Gaussian cap's edge, weights (summing to one) that restore the law, and
        which lie inside the cap: the inputs' normal scores widened along ``Q`` (by radius/(sqrt(r)+2), halved toward 1
        while the effective sample size is below a fifth of the draws), as for a Gaussian law in the plane's own
        scores."""
        radius = self.radius(cap)
        u = np.random.default_rng(seed).standard_normal((n, len(self.mean)))
        width = max(1., radius/(np.sqrt(self.rank)+2))
        while True:
            uw, logw = self.widened(u, width)
            wts = np.exp(logw-logw.max())
            wts /= wts.sum()
            if 1/np.sum(wts**2) >= n/5 or width < 1.01:
                x = self.distribution.from_normal_scores(uw)
                return x, wts, np.linalg.norm(self.scores(x), axis=1) <= radius
            width = 1+(width-1)/2

    def scores(self, x):
        t = (np.atleast_2d(np.asarray(x, dtype=float))-self.mean) @ self.A.T
        return linalg.solve_triangular(self.L, t.T, lower=True).T

    def embed(self, z):
        """Points on the plane with plane scores ``z``."""
        return self.mean+(np.atleast_2d(z) @ self.L.T) @ self.basis.T

    def clamp(self, x, radius):
        """``x`` with its in-plane part moved onto the cap where its plane radius exceeds ``radius``; the part off the
        plane is kept (a surrogate along ``B`` does not read it). ``x`` itself when no point lies beyond."""
        z = self.scores(x)
        s = np.sqrt(np.einsum("ij,ij->i", z, z))
        beyond = s > radius
        if not beyond.any():
            return x
        x = np.array(x, dtype=np.float64, order="C", copy=True)
        moved = z[beyond]*(radius/s[beyond]-1.)[:, None]
        x[beyond] += (moved @ self.L.T) @ self.basis.T
        return x


def _cap_geometry(distribution, cap):
    """(probability, normal-score radius, mask of the capped coordinates); (None, None, None) without a cap,
    including for a law bounded in every coordinate."""
    if cap is None:
        return None, None, None
    cap = float(cap)
    if not 0 < cap < 1:
        raise ValueError("cap must be a probability in (0, 1), or None")
    capped = np.asarray(distribution.unbounded, bool)
    if not capped.any():
        return None, None, None
    return cap, float(stats.chi(int(capped.sum())).isf(cap)), capped


def _subspace(directions, d):
    """A single physical basis (D x r) from an array or a global DirectionSelection."""
    from .directions import DirectionSelection
    if isinstance(directions, DirectionSelection):
        first = directions.bases[0]
        if any(not np.array_equal(b, first) for b in directions.bases):
            raise ValueError("anchor placement needs one common basis; this selection has per-cell bases")
        directions = first
    basis = np.atleast_2d(np.asarray(directions, dtype=float))
    if basis.ndim != 2 or basis.shape[0] != d or not 1 <= basis.shape[1] <= d or not np.isfinite(basis).all():
        raise ValueError(f"directions must be a finite ({d}, r) basis with 1 <= r <= {d}")
    return basis


DEFAULT_RESTARTS = 0   # coverage_anchors' further starts when restarts=None (off until tested, 2026-11-25)
DEFAULT_RESTART_THRESHOLD = 0.1   # the gain a further start needs to replace the first (restart_threshold=None)


def coverage_anchors(distribution, size, *, power=4., seed=0, n_samples=50000, max_iterations=200,
                     tolerance=1e-6, fixed="auto", inner_iterations=1, spread=1., importance=True,
                     cap=1e-4, metric="standardized", directions=None, locality_warning=0.8, restarts=None,
                     restart_threshold=None, cap_in_plane=False):
    """Anchors minimizing the average distance^``power`` from law samples to their nearest anchor.

    The default ``power=4`` and an anchor fixed at the law's mean (for an Empirical law, the
    data point nearest it) are the confirmed placement for moments and global statistics (UQ_DESIGN.md, "Anchor placement by
    goal"). ``power=2`` is k-means (Lloyd's algorithm); larger powers penalize far
    points more, closer to the Taylor error's growth ``d^(P+1)``. ``fixed`` anchors (an
    array of points, ``"auto"``, ``"mean"``, ``"medoid"``, or None) stay in place and count toward
    ``size``. ``"medoid"`` is the data point nearest the mean in the cell metric (the medoid under
    squared distances), for an Empirical law only, so the expansion the workflow starts from is at an
    input the data produce (not at a ring's empty centre; the other anchors move to weighted averages of
    draws, which need not be draws); ``"auto"``, the default, is ``"medoid"`` for an Empirical law and
    ``"mean"`` otherwise, and with ``directions`` (every anchor in the mean plus their span, where a data
    point rarely lies). Starts are
    k-means++-style (sampled with probability proportional to distance^power), so
    results depend on ``seed`` and ``n_samples``. Distances use the cell metric
    (``metric``, standardized by default, as in ``SROM.build``), so inputs in large
    units do not dominate placement. Returns an ``InputSROM`` whose probabilities
    are the cells' sample shares; no model is called.

    ``diagnostics["locality"]`` is ``E|x - own anchor|^2 / E|x - mean|^2`` under the law
    (cell metric): near 1, cells barely localize the Taylor expansions, which
    happens when the input's effective dimension is high (see ``anchor_budget``).
    A warning is issued above ``locality_warning`` (None disables it).
    ``directions`` (a (D, r) basis or a global DirectionSelection, e.g. from
    ``ActiveSubspace``) places every anchor in the mean plus their span, by coverage of
    the projected law. Cells are then slabs across those directions, and
    ``diagnostics["subspace_locality"]`` measures locality in the reduced coordinates.
    For a bounded law, projections of in-support draws can leave the support; placement
    then uses only the projected draws inside it. The support is a box (or all of
    space), hence convex, and every Lloyd update is a convex combination of those
    draws, so every anchor lies both in the subspace and in the support.
    ``diagnostics["projected_outside_fraction"]`` reports the share of draws dropped;
    cell probabilities still come from the true law.
    ``cap_in_plane=True`` (with ``directions``) places the anchors by coverage of the law of the projection itself: the
    draws are taken in the plane (an Empirical law's points, projected), the importance widening acts along its ``r``
    coordinates only, and the cap is a ball in the plane's scores (its whitened coordinates; the radius from the chi
    law of ``r`` degrees for Gaussian inputs, from the inputs' draws widened along the plane and projected for other
    unbounded ones) rather than the law's ball in all ``d``, which barely limits the plane. ``diagnostics["cap_plane"]`` records the directions,
    and a surrogate on these anchors clamps in the plane. The default (False) keeps the full-space cap.

    ``importance`` (default True) draws the unbounded coordinates from a law widened by
    ``s = sqrt(1 + power/m)`` (``m`` the dimension being covered: ``d``, or the rank of
    ``directions``), the width of the optimal anchor density of a Gaussian, and weights each
    draw by the density ratio, so the iterations still minimize the law's own objective while
    the draws reach the tails where high powers place anchors, at the same ``n_samples``. A law
    with bounded support in every coordinate is drawn as before. ``importance=False`` restores
    the plain draws of earlier versions. ``diagnostics["effective_draws"]`` reports the
    weighted sample's effective size.

    ``restarts`` (default ``DEFAULT_RESTARTS``, 0) runs that many further starts on the same draws, each from its
    own random stream, and keeps the first start's anchors unless another start's final objective is lower by more
    than ``restart_threshold`` (default ``DEFAULT_RESTART_THRESHOLD``, 10%). In one or two dimensions, and in three
    at powers above 4, the iteration can settle in a clearly poorer layout (in 1-D a fixed anchor is a wall no anchor
    crosses, so the start decides how many anchors lie on each side); a restart replaces such a layout, and wherever
    the first start is kept the result is exactly that of ``restarts=0``. ``diagnostics["restart_objectives"]`` lists the starts' objectives (the first start's first) and
    ``["restart_replaced"]`` the start used (0: the first).

    ``cap`` (default ``1e-4``, the setting for statistics of the output; ``1e-6`` suits tail goals such as a
    probability of failure; None for no cap) keeps the anchors inside the sphere of the law's normal scores,
    over its unbounded coordinates, whose outside has probability ``cap``, so no model run is asked at an input
    rarer than that. A surrogate built on these anchors clamps there: an input beyond the sphere is evaluated
    at the nearest point on it, so the outer polynomials never extrapolate into the far tail. A law bounded in
    every coordinate has no cap. ``diagnostics["cap"]`` and ``["cap_radius"]`` record it. Clamping leaves an
    RMSE floor of about ``sqrt(cap)`` times the response's change beyond the cap (relative to its standard
    deviation), which the cross-check cannot see; for a relative RMSE target ``eps`` pass
    ``cap=min(cap, (eps/4)**2)``, which keeps the floor below ``eps/2`` when that change is at most two
    standard deviations.
    """
    started = perf_counter()
    size = _integer(size, "size")
    n_samples = _integer(n_samples, "n_samples", 2)
    max_iterations = _integer(max_iterations, "max_iterations")
    restarts = _integer(DEFAULT_RESTARTS if restarts is None else restarts, "restarts", 0)
    restart_threshold = float(DEFAULT_RESTART_THRESHOLD if restart_threshold is None else restart_threshold)
    if not restart_threshold >= 0:
        raise ValueError("restart_threshold must be at least 0 (inf keeps the first start always)")
    power = float(power)
    if not np.isfinite(power) or power < 1:
        raise ValueError("power must be finite and at least 1")
    points = getattr(distribution, "points", None)          # an Empirical law (exact averages over its points)
    if points is not None and size > min(n_samples, len(points)):
        raise ValueError(f"an Empirical distribution of {len(points)} points places at most that many anchors "
                         "(and at most n_samples)")
    if size > n_samples:
        raise ValueError("n_samples must be at least size")
    d = distribution.dimension
    mean = distribution.raw_moments([1])[:, 0]
    from .surrogate import lookup_weights
    weights, metric_description = lookup_weights(metric, distribution, d)
    if isinstance(fixed, str):
        if fixed == "auto":
            fixed = "mean" if points is None or directions is not None else "medoid"     # anchors on the plane
        if fixed == "mean":
            fixed = mean[None, :]
        elif fixed == "medoid":
            if points is None:
                raise ValueError("fixed='medoid' is the data point nearest the mean, for an Empirical distribution "
                                 "only; use fixed='mean'")
            w = np.ones(d) if weights is None else np.asarray(weights, dtype=float)
            fixed = np.asarray(points)[np.argmin(((np.asarray(points)-mean)*w)**2 @ np.ones(d))][None, :]
        else:
            raise ValueError("fixed must be an array of anchors, 'auto', 'mean' or 'medoid'")
    fixed = np.empty((0, d)) if fixed is None else np.atleast_2d(np.asarray(fixed, dtype=float))
    if fixed.shape[1] != d or len(fixed) > size or not np.isfinite(fixed).all():
        raise ValueError(f"fixed anchors must be finite with shape (m, {d}) and m <= size")
    if not np.all(distribution.contains(fixed)):
        raise ValueError("fixed anchors must lie in the input support")
    plane = None
    if cap_in_plane:
        if directions is None:
            raise ValueError("cap_in_plane needs directions")
        if float(spread) != 1:
            raise ValueError("cap_in_plane draws in the plane of the law itself: no spread")
        plane = _Plane(distribution, _subspace(directions, d), weights)
        cap, cap_radius, capped = _cap_geometry(distribution, cap)
        if cap is not None:
            cap_radius = plane.radius(cap)
        if cap is not None and len(fixed) and np.any(np.linalg.norm(plane.scores(fixed), axis=1) > cap_radius*(1+1e-12)):
            raise ValueError(f"fixed anchors must lie inside the cap (outside probability {cap:g}); "
                             "pass cap=None to place anchors without one")
    else:
        cap, cap_radius, capped = _cap_geometry(distribution, cap)
    if plane is None and cap is not None and len(fixed) and \
            np.any(np.linalg.norm(distribution.normal_scores(fixed, capped), axis=1) > cap_radius*(1+1e-12)):
        raise ValueError(f"fixed anchors must lie inside the cap (outside probability {cap:g}); "
                         "pass cap=None to place anchors without one")
    unit = weights is None
    scale = (lambda v: v) if unit else (lambda v: v*weights)
    stream = np.random.default_rng(np.random.SeedSequence([_integer(seed, "seed", 0), 9]))
    spread = float(spread)
    if not np.isfinite(spread) or spread < 1:
        raise ValueError("spread must be finite and at least 1")
    covered = d if directions is None else _subspace(directions, d).shape[1]
    widths = _importance_widths(distribution, power, covered) if importance else None
    draw_weights, scores = None, None
    if plane is not None and plane.gaussian:    # draws in the plane: its scores, widened in its r coordinates only
        g = stream.standard_normal((n_samples, plane.rank))
        width = np.sqrt(1+power/plane.rank) if importance else 1.
        z = width*g
        if importance:
            log_weights = -0.5*(width**2-1)*np.sum(g*g, axis=1)
            draw_weights = np.exp(log_weights-log_weights.max())
        if cap is not None:
            inside_cap = np.linalg.norm(z, axis=1) <= cap_radius
            if inside_cap.sum() < max(size, 2):
                raise ValueError("too few draws lie inside the cap; raise n_samples or the cap's probability")
            z = z[inside_cap]
            if draw_weights is not None:
                draw_weights = draw_weights[inside_cap]
        x = plane.embed(z)
    elif plane is not None and points is not None:    # an Empirical law (no cap): its points, projected
        x = points if len(points) <= n_samples else points[stream.choice(len(points), n_samples, replace=False)]
        x = plane.embed(plane.scores(x))
    elif plane is not None:    # other laws: the inputs' normal scores, widened along the plane's Q, projected
        width = np.sqrt(1+power/plane.rank) if importance else 1.
        uw, log_weights = plane.widened(stream.standard_normal((n_samples, d)), width)
        z = plane.scores_of_normal(uw)
        if importance:
            draw_weights = np.exp(log_weights-log_weights.max())
        if cap is not None:
            inside_cap = np.linalg.norm(z, axis=1) <= cap_radius
            if inside_cap.sum() < max(size, 2):
                raise ValueError("too few draws lie inside the cap; raise n_samples or the cap's probability")
            z = z[inside_cap]
            if draw_weights is not None:
                draw_weights = draw_weights[inside_cap]
        x = plane.embed(z)
    elif points is not None:   # the points themselves, or a random subset of n_samples: positions are a design,
        if spread != 1:        # and the probabilities below are shares of all the points
            raise ValueError("spread widens a law through its normal scores; an Empirical distribution has none")
        x = points if len(points) <= n_samples else points[stream.choice(len(points), n_samples, replace=False)]
    elif spread == 1 and widths is None:
        x = _iid_rows(distribution, stream, n_samples)
    elif widths is None:   # widened law: standard normals scaled by spread, mapped through the law's inverse transform
        scores = spread*stream.standard_normal((n_samples, d))
        x = distribution.transform_uniform(special.ndtr(scores))
    else:   # importance draws: widened further by widths in the normal coordinates, weighted back to the target
        g = stream.standard_normal((n_samples, d))
        scores = spread*widths*g
        x = distribution.transform_uniform(special.ndtr(scores))
        log_weights = -0.5*np.sum((widths**2-1)*g*g, axis=1)
        draw_weights = np.exp(log_weights-log_weights.max())
    if cap is not None and plane is None:   # keep only draws inside the cap, so no anchor is placed beyond it
        radii = np.linalg.norm(scores[:, capped] if scores is not None else distribution.normal_scores(x, capped), axis=1)
        inside_cap = radii <= cap_radius
        if inside_cap.sum() < max(size, 2):
            raise ValueError("too few draws lie inside the cap; raise n_samples or the cap's probability")
        x = x[inside_cap]
        if draw_weights is not None:
            draw_weights = draw_weights[inside_cap]
    # Iterations run in cell-metric coordinates (or in the coordinates of a subspace of them);
    # anchors return to physical units at the end.
    xs, center, fixed_scaled = scale(x), scale(mean), scale(fixed)
    if directions is None:
        coordinates, fixed_coordinates = xs, fixed_scaled
        embed, basis = (lambda c: c), None
    else:
        basis = np.linalg.qr(scale(_subspace(directions, d).T).T)[0]       # orthonormal in the metric
        coordinates = (xs-center) @ basis
        fixed_coordinates = (fixed_scaled-center) @ basis
        off = fixed_scaled-center-fixed_coordinates @ basis.T
        if len(fixed) and np.max(np.abs(off)) > 1e-9*max(1., float(np.max(np.abs(fixed_scaled)))):
            raise ValueError("fixed anchors must lie in the mean plus the span of directions")
        embed = (lambda c: center+c @ basis.T)
    projected_outside = None
    if basis is not None:
        # Keep the projected draws inside the (convex) support, so anchors stay inside it too.
        projected = embed(coordinates)
        inside = distribution.contains(projected if unit else projected/weights)
        projected_outside = float(1-np.mean(inside))
        if inside.sum() < max(size, 2):
            raise ValueError(f"only {int(inside.sum())} of {len(inside)} projected draws lie in the input support; "
                             "the subspace through the mean barely meets it, so anchors along these directions "
                             "cannot be placed")
        coordinates = coordinates[inside]
        if draw_weights is not None:
            draw_weights = draw_weights[inside]
    effective_draws = None
    if draw_weights is not None:
        draw_weights = draw_weights/draw_weights.mean()
        effective_draws = float(len(draw_weights)/np.mean(draw_weights**2))
    found, history, converged, reseeded = _lloyd(coordinates, size, fixed_coordinates, power, stream,
                                                 max_iterations, tolerance, inner_iterations, draw_weights)
    restart_objectives, restart_replaced = None, 0
    if restarts and size > len(fixed):
        def objective(placed):
            reach = _nearest(coordinates, placed)[1]**(power/2)
            return float(np.mean(reach if draw_weights is None else draw_weights*reach))
        restart_objectives = [objective(found)]
        best = None
        for j in range(1, restarts+1):          # own streams: the main stream, and so the draws below, are untouched
            alternative = np.random.default_rng(np.random.SeedSequence([_integer(seed, "seed", 0), 9, j]))
            trial = _lloyd(coordinates, size, fixed_coordinates, power, alternative, max_iterations, tolerance,
                           inner_iterations, draw_weights)
            restart_objectives.append(objective(trial[0]))
            if best is None or restart_objectives[j] < restart_objectives[best[0]]:
                best = (j, trial)
        if restart_objectives[best[0]] < (1-restart_threshold)*restart_objectives[0]:
            restart_replaced = best[0]
            found, history, converged, reseeded = best[1]
    anchors = embed(found)
    # Probabilities and locality under the true law (also when anchors came from a widened law),
    # with the surrogate's own full-space lookup.
    plain = spread == 1 and draw_weights is None and cap is None and plane is None
    if points is not None:
        law_points = xs if len(points) <= n_samples else scale(points)
    else:
        law_points = xs if plain else scale(_iid_rows(distribution, stream, n_samples))
    ids, squared = _nearest(law_points, anchors)
    masses = np.bincount(ids, minlength=size)/len(law_points)
    reference = float(np.mean(np.sum((law_points-center)**2, axis=1)))
    locality = float(np.mean(squared)/reference) if reference > 0 else np.nan
    subspace_locality = None
    if basis is not None:
        projected = (law_points-center) @ basis
        own = np.sum((projected-found[ids])**2, axis=1)
        subspace_locality = float(np.mean(own)/np.mean(np.sum(projected**2, axis=1)))
    if not unit:
        anchors = anchors/weights
    anchors[:len(fixed)] = fixed     # fixed anchors return exactly as supplied
    if basis is not None and not np.all(distribution.contains(anchors)):
        raise RuntimeError("an anchor placed along directions left the input support; please report this")
    warning = None
    if locality_warning is not None and size > 1:
        judged = locality if subspace_locality is None else subspace_locality
        if judged > locality_warning:
            warning = (f"anchors are barely closer to typical inputs than the mean is (locality {judged:.2f}); "
                       "the input's effective dimension is likely too high for cells to localize the Taylor "
                       "expansions. Consider directional reduction and directions= (see anchor_budget).")
            import warnings
            warnings.warn(warning, stacklevel=2)
    diagnostics = {"method": "coverage", "power": power, "spread": spread, "seed": seed, "n_samples": n_samples,
                   "importance_widths": None if widths is None else widths.tolist(), "effective_draws": effective_draws,
                   "cap": cap, "cap_radius": cap_radius,
                   "cap_plane": None if plane is None else plane.basis.tolist(),
                   "lookup_metric": metric_description, "locality": locality,
                   "subspace_locality": subspace_locality, "directions_rank": None if basis is None else basis.shape[1],
                   "projected_outside_fraction": projected_outside,
                   "locality_warning": warning,
                   "coverage": float(np.mean(squared**(power/2))), "mean_squared_distance": float(np.mean(squared)),
                   "iterations": len(history), "converged": converged, "history": history,
                   "fixed_anchors": len(fixed), "reseeded_empty_cells": reseeded,
                   "restarts": restarts, "restart_threshold": restart_threshold,
                   "restart_objectives": restart_objectives, "restart_replaced": restart_replaced,
                   "elapsed_seconds": perf_counter()-started}
    return InputSROM(anchors, masses/masses.sum(), diagnostics)


@dataclass(frozen=True)
class AnchorBudget:
    """Locality curve, effective dimension, and an anchor-count recommendation (see ``anchor_budget``)."""
    counts: tuple
    locality: tuple
    effective_dimension: float
    intercept: float
    slope: float
    target_locality: float | None
    recommended_anchors: int | None
    feasible: bool
    message: str
    diagnostics: dict = field(default_factory=dict)


def anchor_budget(distribution, *, order=None, gain=None, locality=None, counts=(4, 8, 16, 32, 64),
                  directions=None, metric="standardized", seed=0, n_samples=20000, max_anchors=100000,
                  cap_in_plane=False):
    """Estimate the input's effective dimension and how many anchors a goal needs; no model calls.

    Coverage placements at each of ``counts`` give the locality ratio
    ``rho(K) = E|x - own anchor|^2 / E|x - mean|^2``. Quantization theory predicts
    ``rho ~ c K^(-2/d_eff)``, so a log-log fit gives the effective dimension. With
    ``locality=rho*`` the recommendation is the K reaching ``rho*``. With ``gain=G`` and
    ``order=P``, Taylor error growing like ``distance^(P+1)`` suggests a G-fold RMS gain over
    the expansion at the mean needs ``rho* ~ G^(-2/(P+1))``, roughly ``K ~ G^(d_eff/(P+1))``.
    Counts above ``max_anchors`` are reported as infeasible, with a pointer to
    directional reduction. ``directions`` (as in ``coverage_anchors``) evaluates the
    reduced law, for anchors placed along those directions; ``cap_in_plane`` places them as
    ``coverage_anchors`` does with it (the cap in the plane).

    The rule is a heuristic: it assumes a convergent Taylor series and similar
    derivative sizes across cells, and it ignores surrogate error from omitted
    directions. Validate the resulting surrogate (``SROM.validate``).
    """
    started = perf_counter()
    counts = tuple(sorted({_integer(k, "anchor count", 2) for k in counts}))
    if len(counts) < 2:
        raise ValueError("supply at least two distinct anchor counts above one")
    if gain is not None and locality is not None:
        raise ValueError("give gain (with order) or locality, not both")
    target = None
    if gain is not None:
        if order is None:
            raise ValueError("gain needs the Taylor order")
        gain, order = float(gain), _integer(order, "order", 0)
        if not np.isfinite(gain) or gain <= 1:
            raise ValueError("gain must be finite and greater than one")
        target = gain**(-2/(order+1))
    elif locality is not None:
        target = float(locality)
        if not 0 < target < 1:
            raise ValueError("locality must lie strictly between 0 and 1")
    rho = []
    for k in counts:
        placed = coverage_anchors(distribution, k, power=2., fixed=None, seed=seed, n_samples=max(n_samples, 50*k),
                                  max_iterations=100, metric=metric, directions=directions, locality_warning=None,
                                  cap_in_plane=cap_in_plane)
        info = placed.diagnostics
        rho.append(info["locality"] if directions is None else info["subspace_locality"])
    slope, intercept = np.polyfit(np.log(counts), np.log(rho), 1)
    dimension = float(-2/slope) if slope < 0 else float("inf")
    recommended, feasible = None, True
    if target is not None:
        needed = float(np.exp((np.log(target)-intercept)/slope)) if slope < 0 else float("inf")
        feasible = needed <= max_anchors
        recommended = int(np.ceil(needed)) if feasible else None
    if target is None:
        message = f"effective dimension about {dimension:.1f}"
    elif feasible:
        message = (f"effective dimension about {dimension:.1f}: about {recommended} anchors reach locality "
                   f"{target:.3g}" + (f" (a {gain:g}-fold gain over the mean expansion at order {order})"
                                      if gain is not None else ""))
    else:
        message = (f"effective dimension about {dimension:.1f}: reaching locality {target:.3g} needs more than "
                   f"{max_anchors} anchors; cells cannot localize here. Reduce the dimension first (directions "
                   "from ActiveSubspace or LocalPCA) and plan anchors along them.")
    return AnchorBudget(counts, tuple(map(float, rho)), dimension, float(intercept), float(slope), target, recommended,
                        bool(feasible), message, {"metric": metric, "directions_rank": None if directions is None
                                                  else _subspace(directions, distribution.dimension).shape[1],
                                                  "n_samples": n_samples, "seed": seed,
                                                  "elapsed_seconds": perf_counter()-started})
