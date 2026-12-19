"""Full and directional cell Taylor surrogates and streaming output moments."""
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, comb
from time import perf_counter
from copy import deepcopy
import uuid
from hashlib import sha256
import numpy as np
from . import _core
from .optimizer import InputSROM, _integer, optimize_input_srom
from .distributions import Independent
from .directions import ActiveSubspace, DirectionSelection, LocalPCA
from .orders import OrderSelection, StagedOrder
from .sampling import cell_sampler
from .prepared import PreparedPoints, _queries, _threads, _immutable, _clamp


def _clamp_geometry(cap, distribution, plane=None, weights=None):
    """(normal-score radius, capped-coordinate mask) for a capped surrogate; for anchors placed with a cap in the
    plane of supplied directions (``plane``, their D x r basis), (radius, the plane); None without a cap."""
    if cap is None:
        return None
    if distribution is None:
        raise ValueError("these anchors were placed with a cap, and the surrogate clamps beyond it, which needs the "
                         "input law: pass distribution=, or place the anchors with cap=None")
    from .anchors import _cap_geometry, _Plane
    if plane is not None:
        geometry = _Plane(distribution, np.asarray(plane, dtype=float), weights)
        return geometry.radius(float(cap)), geometry
    _, radius, capped = _cap_geometry(distribution, cap)
    return None if radius is None else (radius, capped)


def multi_indices(dimension, order):
    """Graded total order, earlier exponents descending; coefficients are D^alpha/alpha!."""
    return np.array(_core.multi_indices(_integer(dimension, "dimension"), _integer(order, "order", 0)), dtype=int)


class SparrowModel:
    """Compiled examples backed by SPARROW, not numerical differentiation.

    Custom scalar-templated C++ models use full_jets<D,P> in sparrow_adapter.hpp;
    Python integrations may alternatively supply already-normalized coefficients.
    """
    _dimensions = {"quadratic": (1, 2, 3), "polynomial": (2,), "ishigami": (3,), "exp": (1,), "honeycomb": (2,),
                   "ridge_polynomial": (20,), "honeycomb_ridge": (20,)}
    _full_orders = {"ridge_polynomial": 2, "honeycomb_ridge": 2}     # 20 inputs: full TSEs to order 2 only

    def __init__(self, name):
        if name not in self._dimensions:
            raise ValueError(f"unknown compiled model; choose from {tuple(self._dimensions)}")
        self.name = name

    def preflight(self, dimension, order):
        top = self._full_orders.get(self.name, 6)
        if dimension not in self._dimensions[self.name] or order not in range(top+1):
            raise ValueError(f"SPARROW model {self.name!r} supports dimensions {self._dimensions[self.name]} "
                             f"and orders 0..{top}; requested shape is unsupported")

    def jets(self, anchors, order):
        anchors = np.ascontiguousarray(anchors, dtype=np.float64)
        if anchors.ndim != 2:
            raise ValueError("anchors must have shape (n, dimension)")
        self.preflight(anchors.shape[1], order)
        out = np.empty((len(anchors), comb(anchors.shape[1]+order, order)))
        _core.generate_jets(self.name, anchors, order, out)
        return out

    def preflight_directional(self, dimension, rank, order):
        """Check compiled support without executing the response model."""
        dimension = _integer(dimension, "dimension")
        rank = _integer(rank, "rank")
        order = _integer(order, "order", 0)
        if ((self.name != "quadratic" and dimension not in self._dimensions[self.name])
                or rank > min(3, dimension) or order > 6):
            raise ValueError("unsupported directional provider shape: ranks 1..3, orders 0..6; "
                             "physical dimension must match the compiled model")

    def directional_jets(self, anchors, bases, order):
        """Return mixed jets in the supplied D-by-r bases, one basis per anchor.

        Basis magnitudes are preserved. This low-level provider seeds the given
        arrays; SROM construction performs the rank/conditioning validation.
        """
        anchors = np.ascontiguousarray(anchors, dtype=np.float64)
        bases = np.ascontiguousarray(bases, dtype=np.float64)
        if anchors.ndim != 2 or bases.ndim != 3 or bases.shape[:2] != anchors.shape:
            raise ValueError("expected anchors (n,D) and bases (n,D,r)")
        self.preflight_directional(anchors.shape[1], bases.shape[2], order)
        out = np.empty((len(anchors), comb(bases.shape[2]+order, order)))
        _core.generate_directional_jets(self.name, anchors, bases, order, out)
        return out


@dataclass(frozen=True)
class MomentEstimate:
    n_samples: int
    raw_moments: dict
    mean: float
    variance: float
    mean_standard_error: float
    cell_counts: np.ndarray
    seed: int | None
    batch_size: int
    sampler: str = "iid"
    raw_moment_standard_errors: dict | None = None
    variance_standard_error: float | None = None
    diagnostics: dict | None = None


def _readonly(data, dtype=None):
    result = np.array(data, dtype=dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


def _orders(order, n):
    if np.ndim(order) == 0:
        values = [_integer(order, "order", 0)]*n
    else:
        values = [_integer(p, "cell order", 0) for p in order]
        if len(values) != n:
            raise ValueError("supply exactly one order per anchor")
    if any(p > np.iinfo(np.int32).max for p in values):
        raise ValueError("order exceeds core integer range")
    return _readonly(values, np.uintp)


def _coverage_power(order, n):
    """Coverage power for SROM.fit: q = p+1 (at least 2) for one fixed order p, else 4."""
    if isinstance(order, StagedOrder):
        return 4.
    distinct = set(int(p) for p in _orders(order, n))
    return float(max(2, distinct.pop()+1)) if len(distinct) == 1 else 4.


def _bases(directions, n, d, max_basis_condition, weights=None):
    """Validated bases and their coordinate maps. With cell-metric weights w (D = diag(w)) the
    map is the projection in the metric, pinv(D B) D, so a basis estimated in metric
    coordinates (B = V/w) projects consistently; full-rank bases are unaffected (B^-1)."""
    if directions is None:
        return None, None, np.ones(n)
    if not np.isfinite(max_basis_condition) or max_basis_condition < 1:
        raise ValueError("max_basis_condition must be finite and >= 1")
    try:
        array = np.asarray(directions, dtype=float)
    except ValueError:  # Different ranks require a sequence of matrices.
        array = None
    shared = array is not None and array.ndim == 2
    items = [array] if shared else list(directions)
    if not shared and len(items) != n:
        raise ValueError("supply a shared (D,r) basis or one basis per anchor")
    bases, maps, conditions = [], [], []
    for k, item in enumerate(items):
        basis = np.array(item, dtype=np.float64, order="C", copy=True)
        if basis.ndim != 2 or basis.shape[0] != d or not 1 <= basis.shape[1] <= d or not np.isfinite(basis).all():
            raise ValueError(f"cell {k}: basis must be finite with shape (dimension, rank), 1 <= rank <= dimension")
        metric_basis = basis if weights is None else basis*np.asarray(weights)[:, None]
        u, singular, vh = np.linalg.svd(metric_basis, full_matrices=False)
        tolerance = np.finfo(float).eps*max(basis.shape)*singular[0]
        if singular[-1] <= tolerance:
            raise ValueError(f"cell {k}: direction basis is numerically rank deficient")
        condition = singular[0]/singular[-1]
        if condition > max_basis_condition:
            raise ValueError(f"cell {k}: basis condition {condition:g} exceeds max_basis_condition={max_basis_condition:g}")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            projection = (vh.T/singular) @ u.T
            if weights is not None:
                projection = projection*np.asarray(weights)[None, :]
        if not np.isfinite(projection).all():
            raise ValueError(f"cell {k}: basis pseudoinverse is nonfinite")
        # Shared arrays need an immutable owner: callers must not be able to
        # re-enable writes and change the basis/map of every cell at once.
        freeze = _immutable if shared else _readonly
        bases.append(freeze(basis)); maps.append(freeze(projection)); conditions.append(condition)
    if shared:
        return tuple(bases)*n, tuple(maps)*n, np.full(n, conditions[0])
    return tuple(bases), tuple(maps), np.array(conditions)


def _coefficient_counts(ranks, orders, max_coefficients_per_cell, max_coefficient_bytes):
    limit = min(_integer(max_coefficients_per_cell, "max_coefficients_per_cell"), 1000000)
    byte_limit = _integer(max_coefficient_bytes, "max_coefficient_bytes")
    counts = []
    for k, (rank, p) in enumerate(zip(ranks, orders)):
        count = comb(int(rank)+int(p), int(p))
        if count > limit:
            raise ValueError(f"cell {k}: coefficient count {count} exceeds configured/core limit; rank/order was not reduced")
        counts.append(count)
    if sum(counts)*8 > byte_limit:
        raise ValueError("coefficient storage exceeds max_coefficient_bytes; rank/order was not reduced")
    return counts


def lookup_weights(metric, distribution, dimension):
    """Per-input lookup weights for cell geometry, or None for unit weights, with a description.

    ``"standardized"`` (default) scales each input by its marginal standard deviation, so
    inputs count equally whatever their units; without a distribution it falls back to
    physical units. ``"physical"`` uses unit weights. An array gives one positive scale per
    input (distances are measured in multiples of it). Weights are normalized by their
    geometric mean, so equal scales give unit weights and exactly the unweighted lookup.
    Only the partition (which cell a point belongs to), anchor placement, and direction
    estimation use them; Taylor polynomials stay in physical coordinates.
    """
    if isinstance(metric, str):
        if metric not in ("standardized", "physical"):
            raise ValueError("metric must be 'standardized', 'physical', or one positive scale per input")
        if metric == "physical" or distribution is None:
            return None, {"kind": "physical" if metric == "physical" else "physical (no distribution declared)"}
        marginals = getattr(distribution, "marginals", None)
        if marginals is not None:
            laws = distribution._laws if isinstance(distribution, Independent) else (m.scipy for m in marginals)
            scales = np.array([law.std() for law in laws], dtype=float)
        elif callable(getattr(distribution, "raw_moments", None)):
            moments = distribution.raw_moments([1, 2])
            scales = np.sqrt(np.maximum(moments[:, 1]-moments[:, 0]**2, 0.))
        else:
            return None, {"kind": "physical (law provides no marginal statistics)"}
        kind = "standardized"
    else:
        scales = np.array(metric, dtype=float, copy=True).ravel()
        kind = "scales"
    if scales.shape != (dimension,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError(f"lookup scales must be {dimension} finite positive values")
    weights = np.exp(np.mean(np.log(scales)))/scales
    if np.allclose(weights, 1., rtol=1e-12, atol=0.):
        weights = None
    else:
        weights.setflags(write=False)
    return weights, {"kind": kind, "scales": scales.tolist(), "weights": None if weights is None else weights.tolist()}


def _same_weights(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))


def _layout(srom, order, directions, max_coefficients_per_cell, max_coefficient_bytes,
            distribution, max_basis_condition, weights=None):
    if not isinstance(srom, InputSROM):
        raise TypeError("input_srom must be an InputSROM")
    n, d = srom.support.shape
    orders = _orders(order, n)
    bases, maps, conditions = _bases(directions, n, d, max_basis_condition, weights)
    ranks = _readonly([d]*n if bases is None else [b.shape[1] for b in bases], np.uintp)
    counts = _coefficient_counts(ranks, orders, max_coefficients_per_cell, max_coefficient_bytes)
    if len(np.unique(srom.support, axis=0)) != n:
        raise ValueError("duplicate anchors; cannot finalize without changing the partition")
    if distribution is not None:
        if distribution.dimension != d or not np.all(distribution.contains(srom.support)):
            raise ValueError("anchors are outside the supplied distribution support or have the wrong dimension")
    return orders, ranks, bases, maps, conditions, counts


def _provider_name(model):
    """Provider identity recorded in diagnostics and checked by refine."""
    if isinstance(model, SparrowModel):
        return f"SPARROW:{model.name}"
    return str(getattr(model, "provider_id", type(model).__name__))


def _incremental(model):
    """True for providers that keep per-anchor states (open/extend/release)."""
    return all(callable(getattr(model, name, None)) for name in ("open", "extend", "release"))


def _state_estimate(model, ranks, orders, max_state_bytes):
    """Total retained provider state for these cells, or None if it cannot be estimated."""
    estimate = getattr(model, "estimate_state_nbytes", None)
    if not callable(estimate):
        if max_state_bytes is not None:
            raise ValueError("max_state_bytes requires a provider with estimate_state_nbytes; "
                             "no model work performed")
        return None
    total = sum(_integer(estimate(int(r), int(p)), "estimate_state_nbytes result", 0)
                for r, p in zip(ranks, orders))
    if max_state_bytes is not None and total > _integer(max_state_bytes, "max_state_bytes", 0):
        raise ValueError(f"estimated retained provider state ({total} bytes) exceeds max_state_bytes; "
                         "no model work performed")
    return total


def _provider_rows(generated, n, count):
    generated = np.array(generated, dtype=np.float64, order="C", copy=True)
    if generated.shape != (n, count) or not np.isfinite(generated).all():
        raise ValueError("provider returned invalid jet shape or nonfinite coefficients")
    return generated


def _extend_or_open(model, keys, anchors, bases, order, count):
    """Extend saved states; anchors whose state is missing get a fresh state (a rerun)."""
    try:
        return _provider_rows(model.extend(keys, order), len(keys), count), [True]*len(keys)
    except KeyError:
        rows, extended = [], []
        for i, key in enumerate(keys):
            try:
                rows.append(_provider_rows(model.extend([key], order), 1, count)[0])
                extended.append(True)
            except KeyError:
                basis = None if bases is None else bases[i:i+1]
                rows.append(_provider_rows(model.open([key], anchors[i:i+1], basis, order), 1, count)[0])
                extended.append(False)
        return np.array(rows), extended


def _provider_preflight(model, d, orders, ranks, directional):
    for rank, p in sorted(set(zip(map(int, ranks), map(int, orders)))):
        if directional:
            if not callable(getattr(model, "preflight_directional", None)) or not callable(getattr(model, "directional_jets", None)):
                raise TypeError("directional providers must implement preflight_directional and directional_jets")
            model.preflight_directional(d, rank, p)
        else:
            model.preflight(d, p)


class SROM:
    """Immutable C++ prediction atlas with a Python input-law/diagnostics wrapper.

    ``order`` is a nonnegative integer or one integer per anchor. ``directions``
    is None for full derivatives, a shared (D,r) matrix, or a sequence of per-cell
    matrices. ``build``/``fit`` also accept a LocalPCA policy, or a frozen
    DirectionSelection tied to these anchors. Coefficients always contain every
    mixed term through the cell order.
    """
    @classmethod
    def from_jets(cls, input_srom, coefficients, *, order, directions=None, distribution=None,
                  max_coefficients_per_cell=1000000, max_coefficient_bytes=256*1024**2,
                  max_basis_condition=1e10, metric="standardized"):
        """Construct from normalized full or directional coefficient rows.

        For directional jets, row k must describe f(anchor[k] + B[k] t), using
        multi_indices(rank[k], order[k]); it is not a subset of the full jet.
        Missing coefficients are rejected, including missing mixed terms.
        ``metric`` sets the cell geometry (see ``lookup_weights``).
        """
        if isinstance(directions, (LocalPCA, ActiveSubspace)):
            raise ValueError('from_jets requires frozen directions; select the basis before generating coefficients')
        selection = directions if isinstance(directions, DirectionSelection) else None
        weights, description = lookup_weights(metric, distribution, input_srom.support.shape[1])
        if selection is not None:
            directions = selection.for_input(input_srom, weights)
        layout = _layout(input_srom, order, directions, max_coefficients_per_cell,
                         max_coefficient_bytes, distribution, max_basis_condition, weights)
        result = cls._finalize(input_srom, coefficients, order, distribution, layout, max_coefficients_per_cell,
                               weights=weights, metric=description)
        result._attach_selection(selection)
        return result

    def _attach_selection(self, selection):
        self.direction_selection = selection
        if selection is not None:
            self.construction_diagnostics['direction_selection'] = deepcopy(selection.diagnostics)

    @property
    def coefficient_rows(self):
        """Immutable per-cell arrays; unchanged rows are shared across refinements."""
        return self._coefficient_rows

    @property
    def coefficients(self):
        """Uniform full atlases materialize a compatibility matrix on first access.

        Use ``coefficient_rows`` to inspect individual cells without packing them.
        Directional/nonuniform atlases return the row tuple directly.
        """
        if not self._uniform_full:
            return self._coefficient_rows
        if self._coefficients_cache is None:
            self._coefficients_cache = _readonly(self._coefficient_rows)
        return self._coefficients_cache

    @classmethod
    def _finalize(cls, input_srom, coefficients, order, distribution, layout, limit, *, parent=None, changed=(),
                  weights=None, metric=None):
        orders, ranks, bases, maps, conditions, counts = layout
        if len(coefficients) != len(counts):
            raise ValueError("supply exactly one coefficient row per anchor")
        changed = set(changed)
        rows = []
        for k, (row, count) in enumerate(zip(coefficients, counts)):
            if parent is None or k in changed:
                row = np.asarray(row, dtype=np.float64)
                if row.shape != (count,) or not np.isfinite(row).all():
                    raise ValueError(f"cell {k}: coefficients must be finite with shape ({count},), including all mixed terms")
                # Truncations retain a view of the immutable original row.
                if parent is None or orders[k] > parent.orders[k]:
                    row = _immutable(row)
            rows.append(row)
        result = cls.__new__(cls)
        result.cap = (input_srom.diagnostics or {}).get("cap") if parent is None else parent.cap
        result._cap = _clamp_geometry(result.cap, distribution, (input_srom.diagnostics or {}).get("cap_plane"),
                                      weights) if parent is None else parent._cap
        result._coefficient_rows = tuple(rows)
        result._uniform_full = bases is None and np.all(orders == orders[0])
        result._coefficients_cache = None
        if parent is None:
            packed_maps = np.concatenate([m.ravel() for m in maps]) if maps is not None else np.empty(0)
            result._atlas = _core.make_cell_atlas_rows(input_srom.support, ranks, orders, rows, packed_maps, limit,
                                                       weights)
            # Cached cell assignments (prepared points, CUDA) depend on anchors and the lookup metric.
            key = input_srom.support.tobytes()+(b"" if weights is None else np.asarray(weights).tobytes())
            result._geometry_key = (input_srom.support.shape, sha256(key).digest())
            result._lookup_weights = weights
            result.lookup_metric = metric if metric is not None else {"kind": "physical"}
        else:
            ids = np.array(sorted(changed), dtype=np.uintp)
            updates = [rows[k] if orders[k] > parent.orders[k] else None for k in ids]
            result._atlas = _core.refine_atlas(parent._atlas, ids, orders[ids], updates, limit)
            result._geometry_key = parent._geometry_key
            result._lookup_weights, result.lookup_metric = parent._lookup_weights, parent.lookup_metric
        result.input_srom = input_srom
        result.order = int(orders[0]) if np.ndim(order) == 0 else tuple(map(int, orders))
        result.orders, result.ranks = orders, ranks
        result.directions = bases
        result.coordinate_maps = maps
        result.coefficient_counts = _readonly(counts, np.uintp)
        result.coefficient_offsets = _readonly(np.cumsum([0]+counts), np.uintp)
        result.distribution = distribution
        result.dimension = input_srom.support.shape[1]
        result.coefficient_count = max(counts)  # compatibility: maximum row size
        result._scratch_size = _core.scratch_size(result._atlas)
        result._basis_conditions = conditions
        result.construction_id = uuid.uuid4().hex
        result.construction_diagnostics = {
            "construction_id": result.construction_id,
            "provider": "supplied_normalized_jets", "model_evaluations": 0,
            "generated_coefficients": 0,
            "strategy": "directional" if bases is not None else "full",
            "coefficient_bytes": 8*sum(counts), "total_coefficients": sum(counts),
            "atlas_storage": _core.atlas_storage(result._atlas),
            "orders": list(map(int, orders)), "ranks": list(map(int, ranks)),
            "unique_shapes": len(set(zip(map(int, ranks), map(int, orders)))),
            "basis_condition_numbers": conditions.tolist() if bases is not None else None,
            "coordinate_map_bytes": sum(m.nbytes for m in maps) if maps is not None else 0,
            "lookup_metric": result.lookup_metric,
        }
        return result

    @classmethod
    def build(cls, input_srom, model, *, order, directions=None, distribution=None,
              max_model_evaluations=None, max_coefficients_per_cell=1000000,
              max_coefficient_bytes=256*1024**2, max_basis_condition=1e10,
              release_states=False, max_state_bytes=None, checkpoint=None, checkpoint_every=1,
              metric="standardized"):
        """Build jets grouped by rank/order after validating every requested cell.

        ``metric`` sets the cell geometry, standardized by default: lookup distances,
        local-PCA geometry and directions are measured in standard deviations of each
        input (see ``lookup_weights``); jets and predictions stay physical.

        ``checkpoint`` (a file path) saves completed jets after every
        ``checkpoint_every`` anchors, and calls the model in chunks of that size.
        Rerunning with the same path reuses the saved jets of a compatible
        construction (same provider, anchors, ranks, and bases; a saved higher
        order supplies its prefix) and requests only the missing anchors; an
        incompatible file raises an error naming the difference. Reused anchors
        have no provider state, so a later ``refine`` reopens them.

        An incremental provider (one with ``open``, ``extend``, and ``release``)
        keeps a state per anchor, keyed by ``(construction_id, anchor_id)``, so
        later ``refine`` calls extend jets instead of rerunning the model.
        ``release_states=True`` uses the provider's rerun methods and keeps no
        states. ``max_state_bytes`` bounds the provider's estimated retained state.

        ``order`` may also be a ``StagedOrder`` policy, which builds every cell at
        its base order and refines cells automatically, or an ``OrderSelection``
        from an earlier policy run, which rebuilds directly at the selected orders.
        """
        started = perf_counter()
        if not isinstance(input_srom, InputSROM):
            raise TypeError('input_srom must be an InputSROM')
        if isinstance(order, OrderSelection):
            order = list(order.orders)
        if isinstance(order, StagedOrder):
            return cls._build_staged(input_srom, model, order, directions=directions, distribution=distribution,
                                     max_model_evaluations=max_model_evaluations,
                                     max_coefficients_per_cell=max_coefficients_per_cell,
                                     max_coefficient_bytes=max_coefficient_bytes,
                                     max_basis_condition=max_basis_condition,
                                     release_states=release_states, max_state_bytes=max_state_bytes,
                                     checkpoint=checkpoint, checkpoint_every=checkpoint_every, metric=metric)
        # Reject known budget/order failures before input-only geometry sampling.
        _orders(order, len(input_srom.support))
        if (checkpoint is None and max_model_evaluations is not None
                and len(input_srom.support) > _integer(max_model_evaluations, 'max_model_evaluations', 0)):
            raise ValueError('insufficient derivative-model evaluation budget; no model evaluations performed')
        weights, description = lookup_weights(metric, distribution, input_srom.support.shape[1])
        selection = directions if isinstance(directions, DirectionSelection) else None
        if isinstance(directions, LocalPCA):
            selection = directions.select(input_srom, distribution, metric=metric)
        elif isinstance(directions, ActiveSubspace):
            selection = directions.select(input_srom, distribution, model, metric=metric)
        if selection is not None:
            directions = selection.for_input(input_srom, weights)
        layout = _layout(input_srom, order, directions, max_coefficients_per_cell,
                         max_coefficient_bytes, distribution, max_basis_condition, weights)
        orders, ranks, bases, _, _, counts = layout
        n, d = input_srom.support.shape
        _provider_preflight(model, d, orders, ranks, bases is not None)
        keep_states = _incremental(model) and not release_states
        state_bytes = _state_estimate(model, ranks, orders, max_state_bytes) if keep_states else None
        construction_id = uuid.uuid4().hex
        rows = [None]*n
        groups = {}
        for k, shape in enumerate(zip(map(int, ranks), map(int, orders))):
            groups.setdefault(shape, []).append(k)
        store = None
        if checkpoint is not None:
            from .persistence import Checkpoint
            store = Checkpoint(checkpoint, _provider_name(model), input_srom.support, ranks, bases,
                               _integer(checkpoint_every, "checkpoint_every"))
            for shape, ids in groups.items():
                pending = []
                for k in ids:
                    saved = store.row(k, shape[1])
                    if saved is None:
                        pending.append(k)
                    else:
                        rows[k] = saved
                groups[shape] = pending
            todo = sum(map(len, groups.values()))
            if max_model_evaluations is not None and todo > _integer(max_model_evaluations, 'max_model_evaluations', 0):
                raise ValueError(f'insufficient derivative-model evaluation budget for the {todo} anchors not in the '
                                 'checkpoint; no model evaluations performed')
        opened = []
        try:
            for (rank, p), group in groups.items():
                for ids in (store.chunks(group) if store is not None else [group]):
                    anchors = input_srom.support[ids]
                    group_bases = None if bases is None else np.stack([bases[k] for k in ids])
                    if keep_states:
                        keys = [(construction_id, k) for k in ids]
                        opened += keys
                        generated = model.open(keys, anchors, group_bases, p)
                    elif bases is None:
                        generated = model.jets(anchors, p)
                    else:
                        generated = model.directional_jets(anchors, group_bases, p)
                    generated = _provider_rows(generated, len(ids), counts[ids[0]])
                    for i, k in enumerate(ids):
                        rows[k] = generated[i]
                    if store is not None:
                        store.record(ids, generated, p)
            result = cls._finalize(input_srom, rows, order, distribution, layout, max_coefficients_per_cell,
                                   weights=weights, metric=description)
        except BaseException:
            if opened:
                model.release(opened)  # construction is atomic; do not leave orphaned states
            raise
        result.construction_id = construction_id
        result._attach_selection(selection)
        reused = set(store.reused) if store is not None else set()
        result.construction_diagnostics.update(construction_id=construction_id,
                                               provider=_provider_name(model), model_evaluations=n-len(reused),
                                               generated_coefficients=sum(c for k, c in enumerate(counts)
                                                                          if k not in reused),
                                               provider_states=keep_states, state_bytes_estimate=state_bytes,
                                               elapsed_seconds=perf_counter()-started)
        if store is not None:
            result.construction_diagnostics["checkpoint"] = store.diagnostics()
        return result

    @classmethod
    def _build_staged(cls, input_srom, model, policy, *, directions, distribution, max_model_evaluations,
                      max_coefficients_per_cell, max_coefficient_bytes, max_basis_condition,
                      release_states, max_state_bytes, checkpoint=None, checkpoint_every=1, metric="standardized"):
        policy.validate()
        if max_model_evaluations is not None or release_states:
            raise ValueError("with an order policy, set budgets and release_states on the policy")
        if distribution is None:
            raise ValueError("automatic order selection requires a declared input distribution")
        n, d = input_srom.support.shape
        if policy.max_model_evaluations is not None and n > policy.max_model_evaluations:
            raise ValueError("max_model_evaluations cannot cover the base build; no model evaluations performed")
        # Freeze directions, then preflight every shape the policy may request before any model work.
        weights, _ = lookup_weights(metric, distribution, d)
        if isinstance(directions, LocalPCA):
            directions = directions.select(input_srom, distribution, metric=metric)
        elif isinstance(directions, ActiveSubspace):
            directions = directions.select(input_srom, distribution, model, metric=metric)
        resolved = (directions.for_input(input_srom, weights) if isinstance(directions, DirectionSelection)
                    else directions)
        bases, _, _ = _bases(resolved, n, d, max_basis_condition, weights)
        ranks = [d]*n if bases is None else [b.shape[1] for b in bases]
        shapes = sorted({(r, q) for r in ranks for q in range(policy.base_order, policy.max_order+1)})
        _provider_preflight(model, d, [q for _, q in shapes], [r for r, _ in shapes], bases is not None)
        _coefficient_counts(ranks, [policy.max_order]*n, max_coefficients_per_cell, 2**62)
        base_cost = sum(comb(r+policy.base_order, policy.base_order) for r in ranks)
        if policy.max_generated_coefficients is not None and base_cost > policy.max_generated_coefficients:
            raise ValueError("max_generated_coefficients cannot cover the base build; no model evaluations performed")
        base = cls.build(input_srom, model, order=policy.base_order, directions=directions,
                         distribution=distribution, max_coefficients_per_cell=max_coefficients_per_cell,
                         max_coefficient_bytes=max_coefficient_bytes, max_basis_condition=max_basis_condition,
                         release_states=policy.release_states, max_state_bytes=max_state_bytes,
                         checkpoint=checkpoint, checkpoint_every=checkpoint_every, metric=metric)
        base.construction_diagnostics["worst_case_coefficients"] = sum(comb(r+policy.max_order, policy.max_order)
                                                                       for r in ranks)
        extra = {} if checkpoint is None else {"checkpoint": checkpoint, "checkpoint_every": checkpoint_every}
        return policy.run(base, model, max_coefficients_per_cell=max_coefficients_per_cell,
                          max_coefficient_bytes=max_coefficient_bytes, max_state_bytes=max_state_bytes, **extra)

    def refine(self, model=None, *, orders, jets=None, max_model_evaluations=None,
               max_coefficients_per_cell=1000000, max_coefficient_bytes=256*1024**2,
               release_states=False, max_state_bytes=None, checkpoint=None, checkpoint_every=1):
        """Return a new surrogate with the listed cells at new orders.

        ``orders`` maps original anchor IDs to new orders. Only raised cells
        receive new jets, either from ``model`` or from ``jets``, a mapping from
        each raised anchor ID to its normalized row at the new order (same anchor
        and basis). A lower order truncates the stored jet without a provider
        call. Every other cell keeps its coefficients bit for bit, and this
        surrogate is never modified. The provider must match the one recorded
        at construction; custom providers can set ``provider_id``.

        An incremental provider extends its saved states; an anchor whose state
        is missing gets a fresh state, recorded as a rerun. Other providers are
        rerun at the new order. ``release_states=True`` reruns raised cells and
        releases their states. Shapes, budgets, and coefficient and state limits
        are checked before any provider call, and ranks or orders are never
        lowered to fit a limit. ``checkpoint``/``checkpoint_every`` save and reuse
        new jets as in ``build``.
        """
        started = perf_counter()
        n = len(self.orders)
        if not isinstance(orders, Mapping) or not orders:
            raise ValueError("orders must map at least one anchor ID to its new order")
        requested = {}
        for key, value in orders.items():
            k = _integer(key, "anchor ID", 0)
            if k >= n:
                raise ValueError(f"anchor ID {k} is outside 0..{n-1}")
            requested[k] = _integer(value, f"order for cell {k}", 0)
        new_orders = [int(p) for p in self.orders]
        for k, p in requested.items():
            new_orders[k] = p
        order_array = _orders(new_orders, n)
        raised = sorted(k for k, p in requested.items() if p > self.orders[k])
        truncated = sorted(k for k, p in requested.items() if p < self.orders[k])
        if model is not None and jets is not None:
            raise ValueError("supply either a jet provider or supplied jets, not both")
        if raised and model is None and jets is None:
            raise ValueError("raising an order requires a jet provider or supplied jets")
        counts = _coefficient_counts(self.ranks, order_array, max_coefficients_per_cell, max_coefficient_bytes)
        directional = self.directions is not None
        parent = self.construction_diagnostics
        supplied = {}
        if jets is not None:
            if not isinstance(jets, Mapping):
                raise TypeError("jets must map raised anchor IDs to coefficient rows")
            if {_integer(key, "anchor ID", 0) for key in jets} != set(raised):
                raise ValueError(f"supplied jets must cover exactly the raised cells {raised}")
            for key, row in jets.items():
                k = int(key)
                row = np.array(row, dtype=np.float64, copy=True)
                if row.shape != (counts[k],) or not np.isfinite(row).all():
                    raise ValueError(f"cell {k}: supplied jet must be finite with shape ({counts[k]},), "
                                     "including all mixed terms")
                supplied[k] = row
        elif raised:
            provider = _provider_name(model)
            used = [parent["provider"]]+[e["provider"] for e in parent.get("refinements", [])]
            recorded = next((p for p in used if p not in (None, "supplied_normalized_jets")), None)
            if recorded is not None and provider != recorded:
                raise ValueError(f"refine must use the provider that generated this surrogate's jets "
                                 f"({recorded!r}), not {provider!r}")
            if max_model_evaluations is not None and len(raised) > _integer(max_model_evaluations, "max_model_evaluations", 0):
                raise ValueError("insufficient derivative-model evaluation budget; no model evaluations performed")
            _provider_preflight(model, self.dimension, [new_orders[k] for k in raised],
                                [self.ranks[k] for k in raised], directional)
        incremental = bool(raised) and not supplied and _incremental(model)
        keep_states = incremental and not release_states
        state_bytes = (_state_estimate(model, self.ranks, order_array, max_state_bytes) if keep_states
                       else parent.get("state_bytes_estimate"))
        rows = list(self._coefficient_rows)
        for k in truncated:
            rows[k] = rows[k][:counts[k]]
        for k, row in supplied.items():
            rows[k] = row
        extended, reused = set(), set()
        store = None
        if raised and not supplied:
            groups = {}
            for k in raised:
                groups.setdefault((int(self.ranks[k]), new_orders[k]), []).append(k)
            if checkpoint is not None:
                from .persistence import Checkpoint
                store = Checkpoint(checkpoint, _provider_name(model), self.input_srom.support, self.ranks,
                                   self.directions, _integer(checkpoint_every, "checkpoint_every"))
                for shape, ids in groups.items():
                    pending = []
                    for k in ids:
                        saved = store.row(k, shape[1])
                        if saved is None:
                            pending.append(k)
                        else:
                            rows[k] = saved
                            reused.add(k)
                    groups[shape] = pending
            for (rank, p), group in groups.items():
                for ids in (store.chunks(group) if store is not None else [group]):
                    anchors = self.input_srom.support[ids]
                    group_bases = np.stack([self.directions[k] for k in ids]) if directional else None
                    keys = [(self.construction_id, k) for k in ids]
                    if keep_states:
                        generated, was_extended = _extend_or_open(model, keys, anchors, group_bases, p,
                                                                  counts[ids[0]])
                        extended.update(k for k, e in zip(ids, was_extended) if e)
                    else:
                        generated = (model.directional_jets(anchors, group_bases, p) if directional
                                     else model.jets(anchors, p))
                        generated = _provider_rows(generated, len(ids), counts[ids[0]])
                        if incremental:
                            model.release(keys)
                    for i, k in enumerate(ids):
                        rows[k] = generated[i]
                    if store is not None:
                        store.record(ids, generated, p)
        order = new_orders[0] if len(set(new_orders)) == 1 else new_orders
        layout = (order_array, self.ranks, self.directions, self.coordinate_maps, self._basis_conditions, counts)
        result = type(self)._finalize(self.input_srom, rows, order, self.distribution, layout,
                                      max_coefficients_per_cell, parent=self, changed=raised+truncated)
        result.construction_id = self.construction_id
        result._attach_selection(self.direction_selection)
        history = deepcopy(parent.get("order_history", [[int(p)] for p in self.orders]))
        for k in raised+truncated:
            history[k].append(new_orders[k])
        reruns = [k for k in raised if k not in extended and k not in reused]
        evaluations = 0 if supplied else len(raised)-len(reused)
        generated = 0 if supplied else (sum(counts[k]-int(self.coefficient_counts[k]) for k in extended)
                                        + sum(counts[k] for k in reruns))
        superseded = sum(int(self.coefficient_counts[k]) for k in raised if k not in extended)
        entry = {
            "provider": ("supplied_normalized_jets" if supplied else _provider_name(model)) if raised else None,
            "raised": [[k, int(self.orders[k]), new_orders[k]] for k in raised],
            "extended": [[k, int(self.orders[k]), new_orders[k]] for k in raised if k in extended],
            "reruns": [] if supplied else [[k, int(self.orders[k]), new_orders[k]] for k in reruns],
            "truncated": [[k, int(self.orders[k]), new_orders[k]] for k in truncated],
            "from_checkpoint": [[k, int(self.orders[k]), new_orders[k]] for k in raised if k in reused],
            "model_evaluations": evaluations, "generated_coefficients": generated,
            "superseded_coefficients": superseded, "elapsed_seconds": perf_counter()-started,
        }
        result.construction_diagnostics.update(
            construction_id=self.construction_id, provider=parent["provider"],
            provider_states=parent.get("provider_states", False), state_bytes_estimate=state_bytes,
            model_evaluations=parent.get("model_evaluations", 0)+evaluations,
            generated_coefficients=parent.get("generated_coefficients", 0)+generated,
            superseded_coefficients=parent.get("superseded_coefficients", 0)+superseded,
            order_history=history, refinements=[*deepcopy(parent.get("refinements", [])), entry])
        if "elapsed_seconds" in parent:
            result.construction_diagnostics["elapsed_seconds"] = parent["elapsed_seconds"]
        return result

    def release_states(self, model):
        """Ask an incremental provider to discard every state this construction opened.

        Surrogates produced by ``refine`` share their construction's states, so
        releasing affects all of them; later refinements rerun the model.
        """
        if not _incremental(model):
            raise TypeError("model is not an incremental provider (open/extend/release)")
        model.release([(self.construction_id, k) for k in range(len(self.orders))])

    validation = None   # a ValidationReport when fit ran validation

    def save(self, path, *, include_distribution=True):
        """Write this surrogate to one portable file (see ``SROM.load``).

        The file holds anchors, probabilities, orders, ranks, bases, coefficients,
        the input law, provenance (construction ID, provider, diagnostics, order
        selection) and an attached ``validation`` report; never the model, provider
        states, or analysis results. It is a NumPy ``.npz`` archive without pickle,
        with a format version and SHA-256 checksums, written atomically. A custom
        input law cannot be saved: pass ``include_distribution=False`` to save the
        surrogate without it.
        """
        from .persistence import save_surrogate
        save_surrogate(self, path, include_distribution)

    @classmethod
    def load(cls, path):
        """Load a surrogate saved by ``save``; predictions match the original exactly.

        Checksums are verified and checkpoints or newer format versions are
        rejected. No model is needed. ``refine`` with an incremental provider
        reopens provider states, because they live in the model.
        """
        from .persistence import load_surrogate
        return load_surrogate(cls, path)

    @classmethod
    def fit(cls, distribution, *, size, model, order, optimizer_options=None, validation=None, anchors="coverage",
            **build_options):
        """Place ``size`` anchors for ``distribution`` and build the surrogate.

        ``anchors="coverage"`` (default) uses ``coverage_anchors`` (an anchor at the input
        mean), which gave 0.38-0.75x the surrogate RMSE of the input-SROM optimizer in the
        comparisons recorded in UQ_DESIGN.md; ``anchors="srom"`` fits an input SROM with
        ``optimize_input_srom``. In both cases ``optimizer_options`` are passed to that
        function. With a single Taylor order p (a scalar, or one value for every cell)
        coverage placement uses the power ``q = max(2, p+1)``, the optimal point density
        ``rho^(d/(d+p+1))`` for order-p Taylor errors (Zador); staged or mixed orders use
        ``q = 4``. An explicit ``optimizer_options["power"]`` always wins. For bounded laws
        the power barely matters; for unbounded laws at orders 5-6, ``q = 4`` gave up to
        14x the error of ``q = p+1``. ``validation``
        (optional) is a dict of ``validate`` options; validation then runs after
        construction with ``model`` and the report is attached as
        ``surrogate.validation``. It never changes the surrogate.
        """
        if anchors not in ("srom", "coverage"):
            raise ValueError("anchors must be 'srom' or 'coverage'")
        if anchors == "coverage" and optimizer_options:
            from inspect import signature
            from .anchors import coverage_anchors
            foreign = set(optimizer_options)-set(signature(coverage_anchors).parameters)
            if foreign:
                raise ValueError(f"optimizer_options {sorted(foreign)} belong to optimize_input_srom; "
                                 "pass anchors='srom' to place anchors with the input-SROM optimizer")
        # Supplied shapes can be checked immediately; PCA ranks require final anchors.
        size = _integer(size, "size")
        if validation is not None and (not isinstance(validation, dict) or "max_model_evaluations" not in validation):
            raise ValueError("validation must be a dict of validate options including max_model_evaluations")
        if isinstance(order, StagedOrder):
            shape_orders = list(range(order.validate().base_order, order.max_order+1))
        else:
            shape_orders = sorted(set(map(int, _orders(order, size))))
        directions = build_options.get('directions')
        if isinstance(directions, (LocalPCA, ActiveSubspace)):
            directions._settings(distribution.dimension)
            if not callable(getattr(model, 'preflight_directional', None)) or not callable(getattr(model, 'directional_jets', None)):
                raise TypeError('selected directions require a directional jet provider')
            # Actual ranks depend on optimized anchors; preflight them in build.
        elif isinstance(directions, DirectionSelection):
            raise ValueError('fit creates new anchors; use build to reuse a frozen DirectionSelection')
        else:
            bases, _, _ = _bases(directions, size, distribution.dimension,
                                 build_options.get("max_basis_condition", 1e10))
            ranks = [distribution.dimension]*size if bases is None else [b.shape[1] for b in bases]
            shapes = sorted({(r, q) for r in ranks for q in shape_orders})
            _provider_preflight(model, distribution.dimension, [q for _, q in shapes], [r for r, _ in shapes],
                                bases is not None)
        if anchors == "coverage":
            from .anchors import coverage_anchors
            options = {"metric": build_options.get("metric", "standardized"), **(optimizer_options or {})}
            if "power" not in options:
                options["power"] = _coverage_power(order, size)
            input_srom = coverage_anchors(distribution, size, **options)
        else:
            input_srom = optimize_input_srom(distribution, size, **(optimizer_options or {}))
        surrogate = cls.build(input_srom, model, order=order, distribution=distribution, **build_options)
        if validation is not None:
            surrogate.validation = surrogate.validate(model, **validation)
        return surrogate

    def make_scratch(self):
        """Use a separate scratch buffer per concurrent caller."""
        return np.empty(self._scratch_size, dtype=np.float64)

    def assign(self, x, *, threads=1):
        """Nearest-anchor IDs (uintp), without Taylor evaluation; ties use the first anchor. These are the
        cells of the queries themselves; ``predict`` evaluates a query beyond the cap in the cell of its
        clamped point (``predict(..., return_cells=True)`` reports that cell)."""
        x = _queries(self, x)
        ids = np.empty(len(x), dtype=np.uintp)
        _core.assign_into(self._atlas, x, ids, None, _threads(threads))
        return ids

    def prepare(self, x, *, threads=1, cache_coordinates=True, group_by_cell=True,
                max_cache_bytes=64*1024**2):
        """Cache assignment, local coordinates and cell groups for repeated use.

        ``threads=0`` selects up to eight CPU workers; one is the default.
        Coordinates and grouping share ``max_cache_bytes`` (default 64 MiB),
        excluding original points/IDs and temporary evaluation workspace.
        Grouping takes priority; features that do not fit are omitted safely.
        Set the budget to zero for assignment-only preparation. The two boolean
        flags independently disable coordinate caching or grouped evaluation.
        Accepts existing prepared points to refresh caches without reassignment.
        Adding, moving or reordering anchors requires preparing again.
        """
        return PreparedPoints._build(self, x, threads, cache_coordinates, group_by_cell, max_cache_bytes)

    def to_gpu(self):
        """Upload a snapshot for optional CUDA evaluation (requires CuPy)."""
        from .cuda import CudaSROM
        return CudaSROM(self)

    def _predict_assigned(self, x, ids, *, prefixes=False, threads=1):
        shape = (len(x), int(np.max(self.orders))+1) if prefixes else (len(x),)
        out = np.empty(shape, dtype=np.float64)
        function = _core.predict_assigned_orders_into if prefixes else _core.predict_assigned_into
        function(self._atlas, x, out, self.make_scratch(), ids, None, _threads(threads))
        return out

    def _predict_cell(self, x, cell, *, prefixes=False, threads=1):
        """Internal sampler path: these points have already been assigned to cell. Points beyond the cap are
        evaluated at their clamped point, which may lie in another cell."""
        x = _queries(self, x)
        clamped = _clamp(self, x)
        out = self._predict_assigned(x, np.full(len(x), cell, dtype=np.uintp), prefixes=prefixes, threads=threads)
        if clamped is not x:
            moved = np.flatnonzero(np.any(clamped != x, axis=1))
            points = np.ascontiguousarray(clamped[moved])
            values = np.empty((len(moved),)+out.shape[1:], dtype=np.float64)
            function = _core.predict_orders_into if prefixes else _core.predict_into
            function(self._atlas, points, values, self.make_scratch(), None, None, _threads(threads))
            out[moved] = values
        return out

    def predict_into(self, x, output, *, scratch=None, cell_ids=None, squared_distances=None, threads=1):
        """Native contiguous buffers only. On failure, output may be partially written.

        Optional cell_ids uses np.uintp. Output, scratch, queries and diagnostics
        must not overlap. Supply scratch to avoid its per-batch allocation.
        """
        threads = _threads(threads)
        if isinstance(x, PreparedPoints):
            if squared_distances is not None:
                raise ValueError("distance output requires ordinary queries; prepared points do not cache distances")
            if cell_ids is not None:
                raise ValueError("use prepared.cell_ids instead of a cell_ids output for prepared queries")
            return x._predict_into(self, output, scratch=scratch, threads=threads)
        if scratch is None:
            scratch = self.make_scratch()
        if self.distribution is not None:
            points = np.asarray(x)
            if points.ndim != 2 or points.shape[1] != self.dimension:
                raise ValueError("queries must have shape (n, dimension)")
            if not np.all(self.distribution.contains(points)):
                raise ValueError("query is nonfinite or outside the declared input support")
            x = _clamp(self, np.ascontiguousarray(points, dtype=np.float64))
        _core.predict_into(self._atlas, x, output, scratch, cell_ids, squared_distances, threads)
        return output

    def predict(self, x, *, return_cells=False, threads=1):
        if isinstance(x, PreparedPoints):
            out = x._predict_into(self, np.empty(len(x), dtype=np.float64), threads=threads)
            return (out, x.cell_ids) if return_cells else out
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError("queries must have shape (n, dimension)")
        out = np.empty(len(x), dtype=np.float64)
        ids = np.empty(len(x), dtype=np.uintp) if return_cells else None
        self.predict_into(x, out, cell_ids=ids, threads=threads)
        return (out, ids) if return_cells else out

    def predict_truncations(self, x, *, return_cells=False, threads=1):
        """Every Taylor truncation at each query, shape (n_queries, max(orders)+1).

        Column p holds T[k, min(p, P_k)](x) for the selected cell k, so band m of
        that cell is column m minus column m-1. Lookup and support checks match
        ``predict``; the last used column equals ``predict``.
        """
        if isinstance(x, PreparedPoints):
            out = x._predict_into(self, np.empty((len(x), int(np.max(self.orders))+1)),
                                  prefixes=True, threads=threads)
            return (out, x.cell_ids) if return_cells else out
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError("queries must have shape (n, dimension)")
        if self.distribution is not None and not np.all(self.distribution.contains(x)):
            raise ValueError("query is nonfinite or outside the declared input support")
        x = _clamp(self, x)
        out = np.empty((len(x), int(np.max(self.orders))+1), dtype=np.float64)
        ids = np.empty(len(x), dtype=np.uintp) if return_cells else None
        _core.predict_orders_into(self._atlas, x, out, self.make_scratch(), ids, None, _threads(threads))
        return (out, ids) if return_cells else out

    def sobol_indices(self, *, n_samples=16384, seed=0, estimator="pick_freeze", sampler="iid",
                      replicates=None, batch_rows=8192, threads=1, backend="cpu", lookup="auto"):
        """First-order and total Sobol indices of this surrogate under its input law.

        The scheme follows the law automatically. Independent laws use the
        Saltelli pick-freeze design (``n_samples*(d+2)`` evaluations); correlated
        multivariate normals use exact conditional partners and give
        dependent-input indices (``n_samples*(2d+2)`` evaluations), which need not
        sum to one. Other dependent laws are rejected. First order uses the Janon
        estimator and total the Jansen estimator; standard errors come from the
        delta method, or from the spread of ``replicates`` independent runs.

        ``sampler="rqmc"`` uses scrambled Sobol' points (``n_samples`` a power of
        two, 8 scrambles by default). ``estimator="rank"`` gives first-order indices
        only, from ``n_samples`` evaluations of one joint sample, for any law.
        ``backend="cuda"`` evaluates on the GPU (requires CuPy). On the CPU, partners
        that differ from a base sample in one column (or, for correlated Gaussians,
        move along one direction) find their cells in O(anchors) from the base
        sample's distances, with assignments identical to full lookup
        (``lookup="auto"``; ``"full"`` disables it). The IID sample does not depend on
        ``batch_rows``. The original model is never called; indices describe the
        surrogate.
        """
        from .sensitivity import sobol_indices
        return sobol_indices(self, n_samples=n_samples, seed=seed, estimator=estimator, sampler=sampler,
                             replicates=replicates, batch_rows=batch_rows, threads=threads, backend=backend,
                             lookup=lookup)

    def shapley_effects(self, *, n_permutations=2048, seed=0, n_outer=None, n_inner=3, n_variance=65536,
                        exact_permutations=False, batch_rows=8192, threads=1, backend="cpu"):
        """Shapley effects of this surrogate under its input law, normalized to sum to one.

        Shapley effects share Var(Y) among the inputs, including interaction and
        dependence contributions, with the cost ``c(J) = E[Var(Y | X_-J)]``. They are
        defined for independent laws and multivariate normals, which have exact
        conditional sampling; other dependent laws are rejected.

        The default Song-Nelson-Staum estimator walks ``n_permutations`` random
        permutations (rounded up to whole blocks of d rotations, ``n_outer=1``,
        ``n_inner=3``), costing ``n_permutations (d-1) n_inner`` evaluations.
        ``exact_permutations=True`` (at most 12 inputs) instead estimates every
        subset with ``n_outer`` outer draws of the fixed inputs and ``n_inner``
        conditional draws each, which is equivalent to all permutations; by default
        ``n_outer`` then matches the random-permutation budget. At equal budgets
        the random permutations were as accurate or better. ``Var(Y)`` comes from
        ``n_variance`` separate IID draws. Standard errors combine the spread over
        rotation blocks (or outer draws) with the variance's delta-method error.
        The original model is never called.
        """
        from .sensitivity import shapley_effects
        return shapley_effects(self, n_permutations=n_permutations, seed=seed, n_outer=n_outer, n_inner=n_inner,
                               n_variance=n_variance, exact_permutations=exact_permutations,
                               batch_rows=batch_rows, threads=threads, backend=backend)

    def validate(self, model, *, max_model_evaluations, seed=0, cells=None, batch_size=64, confidence=0.95,
                 orders=(1, 2), tolerance=None, tolerance_level=0.95, relative=False, max_rejection_draws=10**7,
                 threads=1):
        """Compare the surrogate with the original model at fresh points, within an explicit budget.

        Values come from ``model.values(x)``, else order-0 jets (the value, with no
        derivative work), else ``model(x)``. At most ``max_model_evaluations``
        points are sent, in batches of ``batch_size``; a non-finite value fails
        its point and an exception fails its batch. Failed points are recorded,
        never replaced, and make the status ``"incomplete"``.

        Points are IID from the input law, or with ``cells`` from the law
        conditioned on those cells (rejection on cheap cell lookups, at most
        ``max_rejection_draws`` draws); targeted metrics are conditional on those
        cells. The ``ValidationReport`` gives bias and RMSE with intervals,
        normalized RMSE, Q^2, absolute-error quantiles with exact intervals, the
        sampled maximum, paired moment differences, per-cell errors, and
        ``order_rmse``: the RMSE of every Taylor truncation (no extra model cost),
        which shows whether a higher order would help. Surrogate errors are often
        heavy-tailed, so ``rmse_dominated`` flags an RMSE resting on a few points.
        ``tolerance`` (absolute, or relative to the model's standard deviation)
        asks whether at least ``tolerance_level`` of points have ``|error| <=
        tolerance``, judged "met", "not_met", or "inconclusive" from an exact
        binomial interval, valid for any error distribution. The surrogate is
        never modified; reusing these points for construction makes them
        construction data.
        """
        from .validation import validate
        return validate(self, model, max_model_evaluations=max_model_evaluations, seed=seed, cells=cells,
                        batch_size=batch_size, confidence=confidence, orders=orders, tolerance=tolerance,
                        tolerance_level=tolerance_level, relative=relative, max_rejection_draws=max_rejection_draws,
                        threads=threads)

    def output_distribution(self, n_samples=100000, *, thresholds=None,
                            probabilities=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99), confidence=0.95, seed=1,
                            sampler="iid", replicates=None, batch_size=8192, threads=1, backend="cpu",
                            keep_sample=True):
        """Output CDF values at ``thresholds`` and quantiles at ``probabilities``, with intervals.

        ``sampler="iid"`` (default) keeps and sorts ``n_samples`` outputs: quantiles
        are inverse-CDF order statistics (exact at atoms, no interpolation), CDF
        values get Clopper-Pearson intervals, quantiles distribution-free
        order-statistic intervals (an end beyond the sample is -inf or +inf), and
        ``band`` is the DKW half-width for the whole CDF. ``sampler="rqmc"`` uses
        ``replicates`` scrambles (default 8) of ``n_samples`` scrambled Sobol' points
        (a power of two): replicate t-intervals with half-width at least
        ``1/n_samples``, inverted for quantiles. The sample does not depend on
        ``batch_size`` or ``threads``.

        ``diagnostics["tail_cells"]`` lists, for the outermost requested levels
        below and above the median, the cells holding the sample points beyond
        those quantiles, with their orders and, after ``StagedOrder``, their
        statuses. Intervals cover integration error, not surrogate error, which
        is largest in tail cells. With ``keep_sample``, ``cdf_at`` and
        ``quantile_at`` answer other levels later. The original model is never
        called.
        """
        from .output import output_distribution
        return output_distribution(self, n_samples, thresholds=thresholds, probabilities=probabilities,
                                   confidence=confidence, seed=seed, sampler=sampler, replicates=replicates,
                                   batch_size=batch_size, threads=threads, backend=backend, keep_sample=keep_sample)

    def moments(self, *, n_samples=100000, orders=(1, 2), seed=1, batch_size=8192, sampler="iid",
                allocation="neyman", pilot_samples=None, min_cell_draws=32, defensive_fraction=0.2,
                local_scale=1.0, threads=1):
        """Raw output moments, mean, and variance of the surrogate under the input law.

        ``sampler="iid"`` (default) draws the joint law directly: a stable
        centered streaming variance (denominator N) and cell counts summing to N.

        ``sampler="stratified"`` draws each Voronoi cell from its own defensive
        importance-sampling proposal and sums per-cell weighted estimates; it helps
        mainly for statistics dominated by rare cells. ``n_samples`` final draws
        are allocated across cells by ``allocation`` ("neyman", "proportional",
        or "equal"), each cell getting at least ``min_cell_draws``; a separate
        pilot of ``pilot_samples`` draws
        (default ``max(32*n_cells, n_samples//10)``) sets the allocation and the
        variance shift. Standard errors add in quadrature across cells; the
        variance uses a shift near the mean and a delta-method standard error.
        ``cell_counts`` then holds in-cell draws per cell, and ``diagnostics`` the
        allocation, cell masses, and sampler checks.

        Fitted SROM probabilities never weight these draws. Standard errors
        describe integration uncertainty, not surrogate approximation error.
        """
        threads = _threads(threads)
        if self.distribution is None:
            raise ValueError("moments require a declared input distribution")
        n_samples = _integer(n_samples, "n_samples", 2)
        batch_size = _integer(batch_size, "batch_size")
        orders = tuple(_integer(q, "moment order", 0) for q in orders)
        if not orders or len(set(orders)) != len(orders):
            raise ValueError("moment orders must be nonempty and distinct")
        points = getattr(self.distribution, "points", None)    # an Empirical law: exact averages over its points
        if points is not None:
            if sampler != "iid":
                raise ValueError("an Empirical distribution has no density for cell-stratified sampling: its "
                                 "moments are exact averages over its points (keep the default sampler)")
            n_samples = len(points)
        if sampler == "stratified":
            return self._stratified_moments(n_samples, orders, seed, batch_size, allocation, pilot_samples,
                                            min_cell_draws, defensive_fraction, local_scale, threads)
        if sampler != "iid":
            raise ValueError("sampler must be 'stratified' or 'iid'")
        rng = np.random.default_rng(seed)
        mean = m2 = 0.
        count = 0
        sums = {q: 0. for q in orders}
        squares = {q: 0. for q in orders}
        cells = np.zeros(len(self.input_srom.support), dtype=np.int64)
        scratch = self.make_scratch()
        while count < n_samples:
            n = min(batch_size, n_samples-count)
            x = np.ascontiguousarray(self.distribution.sample(n, rng) if points is None else points[count:count+n])
            y = np.empty(n)
            ids = np.empty(n, dtype=np.uintp)
            self.predict_into(x, y, scratch=scratch, cell_ids=ids, threads=threads)
            batch_mean = float(y.mean())
            delta = batch_mean-mean
            m2 += float(np.sum((y-batch_mean)**2)) + delta*delta*count*n/(count+n)
            mean += delta*n/(count+n)
            count += n
            with np.errstate(over="raise", invalid="raise"):
                for q in orders:
                    sums[q] += float(np.sum(y**q))
                    squares[q] += float(np.sum(y**(2*q)))
            cells += np.bincount(ids.astype(np.intp), minlength=len(cells))
        if not np.isfinite([mean,m2,*sums.values(),*squares.values()]).all():
            raise FloatingPointError("nonfinite moment accumulation")
        cells.setflags(write=False)
        raw = {q: value/count for q, value in sums.items()}
        raw_se = {q: float(np.sqrt(max(squares[q]-count*raw[q]**2, 0.)/(count-1)/count)) for q in orders}
        return MomentEstimate(count, raw, mean, m2/count, float(np.sqrt(m2/(count-1)/count)), cells, seed,
                              batch_size, "iid" if points is None else "points", raw_se)

    def _stratified_moments(self, n_samples, orders, seed, batch_size, allocation, pilot_samples,
                            min_cell_draws, defensive_fraction, local_scale, threads):
        n = len(self.orders)
        if allocation not in ("neyman", "proportional", "equal"):
            raise ValueError("allocation must be 'neyman', 'proportional', or 'equal'")
        minimum = _integer(min_cell_draws, "min_cell_draws", 2)
        if n_samples < n*minimum:
            raise ValueError(f"n_samples must be at least n_cells*min_cell_draws = {n*minimum}")
        pilot_samples = (max(32*n, n_samples//10) if pilot_samples is None
                         else _integer(pilot_samples, "pilot_samples", 2*n))
        options = {"defensive_fraction": defensive_fraction, "local_scale": local_scale,
                   "seed": _integer(seed, "seed", 0), "batch_size": batch_size, "threads": threads}
        # An independent pilot stream fixes the variance shift and the allocation, so
        # the estimates below use fresh draws that these choices cannot bias.
        pilot = cell_sampler(self, "stratified", stream=1, **options)
        pilot.grow(range(n), max(2, ceil(pilot_samples/n)))
        pilot_values = [self._predict_cell(pilot.points(k), k, threads=threads) for k in range(n)]

        def pilot_total(h):
            return sum(pilot.estimate(k, h(v))[0] for k, v in enumerate(pilot_values))
        # Control constants: cell masses sum to exactly one, so c + sum_k I_k[h - c]
        # is unbiased for E[h] and mass noise multiplies only h - c.
        shift = pilot_total(lambda v: v)
        spread_ref = pilot_total(lambda v: (v-shift)**2)
        references = {q: pilot_total(lambda v, q=q: v**q) for q in orders}
        if allocation == "neyman":  # n_k proportional to the spread of the controlled second-moment observations
            second = pilot_total(lambda v: v**2)
            shares = [pilot.estimate(k, v**2-second)[1]*np.sqrt(pilot.draws(k)) for k, v in enumerate(pilot_values)]
        elif allocation == "proportional":
            shares = [max(pilot.mass(k)[0], 0.) for k in range(n)]
        else:
            shares = [1.]*n
        shares = np.nan_to_num(np.asarray(shares, dtype=float), nan=0., posinf=0.)
        if shares.sum() <= 0:
            shares = np.ones(n)
        exact = (n_samples-n*minimum)*shares/shares.sum()
        draws = minimum+np.floor(exact).astype(np.int64)
        leftover = n_samples-int(draws.sum())
        draws[np.argsort(-(exact-np.floor(exact)), kind="stable")[:leftover]] += 1  # largest remainder
        sampler = cell_sampler(self, "stratified", stream=0, **options)
        raw = {q: (1. if q == 0 else references[q]) for q in orders}
        raw_var = {q: 0. for q in orders}
        mean, mean_var, spread = shift, 0., spread_ref
        per_cell = []
        for k in range(n):
            sampler.grow([k], int(draws[k]))
            y = self._predict_cell(sampler.points(k), k, threads=threads)
            with np.errstate(over="raise", invalid="raise"):
                for q in orders:
                    if q:  # E[T^0] = 1 exactly
                        value, se = sampler.estimate(k, y**q-references[q])
                        raw[q] += value
                        raw_var[q] += se*se
                value, se = sampler.estimate(k, y-shift)
                mean += value
                mean_var += se*se
                spread += sampler.estimate(k, (y-shift)**2-spread_ref)[0]
            per_cell.append(y)
        offset = mean-shift
        variance = spread-offset*offset
        # Delta method: linearized per-draw observation ((y-c)^2 - s) - 2 (mean-c) (y-c).
        variance_se = np.sqrt(sum(sampler.estimate(k, (y-shift)**2-spread_ref-2*offset*(y-shift))[1]**2
                                  for k, y in enumerate(per_cell)))
        if not np.isfinite([mean, variance, *raw.values(), *raw_var.values()]).all():
            raise FloatingPointError("nonfinite moment accumulation")
        cells = np.array([len(sampler.points(k)) for k in range(n)], dtype=np.int64)
        cells.setflags(write=False)
        diagnostics = {"allocation": allocation, "draws_per_cell": draws.tolist(), "min_cell_draws": minimum,
                       "pilot_samples": int(pilot.total_draws), "control_mean": shift,
                       "control_spread": spread_ref, "control_raw_moments": references, **sampler.diagnostics()}
        return MomentEstimate(int(draws.sum()), raw, mean, variance, float(np.sqrt(mean_var)), cells, seed,
                              batch_size, "stratified", {q: float(np.sqrt(v)) for q, v in raw_var.items()},
                              float(variance_se), diagnostics)
