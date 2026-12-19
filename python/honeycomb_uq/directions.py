"""Budgeted local input-covariance direction selection on a fixed partition."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from . import _core
from .optimizer import InputSROM, _integer


def _frozen(array, dtype=None):
    value = np.array(array, dtype=dtype, order='C', copy=True)
    value.setflags(write=False)
    return value


class DirectionSelectionError(ValueError):
    """Unresolved cells after the geometry budget; diagnostics remain available."""
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        self.unresolved_cells = tuple(row['cell_id'] for row in diagnostics['cells']
                                      if row['status'] == 'unresolved')
        reasons = ', '.join(f"{row['cell_id']} ({row['pca_status']})" for row in diagnostics['cells']
                            if row['status'] == 'unresolved')
        super().__init__(f"local PCA unresolved at cells {reasons}; supply explicit fallback_directions "
                         "or revise geometry sampling/rank settings; no response model was evaluated")


@dataclass(frozen=True)
class DirectionSelection:
    """Frozen bases and geometry statistics tied to the original ordered anchors.

    ``diagnostics`` records work, cell status, retained variance, and mean-offset
    loss. It contains mutable reporting data; basis/statistic arrays are read-only.
    Empty-cell means/eigenvalues are NaN rather than invented population estimates.
    """
    support: np.ndarray
    bases: tuple
    counts: np.ndarray
    means: np.ndarray
    eigenvalues: np.ndarray
    diagnostics: dict
    lookup_weights: np.ndarray | None = None

    @property
    def ranks(self):
        return _frozen([b.shape[1] for b in self.bases], np.uintp)

    def for_input(self, input_srom, lookup_weights=None):
        """Reject reuse after moving or reordering any anchor, or under another cell metric."""
        if not isinstance(input_srom, InputSROM) or not np.array_equal(input_srom.support, self.support):
            raise ValueError('selected directions belong to a different ordered set of anchors')
        a, b = self.lookup_weights, lookup_weights
        if not ((a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))):
            raise ValueError('selected directions were estimated under a different cell metric')
        return self.bases


@dataclass(frozen=True)
class LocalPCA:
    """Select per-cell bases from centered conditional input covariance.

    Draw a separate joint-law geometry stream, with bounded sample count and
    dense covariance storage. Initial sampling expands only if a cell is
    unresolved. ``variance_fraction`` is an empirical input-spread target, not
    an output-error tolerance. ``tie_rtol`` recognizes numerical/near spectral
    ties; it is not a statistical eigenvalue-confidence test.

    ``fallback_directions`` is an explicit shared basis, one basis per anchor,
    or a dictionary from anchor ID to basis. It is used only after the budget is
    exhausted for unresolved cells. No implicit full-rank fallback is applied.
    """
    variance_fraction: float = .99
    min_directions: int = 1
    max_directions: int | None = None
    geometry_samples: int = 4096
    max_geometry_samples: int = 65536
    min_cell_samples: int = 32
    batch_size: int = 8192
    seed: int = 701
    tie_rtol: float = 1e-3
    trace_atol: float = 0.
    max_covariance_bytes: int = 256*1024**2
    fallback_directions: object = None

    def _settings(self, d):
        fraction = float(self.variance_fraction)
        if not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError('variance_fraction must lie in (0,1]')
        minimum = _integer(self.min_directions, 'min_directions')
        maximum = d if self.max_directions is None else _integer(self.max_directions, 'max_directions')
        if not minimum <= maximum <= d:
            raise ValueError('require 1 <= min_directions <= max_directions <= dimension')
        initial = _integer(self.geometry_samples, 'geometry_samples')
        budget = _integer(self.max_geometry_samples, 'max_geometry_samples')
        if budget < initial or budget > np.iinfo(np.int64).max:
            raise ValueError('max_geometry_samples must be >= geometry_samples and fit int64')
        occupancy = max(_integer(self.min_cell_samples, 'min_cell_samples', 2), d+1)
        batch = _integer(self.batch_size, 'batch_size')
        seed = _integer(self.seed, 'seed', 0)
        storage = _integer(self.max_covariance_bytes, 'max_covariance_bytes')
        if not np.isfinite(self.tie_rtol) or not 0 <= self.tie_rtol < 1:
            raise ValueError('tie_rtol must lie in [0,1)')
        if not np.isfinite(self.trace_atol) or self.trace_atol < 0:
            raise ValueError('trace_atol must be finite and nonnegative')
        return fraction, minimum, maximum, initial, budget, occupancy, batch, seed, storage

    def _fallbacks(self, n, d, minimum, maximum):
        # Reuse the same SVD rank/conditioning contract as supplied SROM bases.
        from .surrogate import _bases
        supplied = self.fallback_directions
        if supplied is None:
            return {}
        if isinstance(supplied, dict):
            result = {}
            for k, basis in supplied.items():
                k = _integer(k, 'fallback anchor ID', 0)
                if k >= n:
                    raise ValueError('fallback anchor ID outside support')
                result[k] = _bases(basis, 1, d, 1e10)[0][0]
        else:
            result = dict(enumerate(_bases(supplied, n, d, 1e10)[0]))
        if any(not minimum <= b.shape[1] <= maximum for b in result.values()):
            raise ValueError('explicit fallback ranks must respect min_directions/max_directions')
        return result

    def select(self, input_srom, distribution, *, metric="standardized"):
        """Sample geometry and return a DirectionSelection, or raise with diagnostics.

        Cells, covariances, and eigenvectors are computed in the cell metric
        (standardized by default, see ``lookup_weights``), so inputs in large units do
        not dominate; bases are returned in physical coordinates.
        """
        started = perf_counter()
        if not isinstance(input_srom, InputSROM):
            raise TypeError('input_srom must be an InputSROM')
        n, d = input_srom.support.shape
        fraction, minimum, maximum, initial, budget, occupancy, batch, seed, storage = self._settings(d)
        if distribution is None or distribution.dimension != d:
            raise ValueError('local PCA requires a matching joint input distribution')
        if not np.all(distribution.contains(input_srom.support)):
            raise ValueError('anchors lie outside the geometry distribution support')
        if len(np.unique(input_srom.support,axis=0)) != n:
            raise ValueError('duplicate anchors cannot define a local PCA partition')
        covariance_bytes = n*d*d*8
        if covariance_bytes > storage:
            raise ValueError(f'local PCA covariance storage {covariance_bytes} exceeds max_covariance_bytes={storage}; no samples drawn')
        fallbacks = self._fallbacks(n,d,minimum,maximum)
        from .surrogate import lookup_weights
        weights, metric_description = lookup_weights(metric, distribution, d)
        # Reuse exactly the predictor's distance accumulation, tie convention, and cell metric.
        atlas = _core.make_cell_atlas_rows(input_srom.support, np.full(n, d, dtype=np.uintp), np.zeros(n, dtype=np.uintp),
                                           [np.zeros(1)]*n, np.empty(0), 1, weights)
        scale = (lambda v: v) if weights is None else (lambda v: v*weights)
        counts, means, scatter = np.zeros(n,dtype=np.int64), np.zeros((n,d)), np.zeros((n,d,d))
        rng = np.random.default_rng(seed)
        total, target, rounds, eigensolves = 0, initial, [], 0
        sampling_seconds = covariance_seconds = eigensolve_seconds = 0.
        while True:
            while total < target:
                amount = min(batch,target-total)
                stamp = perf_counter()
                x = np.ascontiguousarray(distribution.sample(amount,rng),dtype=np.float64)
                if x.shape != (amount,d) or not np.isfinite(x).all() or not np.all(distribution.contains(x)):
                    raise ValueError('geometry sampler returned invalid joint-law samples')
                ids = np.empty(amount,dtype=np.uintp)
                _core.assign_into(atlas,x,ids)
                sampling_seconds += perf_counter()-stamp
                stamp = perf_counter()
                permutation = np.argsort(ids,kind='stable')
                grouped = scale(x)[permutation]     # covariance in cell-metric coordinates
                local_counts = np.bincount(ids.astype(np.intp),minlength=n)
                offsets = np.r_[0,np.cumsum(local_counts)]
                with np.errstate(over='raise',invalid='raise',divide='raise'):
                    for k in np.flatnonzero(local_counts):
                        points = grouped[offsets[k]:offsets[k+1]]
                        nb, old = len(points), int(counts[k])
                        # Center before averaging to avoid summing a large physical offset.
                        shifted = points-points[0]
                        shift_mean = shifted.mean(axis=0)
                        mean = points[0]+shift_mean
                        centered = shifted-shift_mean
                        m2 = centered.T @ centered
                        if old == 0:
                            scatter[k] = m2
                            means[k] = mean
                        else:
                            delta = mean-means[k]
                            scatter[k] += m2 + np.outer(delta,delta)*(old*nb/(old+nb))
                            means[k] += delta*(nb/(old+nb))
                        counts[k] += nb
                covariance_seconds += perf_counter()-stamp
                total += amount
            stamp = perf_counter()
            bases, rows, eigenvalues = [], [], np.full((n,d),np.nan)
            for k in range(n):
                covariance = scatter[k]/(int(counts[k])-1) if counts[k] > 1 else None
                basis, row, values = self._choose(covariance,int(counts[k]),d,occupancy,minimum,maximum,fraction)
                eigensolves += int(values is not None)
                if values is not None: eigenvalues[k] = values
                row.update(cell_id=k, samples=int(counts[k]), empirical_mass=float(counts[k]/total))
                bases.append(basis); rows.append(row)
            eigensolve_seconds += perf_counter()-stamp
            unresolved = [k for k,b in enumerate(bases) if b is None]
            rounds.append({'samples':total,'unresolved_cells':unresolved})
            if not unresolved or total == budget:
                break
            target = min(budget,max(total+batch,2*total))
        for k, row in enumerate(rows):
            row['fallback_used'] = False
            if bases[k] is None and k in fallbacks:
                bases[k] = scale(fallbacks[k].T).T     # supplied physically; measured in the metric
                row.update(status='fallback',fallback_used=True,rank=bases[k].shape[1])
            if bases[k] is not None:
                b = bases[k]
                # QR supports explicitly supplied nonorthonormal fallback bases too.
                q, _ = np.linalg.qr(b,mode='reduced')
                if counts[k] > 1:
                    cov = scatter[k]/(int(counts[k])-1)
                    trace = float(np.trace(cov))
                    retained = float(np.trace(q.T @ cov @ q)/trace) if trace > self.trace_atol else None
                    if retained is not None: retained = float(np.clip(retained,0,1))
                    row['retained_variance_fraction'] = retained
                    row['variance_target_reached'] = bool(retained is not None and retained+8*np.finfo(float).eps >= fraction)
                if counts[k]:
                    offset = means[k]-scale(input_srom.support[k])
                    discarded = offset-q @ (q.T @ offset)
                    row['discarded_mean_offset'] = discarded.tolist()
                    # hypot avoids squaring a large but representable displacement.
                    norm = float(np.hypot.reduce(discarded))
                    if not np.isfinite(norm):
                        raise FloatingPointError('nonfinite discarded anchor-to-cell-mean displacement')
                    row['discarded_mean_offset_norm'] = norm
            row.setdefault('discarded_mean_offset',None)
            row.setdefault('discarded_mean_offset_norm',None)
        diagnostics = {
            'method':'local_pca', 'samples':total,'seed':seed,'batch_size':batch,
            'geometry_samples':initial,'max_geometry_samples':budget,
            'min_cell_samples':occupancy,'requested_min_cell_samples':int(self.min_cell_samples),
            'variance_fraction':fraction,'min_directions':minimum,'max_directions':maximum,
            'tie_rtol':float(self.tie_rtol),'trace_atol':float(self.trace_atol),
            'covariance_bytes':covariance_bytes,'max_covariance_bytes':storage,
            'covariance_ddof':1,'rounds':rounds,'cells':rows,
            'geometry_sampling_and_assignment_seconds':sampling_seconds,
            'covariance_accumulation_seconds':covariance_seconds,
            'eigensolve_seconds':eigensolve_seconds,'eigensolves':eigensolves,
            'elapsed_seconds':perf_counter()-started,'model_evaluations':0,
            'lookup_metric':metric_description,
        }
        if any(b is None for b in bases):
            raise DirectionSelectionError(diagnostics)
        means[counts==0] = np.nan
        if weights is not None:   # back to physical coordinates: x = z / w
            bases = [fallbacks[k] if rows[k]['fallback_used'] else b/weights[:, None] for k, b in enumerate(bases)]
            means = means/weights
        return DirectionSelection(_frozen(input_srom.support),tuple(_frozen(b) for b in bases),
                                  _frozen(counts),_frozen(means),_frozen(eigenvalues),diagnostics,
                                  None if weights is None else _frozen(weights))

    def _choose(self, covariance, count, d, occupancy, minimum, maximum, fraction):
        row = {'status':'unresolved','pca_status':'insufficient_samples', 'rank':None,
               'covariance_rank':None,'required_rank':None,'cluster_expanded':False,
               'retained_variance_fraction':None,'variance_target_reached':False}
        if count < occupancy:
            return None,row,None
        values, vectors = np.linalg.eigh(covariance)
        values, vectors = values[::-1], vectors[:,::-1]
        if not np.isfinite(values).all() or not np.isfinite(vectors).all():
            raise FloatingPointError('nonfinite local covariance eigensystem')
        numerical_tolerance = np.finfo(float).eps*d*max(abs(values[0]),abs(values[-1]))
        if values[-1] < -32*numerical_tolerance:
            row['pca_status'] = 'non_psd_covariance'
            return None,row,values
        values = np.maximum(values,0.)
        row['covariance_rank'] = int(np.sum(values>numerical_tolerance))
        trace = float(values.sum())
        if not np.isfinite(trace):
            raise FloatingPointError('nonfinite local covariance trace')
        if trace <= self.trace_atol:
            row['pca_status'] = 'zero_trace'
            return None,row,values
        if row['covariance_rank'] < d:
            row['pca_status'] = 'rank_deficient_covariance'
            return None,row,values
        explained = np.cumsum(values)/trace
        explained[-1] = 1.
        required = int(np.searchsorted(explained,fraction))+1
        rank = min(maximum,max(minimum,required))
        row['required_rank'] = required
        initial_rank = rank
        while rank < d and values[rank-1]-values[rank] <= self.tie_rtol*max(values[rank-1],values[rank]):
            rank += 1
        if rank > maximum:
            row['pca_status'] = 'ambiguous_cutoff_at_rank_cap'
            return None,row,values
        row.update(rank=rank,cluster_expanded=rank>initial_rank,
                   status='rank_capped' if required>maximum else 'selected',
                   pca_status='rank_capped' if required>maximum else 'selected')
        basis = vectors[:,:rank].copy()
        # Largest-magnitude entry in each eigenvector is positive (stable first tie).
        for j in range(rank):
            if basis[np.argmax(abs(basis[:,j])),j] < 0: basis[:,j] *= -1
        row['retained_variance_fraction'] = float(explained[rank-1])
        row['variance_target_reached'] = bool(explained[rank-1]+8*np.finfo(float).eps >= fraction)
        return basis,row,values


def _gradient_source(model, d):
    """Gradients from order-1 full jets when the provider has them, else from order-1 directional
    jets along blocks of coordinate directions (the largest rank the provider accepts)."""
    if callable(getattr(model, "jets", None)):
        try:
            if callable(getattr(model, "preflight", None)):
                model.preflight(d, 1)
            return "full jets", d
        except ValueError:
            pass
    if callable(getattr(model, "directional_jets", None)):
        for rank in range(min(d, 64), 0, -1):
            try:
                if callable(getattr(model, "preflight_directional", None)):
                    model.preflight_directional(d, rank, 1)
                return "directional jets", rank
            except ValueError:
                continue
    raise TypeError("active subspaces need order-1 jets: a provider with jets or directional_jets")


def _gradients(model, x, source, block):
    """Physical gradients and response values at the rows of x, and the number of jet requests made."""
    n, d = x.shape
    if source == "full jets":
        jets = np.asarray(model.jets(x, 1), dtype=float)
        return jets[:, 1:d+1], jets[:, 0], n
    gradient = np.empty((n, d))
    values = None
    eye = np.eye(d)
    requests = 0
    for start in range(0, d, block):
        width = min(block, d-start)
        columns = eye[:, start:start+width]
        bases = np.broadcast_to(columns, (n, d, width)).copy()
        jets = np.asarray(model.directional_jets(x, bases, 1), dtype=float)
        gradient[:, start:start+width] = jets[:, 1:width+1]
        if values is None:
            values = jets[:, 0].copy()
        requests += n
    return gradient, values, requests


def _poincare_constant(distribution, weights):
    """Poincare constant of the input law in metric coordinates z = w x, and whether the floor
    bound built on it is rigorous.

    For Gaussian laws (independent normals or MultivariateNormal) the conditional law of the
    inactive coordinates given the active ones is Gaussian with covariance below the largest
    eigenvalue of the metric-coordinate covariance, so that eigenvalue gives the bound of
    Constantine, Dow, and Wang (2014) exactly. Other laws use their largest metric-coordinate
    variance, the Gaussian analogue, and the bound is only indicative (a lognormal input has no
    finite Poincare constant at all)."""
    from .distributions import Independent, MultivariateNormal, Normal
    d = distribution.dimension
    w = np.ones(d) if weights is None else np.asarray(weights, dtype=float)
    if isinstance(distribution, MultivariateNormal):
        covariance = np.asarray(distribution.covariance, dtype=float)*np.outer(w, w)
        return float(np.linalg.eigvalsh(covariance)[-1]), "rigorous"
    marginals = getattr(distribution, "marginals", None)
    if marginals is not None:
        laws = distribution._laws if isinstance(distribution, Independent) else (m.scipy for m in marginals)
        variances = np.array([law.var() for law in laws], dtype=float)*w**2
        gaussian = all(isinstance(m, Normal) for m in marginals)
        return float(variances.max()), "rigorous" if gaussian else "indicative"
    moments = distribution.raw_moments([1, 2])
    variances = np.maximum(moments[:, 1]-moments[:, 0]**2, 0.)*w**2
    return float(variances.max()), "indicative"


@dataclass(frozen=True)
class ActiveSubspace:
    """Response-driven directions: the dominant eigenvectors of ``C = E[grad f grad f^T]``.

    Gradients come from order-1 jets of the model at ``gradient_samples`` IID points
    of the input law (full jets when available, otherwise directional jets along
    blocks of coordinate directions), so these directions see the response, not
    only the input law: an isotropic input with a ridge-like response has a
    low-dimensional active subspace that input PCA cannot find. Gradients are taken
    in the cell metric (standardized by default), ``grad_z f = grad_x f / w``, and the
    bases are returned in physical coordinates (``V/w``), consistent with the metric
    projection of directional cells. One global basis serves every cell; per-cell active
    subspaces are planned (UQ_DESIGN.md, "Two uses of directional derivatives").
    ``max_model_evaluations`` bounds the jet requests (points times blocks) and is
    checked before any model call.

    No function of the r coordinates ``V_r^T z`` can beat the conditional-expectation floor,
    ``E[(f - E[f | V_r^T z])^2]^(1/2)``, and the Poincare bound
    ``E[(f - E[f | V_r^T z])^2] <= C_P sum_{j>r} lambda_j`` bounds it from the
    eigenvalues: ``diagnostics["predicted_floor"][r-1]`` is ``sqrt(C_P sum_{j>r}
    lambda_j) / std(f)`` for every rank r, with ``std(f)`` from the response values that
    the order-1 jets already contain (no extra model calls). The bound is rigorous for
    Gaussian laws and indicative otherwise (``diagnostics["floor_bound"]``). The floor
    scales like the square root of the unexplained gradient energy, so 99% of the
    energy can still leave a floor near 10%. A surrogate whose anchors lie on the subspace
    through the mean reproduces the model with the other directions frozen at the mean,
    and its floor, ``RMS(f(x) - f(Px))``, can be larger than the bound: a term that changes
    the response's average across the discarded directions adds to it (a small bowl in
    every input: 1.96% against a bound of 0.88%). The workflow measures the floor that
    applies (its reduction floor).

    The rank is the smallest within ``[min_directions, max_directions]`` whose
    eigenvalues reach ``variance_fraction`` of the trace (default), or, with ``target``
    set, whose predicted floor is at most ``target`` (a relative RMSE, e.g. 0.01);
    ``target`` replaces the energy rule. If the cap prevents meeting the target, the
    status is ``"target_not_met"``.
    """
    variance_fraction: float = .99
    min_directions: int = 1
    max_directions: int | None = None
    gradient_samples: int = 200
    seed: int = 0
    max_model_evaluations: int | None = None
    target: float | None = None

    def _settings(self, d):
        fraction = float(self.variance_fraction)
        if not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError('variance_fraction must lie in (0,1]')
        minimum = _integer(self.min_directions, 'min_directions')
        maximum = d if self.max_directions is None else _integer(self.max_directions, 'max_directions')
        if not minimum <= maximum <= d:
            raise ValueError('require 1 <= min_directions <= max_directions <= dimension')
        samples = _integer(self.gradient_samples, 'gradient_samples', 2)
        target = None
        if self.target is not None:
            target = float(self.target)
            if not np.isfinite(target) or target <= 0:
                raise ValueError('target must be a positive relative RMSE')
        return fraction, minimum, maximum, samples, _integer(self.seed, 'seed', 0), target

    def select(self, input_srom, distribution, model, *, metric="standardized"):
        """Estimate the active subspace and return a DirectionSelection (one basis for every cell)."""
        started = perf_counter()
        if not isinstance(input_srom, InputSROM):
            raise TypeError('input_srom must be an InputSROM')
        n, d = input_srom.support.shape
        if distribution is None or distribution.dimension != d:
            raise ValueError('active subspaces require a matching joint input distribution')
        fraction, minimum, maximum, samples, seed, target = self._settings(d)
        source, block = _gradient_source(model, d)
        requests = samples*(1 if source == "full jets" else -(-d//block))
        if self.max_model_evaluations is not None and requests > _integer(self.max_model_evaluations,
                                                                          'max_model_evaluations', 0):
            raise ValueError(f'active subspace needs {requests} jet requests ({samples} gradients by {source}); '
                             'max_model_evaluations is smaller; no model evaluations performed')
        from .surrogate import lookup_weights
        weights, metric_description = lookup_weights(metric, distribution, d)
        x = np.ascontiguousarray(distribution.sample(samples, np.random.default_rng(np.random.SeedSequence([seed, 10]))),
                                 dtype=np.float64)
        gradient, response, made = _gradients(model, x, source, block)
        if gradient.shape != (samples, d) or not np.isfinite(gradient).all():
            raise ValueError('model returned invalid or nonfinite gradients')
        scaled = gradient if weights is None else gradient/weights
        values, vectors = np.linalg.eigh(scaled.T @ scaled/samples)
        values, vectors = np.maximum(values[::-1], 0.), vectors[:, ::-1]
        trace = float(values.sum())
        if not trace > 0:
            raise ValueError('all sampled gradients are zero: the response shows no active directions')
        explained = np.cumsum(values)/trace
        explained[-1] = 1.
        poincare, bound_kind = _poincare_constant(distribution, weights)
        response_std = float(np.std(response, ddof=1)) if response is not None else float('nan')
        tail = np.maximum(trace-np.cumsum(values), 0.)       # sum_{j>r} lambda_j for r = 1..d
        tail[-1] = 0.
        floor = np.sqrt(poincare*tail)/response_std if response_std > 0 else np.full(d, np.inf)
        if target is None:
            required = int(np.searchsorted(explained, fraction))+1
        else:
            met = np.flatnonzero(floor <= target)
            required = int(met[0])+1 if met.size else d
        rank = min(maximum, max(minimum, required))
        basis = vectors[:, :rank].copy()
        for j in range(rank):   # largest-magnitude entry positive, for reproducible signs
            if basis[np.argmax(abs(basis[:, j])), j] < 0:
                basis[:, j] *= -1
        physical = basis if weights is None else basis/weights[:, None]
        atlas = _core.make_cell_atlas_rows(input_srom.support, np.full(n, d, dtype=np.uintp), np.zeros(n, dtype=np.uintp),
                                           [np.zeros(1)]*n, np.empty(0), 1, weights)
        ids = np.empty(samples, dtype=np.uintp)
        _core.assign_into(atlas, x, ids)
        counts = np.bincount(ids.astype(np.intp), minlength=n)
        if required > maximum:
            status = 'target_not_met' if target is not None else 'rank_capped'
        else:
            status = 'selected'
        diagnostics = {
            'method': 'active_subspace', 'scope': 'global', 'gradient_samples': samples, 'seed': seed,
            'gradient_source': source, 'block_rank': block if source != 'full jets' else None,
            'model_evaluations': made, 'eigenvalues': values.tolist(), 'explained_fraction': explained.tolist(),
            'variance_fraction': fraction, 'target': target, 'rule': 'variance_fraction' if target is None else 'target',
            'predicted_floor': floor.tolist(), 'floor_bound': bound_kind, 'poincare_constant': poincare,
            'response_std': response_std, 'floor_at_rank': float(floor[rank-1]),
            'required_rank': required, 'rank': rank, 'status': status,
            'retained_fraction': float(explained[rank-1]), 'lookup_metric': metric_description,
            'cells': [{'cell_id': k, 'gradient_samples': int(counts[k]), 'rank': rank, 'status': status}
                      for k in range(n)],
            'elapsed_seconds': perf_counter()-started,
        }
        frozen_basis = _frozen(physical)
        return DirectionSelection(_frozen(input_srom.support), (frozen_basis,)*n, _frozen(counts),
                                  _frozen(np.full((n, d), np.nan)), _frozen(np.tile(values, (n, 1))), diagnostics,
                                  None if weights is None else _frozen(weights))
