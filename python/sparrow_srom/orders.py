"""Automatic per-cell order selection by staged band refinement.

Every cell starts at a base order. Each round tests the last ``guard_bands``
Taylor bands of each cell on a weighted pilot sample; cells whose bands are not
yet small are ranked, and the top cells are raised through ``SROM.refine``, so
higher-order jets are generated only where needed. See UQ_DESIGN.md, "Default
policy: staged band refinement". Band decay is a heuristic, not an error bound.
"""
from dataclasses import dataclass, asdict
from math import ceil, comb
import numpy as np
from scipy import stats
from .optimizer import _integer
from .sampling import _observation_stats, cell_sampler

PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"
TERMINAL = ("resolved", "order_limit", "not_decaying", "insufficient_samples", "unresolved",
            "budget_exhausted")


def decision_quantile(confidence, multiplicity, tests):
    """One-sided normal quantile per test; Bonferroni divides the error rate by ``tests``."""
    alpha = 1-confidence
    if multiplicity == "bonferroni":
        alpha /= max(int(tests), 1)
    elif multiplicity != "pointwise":
        raise ValueError("multiplicity must be 'bonferroni' or 'pointwise'")
    return float(stats.norm.ppf(1-alpha))


class CellPilot:
    """Weighted pilot statistics of one cell at its current order.

    ``truncations`` holds T[k,0..order] at the cell's in-cell draws; ``draws`` counts
    all draws behind the estimator (proposal draws for a stratum, the shared sample
    size for IID), so out-of-cell draws contribute zero observations.
    """

    def __init__(self, cell, order, draws, weights, truncations):
        self.cell, self.order, self.draws = int(cell), int(order), int(draws)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.truncations = np.asarray(truncations, dtype=np.float64)[:, :self.order+1]

    def _mean(self, values):
        return _observation_stats(self.weights*values, self.draws-len(values), self.draws)

    def band(self, m):
        """Values of band m (degree-m terms) at the in-cell draws, m >= 1."""
        return self.truncations[:, m]-self.truncations[:, m-1]

    def score(self, m):
        """Band score s[k,m]: estimated E[1{X in cell} band_m(X)^2]."""
        return self._mean(self.band(m)**2)[0]

    def second_moment(self):
        """C[k,P]: estimated E[1{X in cell} T[k,P](X)^2]."""
        return self._mean(self.truncations[:, -1]**2)[0]

    def first_moment(self):
        return self._mean(self.truncations[:, -1])[0]

    def ess(self):
        total = float(np.sum(self.weights**2))
        return float(np.sum(self.weights))**2/total if total > 0 else 0.0

    def band_test(self, m, atol, rtol, z):
        """Test s[k,m] <= atol*w_k + rtol*C[k,P] with per-draw observations.

        Folding the band, the mass allocation, and the relative reference into one
        observation accounts for their joint uncertainty. Returns (decision, mean, se).
        """
        if not len(self.weights):
            return INCONCLUSIVE, np.nan, np.inf
        values = self.band(m)**2 - atol - rtol*self.truncations[:, -1]**2
        mean, se = self._mean(values)
        if mean + z*se <= 0:
            return PASS, mean, se
        if mean - z*se > 0:
            return FAIL, mean, se
        return INCONCLUSIVE, mean, se


@dataclass(frozen=True)
class OrderSelection:
    """Frozen outcome of an automatic order policy; pass ``orders`` back to rebuild."""
    orders: tuple
    statuses: tuple
    stop_reason: str
    rounds: tuple
    settings: dict
    sampler: dict
    construction: dict

    def summary(self):
        counts = {}
        for status in self.statuses:
            counts[status] = counts.get(status, 0)+1
        return {"stop_reason": self.stop_reason, "orders": list(self.orders),
                "statuses": list(self.statuses), "status_counts": counts, "rounds": len(self.rounds),
                **self.construction}


@dataclass(frozen=True)
class StagedOrder:
    """Staged band refinement: raise orders only where recent Taylor bands stay large.

    Tolerances: a cell is resolved when each of its last ``guard_bands`` band scores
    passes ``s[k,m] <= atol*w_k + rtol*C[k,P_k]`` (units of response squared; ``atol``
    is shared across cells by estimated mass). Budgets ``max_model_evaluations`` and
    ``max_generated_coefficients`` are cumulative and include the base build.
    """
    max_order: int
    base_order: int = 2
    order_step: int = 1
    guard_bands: int = 2
    decay_ratio: float = 1.0
    on_nondecay: str = "stop"
    atol: float = 0.0
    rtol: float = 1e-6
    bulk_fraction: float = 0.5
    ranking: str = "band"
    sampler: str = "iid"
    defensive_fraction: float = 0.2
    local_scale: float = 1.0
    confidence: float = 0.95
    multiplicity: str = "bonferroni"
    min_effective_samples: int = 32
    fallback_order: object = "current"
    pilot_samples: int = 4096
    max_pilot_samples: int = 262144
    max_model_evaluations: int | None = None
    max_generated_coefficients: int | None = None
    release_states: bool = False
    keep_states: bool = False
    seed: int = 0

    def validate(self):
        top = _integer(self.max_order, "max_order", 0)
        base = _integer(self.base_order, "base_order")
        if base > top:
            raise ValueError("base_order must not exceed max_order")
        _integer(self.order_step, "order_step")
        _integer(self.guard_bands, "guard_bands")
        for name in ("decay_ratio", "local_scale"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("atol", "rtol"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.on_nondecay not in ("stop", "continue"):
            raise ValueError("on_nondecay must be 'stop' or 'continue'")
        if self.ranking not in ("band", "second_moment_mass"):
            raise ValueError("ranking must be 'band' or 'second_moment_mass'")
        if self.sampler not in ("stratified", "iid"):
            raise ValueError("sampler must be 'stratified' or 'iid'")
        if self.multiplicity not in ("bonferroni", "pointwise"):
            raise ValueError("multiplicity must be 'bonferroni' or 'pointwise'")
        if not 0 < self.bulk_fraction <= 1 or not 0 < self.defensive_fraction <= 1:
            raise ValueError("bulk_fraction and defensive_fraction must lie in (0, 1]")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must lie in (0, 1)")
        _integer(self.min_effective_samples, "min_effective_samples", 2)
        if self.fallback_order != "current":
            fallback = _integer(self.fallback_order, "fallback_order", 0)
            if fallback > top:
                raise ValueError("fallback_order must lie in [0, max_order]")
        if _integer(self.max_pilot_samples, "max_pilot_samples") < _integer(self.pilot_samples, "pilot_samples"):
            raise ValueError("max_pilot_samples must be at least pilot_samples")
        for name in ("max_model_evaluations", "max_generated_coefficients"):
            if getattr(self, name) is not None:
                _integer(getattr(self, name), name, 0)
        _integer(self.seed, "seed", 0)
        return self

    # -- policy loop -------------------------------------------------------------------

    def run(self, surrogate, model, **refine_limits):
        """Refine a surrogate built at ``base_order``; returns the final surrogate.

        The returned surrogate carries ``order_selection`` (an OrderSelection).
        """
        self.validate()
        if surrogate.distribution is None:
            raise ValueError("automatic order selection requires a declared input distribution")
        n = len(surrogate.orders)
        incremental = all(callable(getattr(model, name, None)) for name in ("open", "extend", "release"))
        keep = incremental and not self.release_states
        options = ({"defensive_fraction": self.defensive_fraction, "local_scale": self.local_scale}
                   if self.sampler == "stratified" else {})
        sampler = cell_sampler(surrogate, self.sampler, seed=self.seed, **options)
        if self.sampler == "stratified":
            sampler.grow(range(n), ceil(self.pilot_samples/n))
        else:
            sampler.grow(None, self.pilot_samples)
        current, status, flags, rounds = surrogate, [None]*n, [set() for _ in range(n)], []
        pilots = {}
        stop = None
        while True:
            active = [k for k in range(n) if status[k] is None]
            if not active:
                stop = "tolerance_reached"
                break
            eligible, scores, record = self._assess(current, sampler, active, status, flags, pilots)
            newly_terminal = [k for k in active if status[k] is not None]
            if keep and not self.keep_states and newly_terminal:
                model.release([(current.construction_id, k) for k in newly_terminal])
            if not eligible:
                rounds.append(record)
                stop = "tolerance_reached"
                break
            selected = self._select(eligible, scores)
            targets, truncated = self._fit_budget(current, selected, incremental and not self.release_states)
            record["selected"] = [[k, int(current.orders[k]), targets[k], scores[k]] for k in targets]
            if targets:
                current = current.refine(model, orders=targets, release_states=self.release_states,
                                         **refine_limits)
            record["model_evaluations"] = current.construction_diagnostics["model_evaluations"]
            record["generated_coefficients"] = current.construction_diagnostics["generated_coefficients"]
            rounds.append(record)
            if truncated or not targets:
                stop = "budget_exhausted"
                for k in eligible:
                    if k not in targets:
                        status[k] = "budget_exhausted"
                break
        # Only a budget stop can leave cells open (for example, cells refined in the
        # final round and not reassessed); they keep their current order.
        for k in range(n):
            if status[k] is None:
                status[k] = "budget_exhausted"
        if self.fallback_order != "current":
            fallback = {k: int(self.fallback_order) for k in range(n) if status[k] == "insufficient_samples"
                        and int(self.fallback_order) != int(current.orders[k])}
            if fallback:
                current = current.refine(model, orders=fallback, release_states=self.release_states,
                                         **refine_limits)
        backed_off = self._back_off(current, status, pilots)
        if backed_off:
            current = current.refine(model, orders={k: to for k, _, to, _ in backed_off}, **refine_limits)
        if keep and not self.keep_states:
            model.release([(current.construction_id, k) for k in range(n)])
        d = current.construction_diagnostics
        selection = OrderSelection(
            orders=tuple(int(p) for p in current.orders),
            statuses=tuple(status), stop_reason=stop, rounds=tuple(rounds),
            settings=asdict(self), sampler=sampler.diagnostics(),
            construction={"model_evaluations": d["model_evaluations"],
                          "generated_coefficients": d["generated_coefficients"],
                          "superseded_coefficients": d.get("superseded_coefficients", 0),
                          "not_decaying_flags": [k for k in range(n) if "not_decaying" in flags[k]],
                          "backed_off": backed_off})
        current.order_selection = selection
        current.construction_diagnostics["order_selection"] = selection.summary()
        return current

    def _back_off(self, surrogate, status, pilots):
        """Truncate each cell stopped as not decaying to its smallest guard-window score.

        S(q) is the largest of the last ``guard_bands`` band scores at order q, the
        quantity a resolved cell must bring below tolerance. Only full windows
        (q >= guard_bands) are compared; ties go to the lower order. Truncation
        needs no model work. Cells flagged under ``on_nondecay="continue"`` keep
        their final order. Returns ``[cell, from, to, [S(g), ..., S(P)]]`` rows.
        """
        g, rows = self.guard_bands, []
        for k, cell_status in enumerate(status):
            pilot = pilots.get(k)
            if cell_status != "not_decaying" or pilot is None or pilot.order < g:
                continue
            scores = [pilot.score(m) for m in range(1, pilot.order+1)]
            windows = [max(scores[q-g:q]) for q in range(g, pilot.order+1)]
            best = g+int(np.argmin(windows))
            if best < int(surrogate.orders[k]):
                rows.append([k, int(surrogate.orders[k]), best, windows])
        return rows

    def _pilot(self, surrogate, sampler, k):
        points = sampler.points(k)
        order = int(surrogate.orders[k])
        if len(points):
            if sampler._geometry_key != surrogate._geometry_key:
                raise RuntimeError("sampler and surrogate disagree on cell geometry")
            truncations = surrogate._predict_cell(points, k, prefixes=True)
        else:
            truncations = np.empty((0, order+1))
        return CellPilot(k, order, sampler.draws(k), sampler.weights(k), truncations)

    def _grow(self, sampler, cells):
        """Double the draws behind each listed cell within the pilot budget; returns grown cells."""
        remaining = self.max_pilot_samples-sampler.total_draws
        if self.sampler == "iid":
            add = min(max(sampler.total_draws, 1), remaining)
            if add <= 0:
                return []
            sampler.grow(None, add)
            return list(cells)
        grown = []
        for k in cells:
            add = min(max(sampler.draws(k), 1), remaining)
            if add <= 0:
                break
            sampler.grow([k], add)
            remaining -= add
            grown.append(k)
        return grown

    def _assess(self, surrogate, sampler, active, status, flags, pilots):
        g, top = self.guard_bands, self.max_order
        tested = [k for k in active if surrogate.orders[k] >= g]
        z = decision_quantile(self.confidence, self.multiplicity, len(tested)*g)
        outcome, pending = {}, list(active)
        while pending:
            grow = []
            for k in pending:
                # A cell's pilot statistics change only when its order or its draws change.
                cached = pilots.get(k)
                if (cached is None or cached.order != int(surrogate.orders[k])
                        or cached.draws != sampler.draws(k) or len(cached.weights) != len(sampler.weights(k))):
                    pilots[k] = self._pilot(surrogate, sampler, k)
                pilot = pilots[k]
                if pilot.ess() < self.min_effective_samples:
                    outcome[k] = "insufficient"
                    grow.append(k)
                    continue
                if pilot.order < g:
                    outcome[k] = "untestable"
                    continue
                results = [pilot.band_test(m, self.atol, self.rtol, z)[0]
                           for m in range(pilot.order-g+1, pilot.order+1)]
                if all(r == PASS for r in results):
                    outcome[k] = "resolved"
                elif any(r == FAIL for r in results):
                    outcome[k] = "fail"
                else:
                    outcome[k] = "inconclusive"
                    if pilot.order < top:  # growth cannot change a cell already at max_order
                        grow.append(k)
            pending = self._grow(sampler, grow) if grow else []
        eligible, scores = [], {}
        for k in active:
            pilot, order = pilots[k], int(surrogate.orders[k])
            result = outcome[k]
            if result == "resolved":
                status[k] = "resolved"
            elif result == "insufficient":
                status[k] = "insufficient_samples"
            elif order >= top:
                status[k] = "order_limit"
            elif result == "inconclusive":
                status[k] = "unresolved"
            else:
                band_scores = [pilot.score(m) for m in range(1, order+1)]
                if order >= 2*g and max(band_scores[order-g:]) > self.decay_ratio*max(band_scores[order-2*g:order-g]):
                    flags[k].add("not_decaying")
                    if self.on_nondecay == "stop":
                        status[k] = "not_decaying"
                        continue
                eligible.append(k)
                scores[k] = (max(band_scores[max(0, order-g):]) if self.ranking == "band"
                             else pilot.second_moment())
        mean = sum(pilots[k].first_moment() for k in pilots)
        second = sum(pilots[k].second_moment() for k in pilots)
        record = {"tests": len(tested)*g, "quantile": z, "eligible": len(eligible),
                  "statuses": {k: status[k] for k in active if status[k] is not None},
                  "pilot_draws": int(sampler.total_draws), "pilot_mean": mean,
                  "pilot_variance": second-mean*mean}
        return eligible, scores, record

    def _select(self, eligible, scores):
        ranked = sorted(eligible, key=lambda k: (-scores[k], k))
        total = sum(scores[k] for k in ranked)
        if total <= 0:
            return ranked
        chosen, covered = [], 0.0
        for k in ranked:
            chosen.append(k)
            covered += scores[k]
            if covered >= self.bulk_fraction*total:
                break
        return chosen

    def _fit_budget(self, surrogate, selected, extending):
        """Highest-ranked prefix of the selection that fits the cumulative budgets."""
        d = surrogate.construction_diagnostics
        evaluations, coefficients = d["model_evaluations"], d["generated_coefficients"]
        targets = {}
        for k in selected:
            old = int(surrogate.orders[k])
            new = min(old+self.order_step, self.max_order)
            rank = int(surrogate.ranks[k])
            cost = comb(rank+new, new) - (comb(rank+old, old) if extending else 0)
            if ((self.max_model_evaluations is not None and evaluations+1 > self.max_model_evaluations) or
                    (self.max_generated_coefficients is not None
                     and coefficients+cost > self.max_generated_coefficients)):
                return targets, True
            evaluations += 1
            coefficients += cost
            targets[k] = new
        return targets, False
