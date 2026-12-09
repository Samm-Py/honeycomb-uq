"""Reproducible objective and solver comparisons, isolated per worker process."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def worker(config):
    # The parent configures BLAS before this fresh process imports NumPy/SciPy.
    import numpy as np
    import scipy
    from scipy.spatial import cKDTree
    from unittest.mock import patch
    sys.path.insert(0, str(ROOT / "python"))
    import sparrow_srom as ss
    from sparrow_srom.optimizer import _SmoothObjective, _slsqp_workspace_bytes
    from reference import ReferenceObjective

    d, k = config["dimension"], config["anchors"]
    units = np.geomspace(1e-3, 1e3, d) if config.get("mixed_units") else np.ones(d)
    covariance = config.get("correlation", .5)**abs(np.arange(d)[:, None]-np.arange(d))
    covariance *= np.outer(units, units)
    law = ss.MultivariateNormal(np.zeros(d), covariance)
    scales = {"moments": units[:, None]**np.array([1, 2]),
              "cross": np.outer(units, units)[np.triu_indices(d, 1)]}
    # Recompute the same starts in each method's worker; there is no timing cap
    # inside the optimizer, so the comparison is on reproducible work limits.
    initial = np.clip(law.sample(k, config["seed"]), *law.quantiles([.001, .999]).T)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = dict(config)
    if config["kind"] == "objective":
        grid = law.quantiles(np.linspace(.001, .999, 17))
        widths = .15*np.diff(law.quantiles([.25, .75]), axis=1)[:, 0]
        args = (law, k, (1, 2), grid, widths, (1., 1., 1.), scales)
        original, current = ReferenceObjective(*args), _SmoothObjective(*args)
        z = np.r_[initial.ravel(), np.full(k, 1/k)]
        a, ga = original.evaluate(z)
        b, gb = current.evaluate(z)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ga, gb, rtol=1e-11, atol=1e-12)
        timings = {}
        for name, objective in (("reference", original), ("vectorized", current)):
            objective.evaluate(z)
            samples = []
            for _ in range(config["repeats"]):
                started = perf_counter()
                objective.evaluate(z)
                samples.append(perf_counter()-started)
            timings[name] = {"seconds_median": float(np.median(samples)), "samples": samples}
        result.update(timings=timings, speedup=timings["reference"]["seconds_median"] /
                      timings["vectorized"]["seconds_median"],
                      maximum_gradient_difference=float(np.max(abs(ga-gb))))
    else:
        method = config["method"]
        if method in ("reference-slsqp", "slsqp") and _slsqp_workspace_bytes(k*(d+1)) > config["max_solver_bytes"]:
            return dict(result, skipped="joint workspace exceeds benchmark limit",
                        joint_workspace_bytes_estimate=_slsqp_workspace_bytes(k*(d+1)))
        kwargs = dict(initial_support=initial, statistic_scales=scales, seed=config["seed"],
                      method="slsqp" if method == "reference-slsqp" else method,
                      max_iterations=config["max_iterations"], max_evaluations=config["max_evaluations"],
                      max_seconds=None, max_solver_bytes=config["max_solver_bytes"])
        started = perf_counter()
        if method == "reference-slsqp":
            # Identical current orchestration, original objective implementation.
            # This isolates the objective improvement; it is not the old package.
            with patch("sparrow_srom.optimizer._SmoothObjective", ReferenceObjective):
                fit = ss.optimize_input_srom(law, k, **kwargs)
        else:
            fit = ss.optimize_input_srom(law, k, **kwargs)
        result["fit_seconds"] = perf_counter()-started
        result["peak_rss_after_fit_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        result["peak_rss_increase_during_fit_bytes"] = max(0, result["peak_rss_after_fit_bytes"]-rss_before*1024)
        # These arrays are fully specified by the case and the source hashes;
        # omitting repeated grids/scales keeps the checked-in report readable.
        result["diagnostics"] = {key: value for key, value in fit.diagnostics.items()
                                 if key not in ("statistic_scales", "cdf_grids", "support_bounds", "smoothing_widths")}
        result["support_sha256"] = hashlib.sha256(fit.support.tobytes()).hexdigest()
        points = law.sample(config["validation_samples"], 9001)
        distances, ids = cKDTree(fit.support).query(points, workers=1)
        counts = np.bincount(ids, minlength=k)
        # One analytic nonlinear response to expose the distinction between
        # input fit and downstream accuracy. No expensive provider is called.
        direction = np.ones(d)/np.sqrt(d)
        rate = .75/np.sqrt(direction @ covariance @ direction)
        value = np.exp(rate*(fit.support @ direction))
        jets = np.column_stack((value, rate*value, .5*rate*rate*value))
        surrogate = ss.SROM.from_jets(fit, jets, order=2, directions=direction[:, None])
        truth = np.exp(rate*(points @ direction))
        error = surrogate.predict(points)-truth
        result["validation"] = {
            "seed": 9001, "samples": len(points),
            "mean_squared_nearest_distance": float(np.mean(distances**2)),
            "nearest_distance_q95": float(np.quantile(distances, .95)),
            "empty_cells_in_validation": int(np.sum(counts == 0)),
            "ridge_exponential_rmse": float(np.sqrt(np.mean(error**2))),
            "ridge_exponential_relative_rmse": float(np.sqrt(np.mean(error**2))/np.std(truth)),
        }
    result["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/input_optimizer/results.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--max-evaluations", type=int, default=500)
    parser.add_argument("--max-solver-bytes", type=int, default=64*1024**2)
    parser.add_argument("--validation-samples", type=int, default=4096)
    parser.add_argument("--worker-timeout", type=float, default=60.)
    parser.add_argument("--quick", action="store_true", help="Omit the 256-anchor and distribution stress cases")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker)), allow_nan=False))
        return
    if min(args.threads, args.repeats, args.max_iterations, args.max_evaluations,
           args.max_solver_bytes, args.validation_samples) < 1 or args.worker_timeout <= 0:
        parser.error("counts, limits, and timeout must be positive")
    environment = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        environment[name] = str(args.threads)
    cases = [(3, 8, .5, False), (20, 16, .5, False), (120, 4, .9, False),
             (120, 16, .9, False), (120, 64, .9, False)]
    if not args.quick:
        cases += [(120, 256, .9, False), (120, 64, 0., False),
                  (120, 64, .98, False), (120, 64, .9, True)]
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "cpu": cpu,
        "platform": platform.platform(), "threads": args.threads,
        "seeds": args.seeds, "repeats": args.repeats, "worker_timeout": args.worker_timeout,
        "source_hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (ROOT / "python/sparrow_srom/optimizer.py", Path(__file__),
                                       Path(__file__).with_name("reference.py"))},
        "results": [],
    }
    for d, k, correlation, mixed in cases:
        common = dict(dimension=d, anchors=k, correlation=correlation, mixed_units=mixed,
                      repeats=args.repeats, max_iterations=args.max_iterations,
                      max_evaluations=args.max_evaluations, max_solver_bytes=args.max_solver_bytes,
                      validation_samples=args.validation_samples)
        jobs = [dict(common, kind="objective", seed=args.seeds[0])]
        jobs += [dict(common, kind="solver", seed=seed, method=method)
                 for seed in args.seeds for method in ("reference-slsqp", "slsqp", "alternating")]
        for job in jobs:
            try:
                completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(job)],
                                           env=environment, capture_output=True, text=True, timeout=args.worker_timeout)
                if completed.returncode:
                    result = dict(job, error=completed.stderr)
                else:
                    result = json.loads(completed.stdout)
            except subprocess.TimeoutExpired:
                result = dict(job, error="worker_timeout")
            report["results"].append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            label = result.get("error", result.get("skipped", "ok"))
            print(f"D={d} K={k} rho={correlation} {job.get('method', 'objective')} seed={job['seed']}: {label}", flush=True)
    if any("error" in row for row in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
