# Input optimizer performance and fit quality

This benchmark isolates the objective rewrite from the solver change, then
checks fit quality and an independent analytic response. It is a construction
benchmark, not a full adaptive-surrogate study.

From the repository root, using the Python interpreter that built the extension:

```bash
python benchmarks/input_optimizer/run.py \
  --threads 1 --seeds 11 23 47 --output benchmarks/input_optimizer/results.json
```

Use `--quick --seeds 11` for a shorter check. Counts, iteration/evaluation limits,
thread count, validation sample count, output path, and worker timeout are CLI
options. Every solver run starts in a fresh process. BLAS/OpenMP thread settings
are configured before that process imports NumPy. Workers run sequentially to
avoid competition within the benchmark. Run this separately from tests or other
CPU-intensive jobs when collecting timings.

## What is compared

- `reference.py` preserves the previous objective/gradient implementation,
  including the Python loop over coordinate pairs. Kernel timings compare this
  reference with the current implementation at identical anchors/probabilities,
  after checking numerical equivalence. Each has a warm-up and nine repetitions;
  the result records every timing and its median.
- `reference-slsqp` uses that reference objective inside the **current** SLSQP
  orchestration. `slsqp` uses the vectorized objective with the same solver,
  initial support, objective, constraints, and work limits. This comparison
  isolates the objective improvement; it is not a comparison of two installed
  package versions.
- `alternating` uses bounded L-BFGS-B location updates in unit-box coordinates,
  followed by probability-only SLSQP with cached CDF/moment features. Both
  location and probability updates preserve the physical statistical objective.
  The shared budget is 150 inner iterations and 500 objective/gradient
  evaluations; each block has at most 20 iterations. There is no optimizer
  wall-clock deadline. The separate worker timeout is a benchmark failure and
  never reported as convergence.

The distributions are zero-mean Gaussians with
`covariance[i,j] = std[i]*std[j]*rho**abs(i-j)`. Cases include dimensions 3, 20,
and 120; up to 256 anchors; independent, correlated, and strongly correlated
coordinates. The mixed-unit case uses marginal standard deviations geometrically
spaced from 0.001 to 1000. It supplies explicit moment/cross-moment statistic
scales to define the same dimensionless fitting problem as its unit-scale case.
Internal location scaling alone does not make an absolute-residual objective
independent of the choice of physical units.

Joint SLSQP runs whose conservative workspace estimate exceeds 64 MiB are
recorded as **skipped**, before solver allocation. We do not extrapolate a
measured runtime or peak RSS for these cases. The library's default `auto`
backend uses the same workspace rule; explicit method labels in this benchmark
allow comparison where both solvers fit.

The JSON records seeds, cases, numerical-library versions, CPU/platform,
thread settings, source hashes, objective components, work counts, stopping
statuses, projected stationarity, and support hashes. Bounds, grids, and scales
are reproducible from the case and source; their repeated arrays are omitted
from the report. Peak process RSS and its high-water-mark increase during fitting
are measured separately from solver workspace estimates. RSS includes Python,
libraries, input data, and objective allocations; the workspace estimate does not.
The RSS measurement uses Linux `ru_maxrss` units (KiB).

## Independent check

All methods use the same separately seeded 4,096 validation points. We report
nearest-anchor distances, empty cells in this sample, and the prediction error
of an exact supplied rank-one order-two jet for

```text
v = ones(D) / sqrt(D)
a = 0.75 / sqrt(v.T @ covariance @ v)
f(x) = exp(a * v.T @ x)
```

This evaluates the actual physical-Euclidean partition. Relative RMSE is RMSE
divided by the validation standard deviation of the true response. These are
analytic supplied jets, not expensive model calls; validation and surrogate
construction happen after the fit timer and fit RSS measurement. One smooth
response is a useful countercheck, not a general accuracy certificate.

## Interpretation

The checked-in `results.json` was collected on an AMD Ryzen 7 5800HS under WSL,
with Python 3.11.4, NumPy 2.4.1, SciPy 1.17.0, and one numerical-library thread.
Solver times below are medians over seeds 11, 23, and 47 at the stated work
limits. Objectives are also medians, so time and objective are not necessarily
from the same seed. These are local measurements, not portable latency promises.

| Dimension | Anchors | Backend | Fit time | Final objective | Status across seeds |
|---:|---:|---|---:|---:|---|
| 3 | 8 | Vectorized SLSQP | 0.025 s | 0.00161 | Converged |
| 3 | 8 | Alternating | 0.045 s | 0.00495 | Work limit |
| 20 | 16 | Reference SLSQP | 0.682 s | 0.19026 | Work limit |
| 20 | 16 | Vectorized SLSQP | 0.541 s | 0.19026 | Work limit |
| 20 | 16 | Alternating | 0.085 s | 0.18501 | Work limit |
| 120 | 4 | Reference SLSQP | 6.816 s | 81.01520 | Converged |
| 120 | 4 | Vectorized SLSQP | 1.375 s | 81.01520 | Converged |
| 120 | 4 | Alternating | 0.160 s | 81.12412 | Work limit |
| 120 | 16 | Alternating | 0.324 s | 3.37192 | Work limit |
| 120 | 64 | Alternating | 0.918 s | 0.09630 | Work limit |
| 120 | 256 | Alternating | 4.128 s | 0.000297 | Work limit |

The 3-D/20-D rows use `rho=0.5`; the 120-D rows use `rho=0.9`. At 120 dimensions,
objective/gradient evaluation alone was 25.3x faster for 16 anchors, 11.2x for
64 anchors, and 4.3x for 256 anchors. The 64-anchor alternating fit's conservative
solver-workspace estimate is 1.88 MiB; its measured process peak RSS is about
109.5 MiB (including Python/libraries), with a 10.5 MiB peak increase during fitting.
At 256 anchors these figures are 8.25 MiB estimated workspace and 135.4 MiB process
peak RSS. Larger joint SLSQP runs were skipped; they have no measured timing/RSS.

The independent response check exposes a real tradeoff: at 20 dimensions and
16 anchors, alternating updates improved the median input objective from 0.19026
to 0.18501, but median relative response RMSE increased from 0.184 to 0.220.
At 120 dimensions/64 anchors, the independent Gaussian case has a much larger
remaining input objective and response error than the strongly correlated case.
The report includes both, plus variability across seeds and the mixed-unit case.

Inspect the stopping status alongside the objective. A work-limited fit can be
useful without being stationary. Joint SLSQP can find better fits than alternating
updates on small problems; auto selection is a workspace policy, not an assertion
that alternating optimization dominates. A low statistical fitting objective
also does not guarantee low response error or good tail coverage.

The initial number of anchors remains explicit. This change does not implement
adaptive anchor insertion, restarts, or a new statistical objective. Later work
should compare total model effort to reach a response-accuracy target, including
the cost of spatial refinement and final prediction throughput.

Algorithm references: [SciPy L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html)
and [SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html).
