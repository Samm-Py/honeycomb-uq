<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/lockup_dark.svg">
    <img alt="Honeycomb UQ" src="docs/_static/logo/lockup_light.svg" width="460">
  </picture>
</h1>

Honeycomb UQ is a C++/Python library for SROM-TSE: uncertainty quantification with a surrogate made of
Taylor series expansions (TSEs) on Voronoi cells. By default the anchors come from quantizing the input law, and
each cell's surrogate is the model's TSE at its anchor, full or along a few directions. The TSEs come from SPARROW
or are supplied by the model. Moments, output distributions and sensitivity indices are computed on the surrogate,
and optional validation checks them against independent model runs. See the
[implementation status](docs/IMPLEMENTATION_STATUS.md) for what is implemented and its known limits.

SPARROW is an external dependency. No SPARROW source is copied into this project.

## Documentation and tutorials

The Sphinx documentation uses the same Read the Docs theme as SPARROW. Start
with the [documentation home](docs/index.rst) and [tutorial learning path](docs/tutorials/index.rst).
The initial tutorials have runnable programs, explanatory steps, generated plots,
and output interpretation:

- [Correlated Gaussian polynomial](docs/tutorials/correlated_polynomial.rst): the
  complete workflow, exact reconstruction, and analytic moment checks.
- [Ishigami order comparison](docs/tutorials/ishigami.rst): shared anchors,
  independent validation, and interpreting approximation errors.
- [Supplied jets](docs/tutorials/supplied_jets.rst): coefficient conventions and
  reusable prediction buffers.
- [Local PCA](docs/tutorials/local_pca.rst): automatic input-based directions,
  diagnostics, and a response-sensitivity counterexample.
- [Directional ridge](docs/tutorials/directional.rst): full versus reduced jets,
  per-cell ranks/orders, accuracy, and measured costs in twenty dimensions.

After building the library, build the site locally:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -b html -W --keep-going docs docs/_build/html
```

Open `docs/_build/html/index.html`. The [documentation contribution guide](docs/contributing.rst)
explains how to run tutorial checks and regenerate the figures/output. API
signatures come from the actual library, and tutorial code is included directly
from the executable examples.

## Install and verify

Start with the [installation guide](docs/installation.rst), including the pinned
external SPARROW revision. The reference setup is
Linux x86_64 and Python 3.11 with a C++17 compiler.

From this repository's root, choose one isolated environment:

```bash
# CPU
conda env create -f environment.yml
conda activate honeycomb-uq

# Or NVIDIA GPU (includes CPU support)
conda env create -f environment-gpu.yml
conda activate honeycomb-uq-gpu
```

Then install using your SPARROW checkout:

```bash
export SPARROW_ROOT=/path/to/Sparrow
python -m pip install . --no-build-isolation
python -m pip check
python tools/check_install.py
# GPU environment: also verify compilation and both CUDA backends
python tools/check_install.py --gpu
```

The GPU profile pins PyTorch 2.6.0/CUDA 12.4, Triton 3.2.0, CuPy 14.2.0, and
matching NVIDIA component libraries. A compatible host driver is still required.
The guide includes an equivalent `venv` setup, troubleshooting, native builds,
and test commands. The strict GPU check catches failures that automatic CPU
fallback would otherwise conceal.

The [CI workflow](docs/github_setup.md) checks source/wheel packaging, C++ and Python tests,
and the documentation; GPU tests require a real NVIDIA device.

## Python workflow

```python
import honeycomb_uq as hc

law = hc.MultivariateNormal(
    mean=[0.2, -0.3],
    covariance=[[1.0, 0.4], [0.4, 0.7]],
)

surrogate = hc.SROM.fit(
    law,
    size=8,
    model=hc.SparrowModel("polynomial"),
    order=2,
    optimizer_options={"seed": 11},   # coverage anchors (default); anchors="srom" for the input-SROM optimizer
)

values = surrogate.predict([[0.0, 0.0], [1.0, 1.0]])
moments = surrogate.moments(n_samples=100_000, seed=103, orders=(1, 2, 3, 4))
print(surrogate.input_srom.diagnostics["converged"])
print(moments.mean, moments.variance, moments.mean_standard_error)
```

Here `polynomial` is the compiled test response
`1 + x0 + 2*x1 + x0^2 + x0*x1 + 2*x1^2`. The other compiled models are
`quadratic` (sum of squares, dimensions 1–3), `ishigami` (dimension 3),
`honeycomb` (three cosine waves at 120 degrees, dimension 2), and `exp` (dimension 1). These providers support orders **0–6** and reject unsupported
shapes before construction. The `ridge_polynomial` model supports full dimension
20 at orders 0–2. Directional jets support ranks 1–3 at orders 0–6; see the API
reference for physical dimensions. A C++ model can use the generic
`honeycomb::uq::full_jets<D,P>` adapter at other compiled shapes; see
[model integration](docs/MODEL_INTEGRATION.md).

The initial distributions are independent products of `Normal(mean, std)` and
`Uniform(lower, upper)`, and positive-definite multivariate Gaussians. Correlated
inputs use their joint law for construction samples and output integration.
Cells, anchor placement, and local-PCA directions measure distance in standard
deviations of each input by default (`metric="standardized"`), so inputs in large
units do not dominate; `metric="physical"` or per-input scales are options.
Taylor polynomials and predictions stay in physical units.

## Input SROM optimization

`optimize_input_srom` jointly optimizes locations and nonnegative probabilities
using a smooth marginal CDF objective, raw moments, and raw cross-moments. It
uses vectorized analytic gradients and one seeded start. Cross-moment values and
gradients use matrix products without pair-by-anchor feature storage.
`method="auto"` uses joint SLSQP for small fits when its conservative workspace
estimate fits `max_solver_bytes` (64 MiB by default) and the probability policy
selects SLSQP. Larger problems alternate bounded
L-BFGS-B location updates with a probability-only solver. Locations are scaled to
the unit box internally for alternating updates; the statistical objective and
physical Euclidean lookup metric are preserved. Either backend can be selected
explicitly with `method="slsqp"` or `method="alternating"`. Residuals are
relative by default: each moment is divided by its natural magnitude (`E|X|^q`, and
`sqrt(E[X_a^2] E[X_b^2])` for cross-moments), so statistics in large units cannot
swamp the fit and the fit does not depend on each input's units.
`statistic_scales="absolute"` restores unit scales, and a dict sets them per group;
neither alters the lookup metric.

`probability_method="auto"` keeps SLSQP below 256 anchors when its workspace
estimate fits the limit, and otherwise uses spectral projected gradient (SPG) on the probability
simplex. SPG uses linear solver workspace and permits exact zero probabilities.
This allows 1,200-anchor, 120-dimensional optimization under the default 64 MiB
solver-workspace limit. Select `probability_method="spg"` or `"slsqp"` explicitly
for comparisons. An explicit probability method makes `method="auto"` choose
alternating updates when optimizing locations; joint `method="slsqp"` has no
separate probability subproblem and rejects that combination.
SPG declares convergence using projected stationarity, not small loss changes.

The default limits are 150 iterations and 500 objective/gradient evaluations,
with no wall-clock deadline (`max_seconds=None`). Set an explicit deadline for
interactive use. Alternating iterations count the sum of the inner solver
iterations, with at most 20 per block; they do not count outer rounds. Limits
are cooperative between numerical kernels.
Inspect `diagnostics["status"]`: a budget-limited solve returns its best feasible
fit and is not marked converged. Use `max_seconds=None` with finite work limits
for reproducible comparisons. Failure before a feasible fit raises an error.
The optimizer does not call the response model.

Backend selection is automatic by default. Small, fixed-support and short-budget
fits use CPU; larger location fits try the compiled GPU objective when a usable
CUDA-enabled PyTorch build is installed (tested with 2.6.0/CUDA 12.4):

```python
fit = hc.optimize_input_srom(law, size=1200)
```

The full objective and analytic gradient use reusable float64 compiled kernels;
distribution statistics are runtime tensor inputs. Fixed-support probability
updates stay on CPU. Automatic GPU setup/execution failures fall back to CPU and
are recorded in diagnostics. Small fits and explicit `objective_backend="numpy"`
do not import PyTorch. Use `objective_backend="torch-cuda"` to require GPU execution
and propagate backend errors. Hardware alone is insufficient: install a compatible
CUDA-enabled PyTorch build once to enable acceleration; no runtime installation
is performed. `diagnostics["objective_backend"]` and `diagnostics["probability_method"]`
show the selected paths. Selection is a workload heuristic, not a promise of the
fastest configuration on every machine.
First-use compilation counts toward `max_seconds`; no deadline is imposed by
default. Set PyTorch's `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` to persistent
directories before starting Python to retain compiler artifacts across restarts.
Compatible fits share a compiled callable within the process; changes in active
statistics, shapes, hardware or software may require another specialization.
See [optimization documentation](docs/api/optimization.rst) for the policy, cache
setup and diagnostics. `SROM.fit(..., anchors="srom")` inherits the automatic
defaults; explicit overrides go inside `optimizer_options={...}`.

Diagnostics include both smooth and discrete CDF residuals, actual bounds/grids,
smoothing widths, statistic scales, work counts, selected backend, estimated
solver workspace, projected stationarity, and zero-weight/duplicate counts.
The workspace limit covers estimated solver work arrays, not total process
memory. Alternating convergence requires both location and probability
stationarity; exhausting a block or stalling is not convergence.
Normal optimization bounds use marginal 0.001/0.999 quantiles by default; the
underlying Gaussian law and moment integration remain unbounded. Input fits
do not establish response accuracy or full joint-distribution fidelity.

For supplied locations, `initial_support=...` and `optimize_locations=False`
perform constrained probability fitting with cached features and no fixed
location variables in the solver. `InputSROM(points, probabilities)` also
accepts an existing SROM. Duplicate anchors prevent surrogate construction;
zero-weight distinct anchors are retained and receive derivative jets.

See the [optimizer benchmarks](benchmarks/input_optimizer/README.md) for
reproducible objective/gradient and solver comparisons through 120 dimensions,
including fit quality, memory, repeated seeds, and an independent response check.

## Prediction and moments

Queries have shape `(n_queries, dimension)`. `predict` allocates a batch result;
`predict_into` accepts native contiguous float64 output and scratch buffers.
The C++ prediction loop has no per-query allocation or model calls. A separate
scratch buffer is required for each concurrent caller. Ties choose the first
original anchor. Nonfinite queries, invalid buffers, and queries outside a
declared bounded law are rejected. Unbounded laws permit extrapolation without
an accuracy guarantee.

For repeated evaluations, assign fixed integration points once:

```python
points = distribution.sample(100_000, 42)  # IID draws from the input law
prepared = surrogate.prepare(points, threads=4)
values = surrogate.predict(prepared, threads=4)
estimate = prepared.moments(surrogate, orders=(1, 2), threads=4)
# The same prepared points work with a refined surrogate at unchanged anchors.
```

`assign(points)` returns just cell IDs without polynomial evaluation. Stratified
sampling and staged order selection reuse their existing assignments internally.
CPU `assign`, `prepare`, `predict`, `predict_into`, `predict_truncations`, and
`moments` accept `threads`: the default is one; zero chooses up to eight workers.
Small batches run serially. Workers allocate private scratch once per call, never
per query. Avoid oversubscribing cores when also parallelizing at a higher level.

Prepared points own immutable copies of the queries and IDs. Coefficient, order,
and directional-basis changes preserve cell assignments; adding, moving, or
reordering anchors requires preparing again. CPU preparation also caches local
coordinates and groups points by cell within a default 64 MiB additional payload
budget. Grouped evaluation batches points together, reuses coefficients and
schedules, and restores original output order. Set `max_cache_bytes=0` for
assignment-only preparation, or disable `cache_coordinates` and `group_by_cell`
independently. `prepared.cache_info` reports which features fit the budget.
Coefficient/order changes reuse cached coordinates; changed bases safely
recompute them. `new_surrogate.prepare(prepared)` refreshes caches while sharing
the existing immutable points and IDs, without another cell assignment. The
budget excludes original points/IDs, shared geometry and temporary workspace;
grouped evaluation adds at most 256 KiB workspace per worker beyond scalar
scratch. See the [CPU evaluation benchmark](benchmarks/prepared_evaluation/README.md).
Distances use a vectorizable float64
filter with the original ordered long-double comparison for ambiguous cases.

An optional CUDA backend uses [CuPy](https://docs.cupy.dev/en/stable/install.html),
installed separately with the wheel appropriate for your CUDA toolkit:

```python
gpu = surrogate.to_gpu()             # upload coefficients and geometry once
device_points = gpu.prepare(prepared) # upload existing CPU assignments
# Alternatively: device_points = gpu.prepare(points) assigns on the GPU.
device_values = gpu.predict(device_points)  # CuPy array, stays on the GPU
estimate = gpu.moments(device_points, orders=(1, 2))  # only summaries return
```

GPU prepared points also cache local coordinates. Evaluation handles full or
directional expansions and variable cell orders/ranks, uses float64, and tiles
monomial workspace (`max_workspace_bytes`, default 64 MiB). Assignment does not
store a points-by-anchors distance matrix. Ambiguous assignments use a CPU
fallback to preserve the cell convention. GPU predictions are numerically
comparable, not promised bitwise identical. Prepared moment estimates assume
IID points; they do not infer importance weights or draw new samples.

See [assignment benchmarks](benchmarks/cell_assignment/README.md) for CPU/GPU
timings, transfer costs, cache memory, and reproduction instructions.

The supplied-jet evaluator accepts any order that meets its resource limits,
independently of the example providers' compiled order ceiling. Coefficients
are packed as `D^alpha f / alpha!`, graded by total order with earlier exponents
descending. `multi_indices(d, p)` returns that order.

`moments(sampler="iid")` draws fresh IID samples from the joint law. Fitted SROM
probabilities are **not** used to weight these samples. It reports raw moments
with standard errors, a stable centered variance estimate (denominator N), counts
per cell, and the Monte Carlo standard error of the mean. That standard error
excludes surrogate error. Record both seed and batch size, and use seeds distinct
from construction. No true-model validation calls happen automatically in `fit`
or `moments`.

IID is the default. `moments(sampler="stratified")` instead draws each cell from
its own defensive importance-sampling proposal and also reports per-cell
diagnostics and a standard error for the variance. In tests so far it beat IID
only for tail-dominated statistics (about 9x for a heavy-tailed second moment) and
was less efficient for global moments of well-behaved responses. See the
[API](docs/api/surrogate.rst).

`output_distribution` estimates CDF values and quantiles from one IID sample, with
exact intervals (Clopper-Pearson for CDF values, order statistics for
quantiles) and a DKW band for the whole CDF. Randomized QMC is optional.
`diagnostics["tail_cells"]` names the cells that determine the tails:

```python
result = surrogate.output_distribution(100_000, thresholds=[2.5], seed=7)
result.quantiles, result.quantile_interval, result.cdf, result.cdf_interval
result.quantile_at(0.999)                  # later, from the kept sample
```

See the [API](docs/api/output.rst).

`validate` compares the surrogate with the original model at fresh points within
an explicit budget of model runs, globally or in chosen cells (for example the
tail cells above). It reports errors by Taylor order and per cell, flags an RMSE
dominated by a few points, and can judge an error-percentile tolerance exactly:

```python
report = surrogate.validate(model, max_model_evaluations=200, seed=46, tolerance=1e-3)
report.summary(), report.order_rmse, report.per_cell[:3]
```

See the [API](docs/api/validation.rst).

`coverage_anchors` places anchors where typical inputs lie close to them, by
generalized k-means on samples of the input law (power 4, with an anchor at the
mean). In the recorded comparisons it gave 0.38-0.75x the surrogate RMSE of the
input-SROM optimizer, whose marginal-statistics objective did not predict surrogate
accuracy. It is the `SROM.fit` default, where the power follows a fixed Taylor order p
(q = p+1, the optimal point density for order-p errors):

```python
anchors = hc.coverage_anchors(law, 48, seed=1)
surrogate = hc.SROM.fit(law, size=48, model=model, order=3)          # coverage anchors
```

`hc.anchor_budget(law, order=3, gain=10)` estimates the input's effective dimension
from cheap coverage placements and recommends how many anchors a goal needs, or
says that cells cannot localize and directional reduction should come first.
See the [API](docs/api/optimization.rst).

Surrogates save to one portable file and load without the model; expensive
constructions can checkpoint and resume after a crash:

```python
surrogate.save("bracket.srom"); surrogate = hc.SROM.load("bracket.srom")
surrogate = hc.SROM.build(anchors, model, order=3, checkpoint="run.ckpt")   # rerun to resume
```

See the [API](docs/api/persistence.rst).

The example driver performs explicitly budgeted value-only validation, with
`--validation-samples` controlling original-model calls and `--n-samples`
controlling surrogate integration. It writes configuration, diagnostics, errors,
and timings to `examples/results/baseline.json`.

## Further features

### Directional and variable-cell surrogates

`SROM.build(..., order=[0, 1, 2], directions=[B0, B1, B2])` allows each of three
anchors to have its own order and basis rank. A shared basis and scalar order
are also accepted. Both SPARROW and supplied jets include mixed directional
terms; cell lookup uses the cell metric. See the
[directional tutorial](docs/tutorials/directional.rst) and run
`PYTHONPATH=python python examples/tutorial_directional.py`.

The tutorial compares full, rank-two, rank-one, and explicitly varied cell shapes
for a 20-D ridge polynomial. Local PCA and active subspaces select bases automatically (below).

### Local covariance directions

```python
policy = hc.LocalPCA(variance_fraction=0.99, geometry_samples=8192,
                     max_geometry_samples=32768, seed=701)
selection = policy.select(input_srom, law)
surrogate = hc.SROM.build(input_srom, model, order=2, directions=selection,
                          distribution=law)
```

`hc.ActiveSubspace(...)` selects response-driven directions instead: the dominant
eigenvectors of the gradient covariance, from order-1 jets. They find structure
input PCA cannot, for example a ridge-like response of isotropic inputs.
`build` and `fit` also accept `directions=policy` directly. Selection uses separate
joint-law samples, centered covariance (in the cell metric) within each cell,
and no response calls. Diagnostics expose occupancy, retained variance, rank
caps, and discarded anchor-to-cell-mean displacement. Unresolved cells require
an explicit fallback or stop construction. See the [API](docs/api/directions.rst).

### Targeted order refinement

```python
refined = surrogate.refine(model, orders={2: 4, 5: 4, 8: 4})
```

`refine` returns a new surrogate in which only the named cells change order.
Raised cells get new jets from the provider that built the surrogate (or from
supplied rows via `jets=`); lowered cells are truncated without provider calls;
every other cell keeps its coefficients exactly. Shapes, budgets, and limits are
checked before any provider call. See the [API](docs/api/surrogate.rst).

Refined surrogates share immutable geometry, unchanged cell coefficients and
existing evaluation schedules. Only raised cells copy new coefficient data;
lowered cells share a prefix of their original row. Per-cell references and
diagnostics still require O(number of cells) metadata work, but refinement does
not repack all jets or rebuild geometry. Compact schedules are generated directly
in linear work/storage in the number of terms, without dense exponent tables.
The same schedules are exported to CUDA.

Use `surrogate.coefficient_rows[k]` to inspect a cell without packing. For
compatibility, `surrogate.coefficients` still returns a matrix for uniform full
atlases, materialized and cached on first access. That matrix is an additional
allocation; prediction and refinement do not need it. Directional/nonuniform
atlases return the row tuple directly. Truncated rows retain their original
backing allocation. `construction_diagnostics["atlas_storage"]` reports native
active/retained payload and newly allocated coefficient/schedule bytes; it is
not a peak-memory measurement or a total-memory limit.

Timings and peak-memory measurements through 120 dimensions come with the
benchmark studies, to be released with the paper. Spatial refinement remains future work;
geometry and cell expansions are separate internally to support it. Creating a
new GPU snapshot still uploads all device coefficients.

A model that implements the residual method itself can keep a state per anchor:
it provides `open`, `extend`, and `release`, and `refine` then extends jets
instead of rerunning the model. The state stays inside the model. See
[model integration](docs/MODEL_INTEGRATION.md).

### Automatic order selection

```python
policy = hc.StagedOrder(max_order=6, atol=1e-8, rtol=0.0, seed=2)
surrogate = hc.SROM.build(input_srom, model, order=policy, distribution=law)
surrogate.order_selection.statuses
```

Every cell starts at `base_order` (default 2). Each round tests the last two
Taylor bands of each open cell on a pilot sample (IID by default; cell-stratified
importance sampling is optional), and raises the top-ranked failing cells
through `refine`, so higher-order jets are generated only where needed. Tests use
a Bonferroni-corrected normal interval; statuses distinguish resolved cells from
order limits, growing bands, and insufficient samples. A cell whose bands stop
shrinking backs off to the order where they were smallest. Band decay is a
heuristic, not an error bound, and cannot always find a cell's most accurate
order: check the result against independent model evaluations. See the [API](docs/api/orders.rst).

### Sobol indices and Shapley effects

```python
result = surrogate.sobol_indices(n_samples=16384, seed=5)
result.first_order, result.total, result.scheme
shapley = surrogate.shapley_effects(n_permutations=2048, seed=6)
shapley.effects, shapley.standard_error              # effects sum to one
```

First-order and total indices of the surrogate under its declared law, with
standard errors; the original model is not called. The scheme follows the law.
Independent inputs use the Saltelli pick-freeze design (`N(d+2)` evaluations).
Correlated Gaussians get dependent-input indices from exact conditional draws
(`N(2d+2)`); these need not sum to one. Other dependent laws are rejected,
except by the rank-based first-order estimator (`estimator="rank"`), which works
for any law. Randomized QMC (`sampler="rqmc"`) and a CUDA backend are available.
On the CPU, partner points find their cells in O(anchors) from the base sample's
distances, with assignments identical to full lookup.

Shapley effects share the variance among the inputs, including interactions and
dependence, for the same laws, with Song-Nelson-Staum random permutations.
Rotation blocks and common random numbers reduce the estimator's noise, and one
precision factorization per permutation gives every conditional Gaussian draw.
An exact all-subset method is available for up to 12 inputs.
See the [API](docs/api/sensitivity.rst).

## Design records

- [UQ_DESIGN.md](docs/design/UQ_DESIGN.md): the dated design record for order selection, sampling,
  validation, output statistics, and sensitivity analysis.
- [THERMAL_FIN.md](docs/design/THERMAL_FIN.md): the transient thermal-fin model used as a benchmark.
- [Implementation status](docs/IMPLEMENTATION_STATUS.md): what is implemented, and known limits.

## License

Honeycomb UQ is under the Apache License v2.0 with LLVM Exceptions, like SPARROW; see [LICENSE](LICENSE).
Copyright (c) 2026 The University of Texas at San Antonio.
