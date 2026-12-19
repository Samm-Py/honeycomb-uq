# Implementation status

Updated 2026-10-01. The first workflow, directional/variable-cell milestone,
local covariance direction selection, targeted order refinement, cell-stratified
sampling, and staged automatic order selection are implemented; phase 1 is not
yet complete.

## Working end to end

- Independent inputs with normal, uniform, lognormal, gamma, exponential, beta,
  or triangular marginals (explicit parameter conventions; lognormal by `log X`
  or by arithmetic mean/CV; triangular never assumed symmetric), and nonsingular
  correlated Gaussian inputs,
  with joint samples, marginal CDFs/raw moments, and raw cross-moments.
- One-start smooth joint support/probability optimization with consistent
  analytic gradients, probability constraints, explicit bounds/scales, time/work
  budgets, cancellation, and best-feasible return/status.
- Matrix-product cross-moment objective/gradients, workspace-based selection of
  joint SLSQP or alternating unit-box L-BFGS-B/probability SLSQP or SPG, shared work
  budgets, and joint projected-stationarity checks for alternating convergence.
  The default has finite work limits and no wall-clock deadline. Reproducible
  optimizer comparisons through 120 dimensions live in
  `benchmarks/input_optimizer`; adaptive anchor placement remains future work.
- Fixed-location probability fitting with cached features and only probability
  variables in the solver, plus imported SROM support/probabilities.
- Linear-workspace spectral projected gradient probability solver with feasible
  simplex trials, nonmonotone line search, projected stationarity checks and
  shared budgets. Auto uses SPG at 256+ anchors or when probability SLSQP exceeds
  the workspace cap; full 1,200-anchor, 120-dimensional CPU/GPU fits now run under
  the default 64 MiB solver-workspace limit. Explicit probability solver choice
  supports comparisons; feature storage is outside the solver-workspace estimate.
- Default `objective_backend="auto"`: larger location fits try reusable compiled float64 analytic
  objective kernels, with distribution data supplied as tensors and probability
  updates retained on CPU. Small/short/fixed-support fits use NumPy without
  importing Torch. Missing or failing GPU runtimes fall back to CPU, with the
  reason recorded in diagnostics. Explicit CPU/GPU requests override this policy. Same-shape
  data reuse, disk-cache restart timings and complete fits are validated in
  `benchmarks/performance_review/compiled_fits.py`; this is JIT caching, not a
  shipped ahead-of-time artifact. Probability updates use the selected CPU solver.
- Full normalized derivative jets from SPARROW; supplied jets; generic C++ model
  adapter and a small explicit compiled example registry.
- Uniform full and variable-shape C++ atlases, with physical Euclidean
  assignment, smallest-ID ties, shared mixed-monomial schedules, resource checks,
  and caller-owned prediction scratch.
- Compact graded evaluation schedules built in linear work/storage in term count
  (plus rank), without materializing dense exponent tables or exponent-vector
  maps. CUDA exports the native schedule instead of rebuilding it in Python.
- CPU prepared queries optionally cache local coordinates and stable cell groups
  under a shared 64 MiB payload budget. Grouped evaluation vectorizes across
  points with bounded worker workspace, retaining only monomials needed as
  parents. Coefficient/order updates reuse the cache; basis changes recompute
  coordinates safely. Repreparing existing points refreshes caches without
  assignment or point/ID copies. Outputs retain original query order. Independent
  feature switches, cache diagnostics and ablation benchmarks are provided in
  `benchmarks/prepared_evaluation`.
- Immutable per-cell coefficient rows and shared geometry/schedules across order
  refinement. Only raised cells copy new coefficient payload; truncations share
  row prefixes. Reference tables and diagnostics still cost O(number of cells).
  The uniform full ``coefficients`` matrix is lazily materialized for backwards
  compatibility; ``coefficient_rows`` avoids that additional allocation.
  Native payload/allocation diagnostics and construction/refinement benchmarks
  cover full and reduced expansions through 120 dimensions. Spatial refinement
  and incremental device-coefficient updates are not part of this change.
- Per-cell Taylor orders and directional ranks; shared/per-anchor supplied bases,
  SVD pseudoinverse coordinates, condition diagnostics, and SPARROW/supplied mixed
  directional jets. Provider work is grouped by shape after all-cell preflight.
- Local PCA selection on a separately seeded joint-law geometry sample, streamed
  conditional covariances, per-cell ranks, tie/cap/occupancy diagnostics, bounded
  sample expansion, explicit fallbacks, and frozen selections tied to anchors.
  Geometry selection uses zero response-model calls; unsupported selected shapes
  still fail provider/resource preflight rather than silently reducing ranks.
- Targeted `refine`: raised cells get new jets from the recorded provider or
  supplied rows, lowered cells are truncated without provider calls, every other
  cell keeps its coefficients bit for bit, and shapes, provider identity, budgets,
  and coefficient limits are checked before any provider call. Construction
  diagnostics accumulate evaluations, generated and superseded coefficients, and
  each cell's order history.
- Incremental provider interface for models that implement the residual method
  themselves: `build` opens per-anchor states keyed by construction and anchor,
  `refine` extends only raised cells and records reruns when a state is missing,
  `release_states` and `release_states=True` control state lifetime, and a
  configured state-size limit is checked before any model work. The states stay
  inside the model. Tested with a stand-in provider and with the implicit
  benchmark application below.
- Implicit benchmark application (`benchmarks/implicit_system`): a separate
  compiled model with 48 states and 120 inputs that implements the residual
  method itself on SPARROW (real Newton solve, one Jacobian factorization,
  degree-by-degree lifting) and keeps per-anchor states in its own memory.
  Directional ranks 1-3, orders 0-6. Its C++ checks cover first- and second-order
  implicit sensitivities, vanishing residual coefficients, continuation equal to
  a direct build, and t^5 Taylor-error decay at order 4; Python tests drive it
  through `build`/`refine` and compare predictions with fresh nonlinear solves.
- Joint log densities for every input law (the correlated Gaussian uses its joint
  density), and cell samplers: cell-stratified defensive importance sampling
  with per-cell random streams, bounded weights, truncated local proposals for
  bounded product laws, effective sample sizes and mass diagnostics; and a shared
  IID sampler with the same interface.
- `predict_truncations`: every Taylor truncation of the selected cell per query,
  from which band values follow.
- Staged automatic order selection (`StagedOrder`): weighted band scores, the
  combined per-draw test with Bonferroni correction, pilot growth within a
  budget, guard bands, the not-decaying flag, bulk ranking, cumulative
  construction budgets, fallback orders, and provider-state release, all driving
  `refine`. Results are recorded in an `OrderSelection` that can rebuild the
  surrogate. Checks cover exact polynomials (every cell resolves), cells resolving
  at different orders, IID pilots, budget stops, incremental providers, the
  not-decaying stop and continue modes, back-off of stopped cells (a pure
  truncation to the smallest guard-window score), insufficient samples with
  fallbacks, and preflight failures.
- Python construction/prediction. `moments` offers IID streaming raw moments and
  centered variance, and stratified moments: an independent pilot sets the
  allocation (Neyman, proportional, or equal, with a per-cell minimum) and
  control constants that use the exact unit total mass, giving unbiased raw
  moments, mean, and variance with standard errors that were calibrated over
  repeated seeds. Existing tutorials, the baseline driver, and IID-dependent
  tests pin `sampler="iid"`.
- Sobol indices (`sobol_indices`) of the surrogate. The scheme follows the law:
  independent inputs use Saltelli pick-freeze with Janon first-order and Jansen
  total estimators; correlated Gaussians use dependent-input indices from exact
  conditional (Matheron) partners; other dependent laws are rejected. Also
  available: a rank-based first-order estimator for any law, delta-method or
  replicate standard errors, randomized QMC, and a CUDA backend. Certified O(K)
  column- and direction-update lookups keep cell assignments identical to full
  lookup. Checks cover exact polynomial surrogates, a single-cell interaction
  case, additive responses, closed-form correlated-linear indices, standard-error
  coverage over repeated seeds, and bit-identical results across lookup modes.
- Portable `save`/`load` of finished surrogates (checksummed `.npz` without pickle,
  versioned, atomic writes, bit-identical predictions across machines) and
  construction checkpoints with resume for `build`, `refine`, and `StagedOrder`
  (per-anchor chunks, compatibility checks naming any difference, higher-order
  prefixes). Checks cover full, mixed-rank directional, staged and validated
  surrogates, custom laws, corruption, truncation, format versions, failed
  saves, crashes with resume, incompatible checkpoints, and incremental providers.
- Cell-geometry metric (`metric`, standardized by default; physical or user
  scales on request): cell lookup (CPU, prepared, CUDA, Sobol update kernels),
  coverage placement, local PCA, and stratified proposals measure distance in
  standard deviations per input. Taylor polynomials stay physical. Equal-scale
  laws take the unweighted path bit for bit, and saved files carry the metric.
- Response-driven directions (`ActiveSubspace`): a global active subspace from
  order-1 jets (full, or directional blocks), estimated in the cell metric,
  budgeted, and usable as `directions=` in `build` and `fit`. Checks cover
  recovering the ridge exactly, metric consistency, the directional-jet
  path, the contrast with local PCA on isotropic inputs, and budgets.
- Supplied directions in the workflow (`hc.problem(..., directions=B)`, off by
  default): every cell along one basis, anchors on the plane through the mean
  (`coverage_anchors(cap_in_plane=True)`), the cap and the clamp in the plane,
  and the reduction floor from TSEs along discarded directions, for any input
  law. Gaussian inputs exactly; an Empirical law (bounded, no cap) from its
  points projected; other independent inputs with the cap's radius, tail and edge draws
  from the inputs' normal scores widened along the plane and projected, the
  checks predicting at the inputs themselves (a bounded or one-sided support can
  leave the plane) and measuring distances at their projections. Measured on
  the 20-input honeycomb ridge, target 1%, five seeds each: lognormal inputs
  true errors 0.73-0.91%, Gumbel 0.63-0.80%, uniform 1.15-1.21% (over the
  target, within twice it), normal 0.88-1.06%. Checks cover
  the two-input problem reproduced on an exact plane,
  the cap and clamp through save and load, the floor against its closed form,
  refusals, and replay through a study and its request files; for non-Gaussian
  inputs, the sampled radius against the exact one on Gaussian inputs and its
  probability on lognormal ones, the workflow with lognormal (capped) and
  uniform (uncapped) inputs, and a lognormal study reopened from its folder.
- The reduction floor's settings in `hc.problem`: `floor_order` (the order of
  its TSE steps, default min(4, P), at most P) and `floor_samples` (steps per
  first-step anchor, default 4), for reduced cells and supplied directions.
  Checks cover the defaults, the refusals, and a tool that stops at order 2.
- Locality and anchor budgets: `coverage_anchors` reports the locality ratio and
  warns when cells cannot localize; `directions=` places anchors along a common
  subspace; `anchor_budget` fits the effective dimension from coverage
  placements (no model calls) and recommends anchor counts, or reports
  infeasibility.
- Coverage-based anchor placement (`coverage_anchors`, the `fit` default):
  generalized k-means on law samples, power 4 with an anchor at the mean by
  default, and an optional widened law (`spread`) as a tail-oriented starting
  set. In four test cases it gave 0.38-0.75x the SROM optimizer's surrogate RMSE
  (UQ_DESIGN.md, "Anchor placement by goal").
- Original-model validation (`validate`, and `fit(validation=...)`) within an
  explicit budget: order-0 jets or values, failures recorded and never replaced,
  global or cell-targeted points (rejection on cell lookups), bias/RMSE/Q^2,
  exact error-quantile intervals, paired moment differences, per-cell errors,
  error by truncation order, a flag for RMSE dominated by a few points, and an
  exact percentile tolerance verdict. Checks cover exact surrogates, metrics
  against direct computation, every value source, budgets and failures,
  targeted cells, tolerance verdicts, dominance, reproducibility, and `fit`.
- Output CDFs and quantiles (`output_distribution`, also on prepared points): IID
  with kept sorted outputs, inverse-CDF quantiles, Clopper-Pearson CDF intervals,
  order-statistic quantile intervals and the DKW band; optional randomized QMC
  with replicate intervals; tail-cell diagnostics linked to order-selection
  statuses. Checks cover exact Gaussian outputs, exactness for the sample, atoms,
  sample ends, interval coverage over seeds, prepared points, and CUDA.
- Shapley effects (`shapley_effects`) for the same laws: Song-Nelson-Staum
  random permutations (default) in rotation blocks with common random numbers,
  one-factorization conditional Gaussian draws, and an optional exact all-subset
  method. Checks cover closed-form
  correlated-linear effects, interaction splitting under independence, standard-
  error coverage, batch invariance, and the CUDA backend.
- CMake build, installable Python wheel, C++ and Python correctness checks, and
  reproducible correlated-polynomial/Ishigami example driver.
- Sphinx documentation with SPARROW's Read the Docs theme, API reference, and
  runnable polynomial, Ishigami, supplied-jet, and 20-D directional ridge tutorials
  with generated exhibits, plus local PCA and its response-sensitivity
  counterexample. The compiling paper draft includes both methods sections.

- Reusable immutable integration points and assignment-only lookup, with cached
  assignments reused by stratified sampling and staged order selection. CPU
  query batches support configurable threads and a float64 distance filter with
  long-double fallback at ambiguous boundaries/extreme scales.
- Optional CuPy/CUDA device snapshots: GPU assignment, cached projected
  coordinates, tiled full/directional Taylor evaluation, all truncations, and
  device moment reductions. GPU tests include 120-D geometry, mixed shapes,
  refinement reuse, extreme scales and exact cell-boundary handling.

The optimizer and statistics orchestration use Python/NumPy/SciPy. Derivative
generation and CPU prediction use C++; optional GPU prediction uses CUDA kernels
through CuPy. SPARROW is consumed externally, not modified. Device point generation
and GPU stratified proposal sampling are not implemented.

## Verification and initial observations

Checks cover smooth-objective gradients against independent central differences,
known fixed-support probability solutions, feasibility/budget exits, correlated
sampling, zero-weight anchors, tie handling, buffer validation, concurrent
prediction, exact polynomial reconstruction, and analytic Gaussian moments.
Every compiled Ishigami coefficient through order six is compared with an
independently derived formula. Supplied order-ten jets verify that the generic
evaluator does not share the registry's order-six ceiling.

Directional checks cover nonorthogonal full-rank equivalence through order six,
projected lower-rank equivalence, arbitrary supplied rank-one order-ten jets,
heterogeneous cell references, analytic mixed Hessian coefficients, invalid bases
and budget failures before model execution, concurrent prediction, and exact
20-D ridge reconstruction (231 full versus six rank-two coefficients per cell).
The compiled directional example registry supports ranks 1–3/orders 0–6; the
20-D full ridge example supports orders 0–2. Generic C++/supplied jets can use other
shapes. The ridge tutorial supplies known directions; it does not learn them.

Refinement checks compare refined full and mixed-rank directional surrogates
with direct builds at the final orders (bit-for-bit coefficients), confirm that
the provider sees only raised anchors and that truncation makes no provider
call, and exercise invalid requests, provider mismatch, budget and storage
limits, provider failure, supplied jets, accumulated diagnostics, and preserved
direction selections.

Local PCA tests compare streaming conditional means/eigensystems with direct
cellwise estimates, preserve joint Gaussian correlation, expand bounded samples,
handle zero-weight/empty cells, resolve or reject tied cutoffs, enforce fallback
and storage rules before sampling, and check frozen-basis reuse. The tutorial
keeps the input law/bases fixed while changing response sensitivity: high retained
input variance can coexist with large response error.

The baseline example writes machine-readable results and configurations. Initial
testing reproduced the mixed quadratic to floating-point precision. The 32-anchor
Ishigami case has substantial Taylor extrapolation error in large cells despite
small input-statistics fitting residuals. Preserve this limitation in reporting:
input-statistics matching does not validate the response surrogate. Its input
solve can reach the iteration budget, and its status is reported as such.

Moment errors against analytic values include integration noise even when the
polynomial surrogate is exact. Prediction RMSE against the original response
and sampling uncertainty are reported separately. Initial local timings are not
a formal paper performance result or a universal latency guarantee.

## Remaining planned milestones

- A local proposal for the stratified sampler that works for nearly degenerate
  correlated laws in high dimension: the isotropic default is worse than IID there
  (see UQ_DESIGN.md, "Defensive proposals"); use `sampler="iid"` meanwhile.
- Tail-targeted importance sampling for small output probabilities (the cell
  proposals under-cover tails; see UQ_DESIGN.md, "Output CDFs and quantiles").
- Order choice where the Taylor series is not converging over a cell: band
  scores, even with back-off, cannot find the most accurate order there (see
  UQ_DESIGN.md, "Back-off"). `validate` now detects it (`order_rmse` and each
  cell's `rmse_by_order` stall); acting on it automatically (more anchors, or a
  higher rank) remains open.
- The implicit benchmark study: a first run (2026-09-30) confirmed that
  incremental jets halve the linear solves of rerun jets with identical
  surrogates; accuracy was capped by the rank-3 projection floor. Follow-ups: a
  staged tolerance sweep and a rank-4 application build.
- Response-aware anchor placement for rare events (phase II): start from a first
  surrogate's tail cells and validation, then add or refine anchors there.
- More extensive optimizer latency/conditioning comparisons.
- General provider registration and per-anchor failure records.
- Broader resource preflight including schedule and provider/model memory estimates.
- Full benchmark programme, reproducibility/repeated-seed studies, CPU profiling,
  and manuscript formalization/results.

The API is experimental. Do not interpret roadmap interfaces in the design
documents as implemented features. GP comparisons, adaptive anchor acquisition,
and combined input/response direction selection retain their previously agreed
future-work status.
