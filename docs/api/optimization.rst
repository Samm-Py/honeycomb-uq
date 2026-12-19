Input SROM optimization
===========================

.. autoclass:: honeycomb_uq.InputSROM

``support`` has shape ``(n_anchors, dimension)`` and ``probabilities`` has shape
``(n_anchors,)``. Arrays are copied and marked read-only. Probabilities must be
finite, nonnegative, and sum to one within absolute tolerance :math:`10^{-8}`;
invalid weights are not silently normalized. Optional ``diagnostics`` holds
input-fitting metadata. Duplicate locations can be represented here but are
rejected when finalizing a surrogate.

.. autofunction:: honeycomb_uq.optimize_input_srom

Important options
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``moment_orders``
     - Positive, distinct input raw-moment orders, independent of Taylor order.
   * - ``objective_weights``
     - Three nonnegative weights for CDF, marginal moments, and cross-moments.
   * - ``statistic_scales``
     - By default residuals are relative: a marginal moment of order q is divided
       by :math:`E|X_a|^q`, a cross-moment by :math:`\sqrt{E[X_a^2]E[X_b^2]}`,
       and CDF residuals (already probabilities) by one. The fit is then
       invariant to each input's units. ``"absolute"`` restores unit scales. A
       dict with keys ``cdf``, ``moments``, and ``cross`` sets positive scales
       that broadcast to each statistic array; missing keys keep the default.
   * - ``smoothing_widths``
     - A positive scalar or one value per dimension. Defaults to 0.15 times
       the marginal interquartile range.
   * - ``support_bounds``
     - Finite increasing bounds of shape ``(dimension, 2)`` within the input
       support. Defaults use actual bounded support or interior marginal quantiles.
   * - ``initial_support``
     - Optional finite starting anchors within the optimization bounds. Otherwise
       use a seeded draw from the joint law, clipped to those bounds.
   * - ``optimize_locations=False``
     - Keep the starting support fixed; cache its CDF/moment features and pass
       only probabilities to the selected probability solver.
   * - ``method``
     - ``"auto"`` (default), ``"slsqp"``, or ``"alternating"``. Auto selects
       joint SLSQP if its workspace estimate fits and the probability policy
       selects SLSQP, otherwise alternating updates.
   * - ``probability_method``
     - ``"auto"`` (default), ``"slsqp"``, or ``"spg"``. Auto uses probability
       SLSQP below 256 anchors when its workspace fits, and linear-workspace SPG otherwise. An
       explicit choice makes ``method="auto"`` use alternating updates when
       moving locations. Joint ``method="slsqp"`` rejects explicit probability
       methods because there is no separate probability block.
   * - ``objective_backend``
     - ``"auto"`` (default), ``"numpy"`` or ``"torch-cuda"``. Auto selects CPU
       or compiled CUDA evaluation from the workload and runtime availability,
       independently of the constrained solver in ``method``.
   * - ``max_solver_bytes``
     - Positive solver-workspace limit, default 64 MiB. Checked before sampling
       or entering a solver; excessive explicit requests raise ``ValueError``.
   * - ``gradient_tolerance``
     - Positive projected-stationarity tolerance for alternating updates and SPG,
       default :math:`10^{-5}`. Distinct from objective-change ``tolerance``.
   * - ``cancellation``
     - Optional zero-argument callback returning true to stop at the next check.

Statistic arrays have shapes ``(dimension, cdf_grid_size)``,
``(dimension, len(moment_orders))``, and ``(dimension*(dimension-1)//2,)``.
Cross-moment pairs follow the upper triangle in row order: ``(0,1), (0,2), ...``.

Automatic selection and compiled GPU objective
------------------------------------------------

The default ``objective_backend="auto"`` selects NumPy for small, fixed-support
or short-budget fits without importing PyTorch. Larger location fits try the
compiled CUDA objective. This requires a separately installed CUDA-enabled
PyTorch build and a visible CUDA device; GPU hardware alone is insufficient.
The implementation was tested with PyTorch 2.6.0/CUDA 12.4 and uses PyTorch's
current CUDA device. It does not install packages, rank multiple GPUs or split a
fit across devices.

The current workload score is ``K*d*(4*G*C + 2*Q*M + d*X)``, where ``G`` is the
CDF grid size, ``Q`` the number of moment orders, and ``C/M/X`` indicate active
CDF/moment/cross groups (cross requires ``d > 1``). A score of at least four
million makes a moving-location fit GPU-eligible. Fewer than ten iterations,
fewer than 32 evaluations, or a time budget below ten seconds keeps the fit on
CPU. Default 256/1,200-anchor, 120-dimensional fits qualify; a 64-anchor fit
does not. These benchmark-informed thresholds are practical heuristics, not
hardware-independent crossover measurements or guarantees of minimum wall time.
Cold compilation still costs time and is included in the fit budget.

Automatic mode falls back to NumPy on missing dependencies, compiler/device
runtime errors, OS errors or nonfinite GPU results. It records the failure and
uses CPU for the remainder of that fit. Failed GPU evaluations consume the
evaluation budget; a CPU retry also consumes an evaluation and checks remaining
time/cancellation/work limits. Numerical failures on CPU retain the existing
``nonfinite_objective`` behavior. Keyboard interrupts and unrelated programming
errors are not suppressed.

Explicit ``objective_backend="numpy"`` avoids GPU discovery.
``objective_backend="torch-cuda"`` requires GPU execution and propagates backend
failures. These choices, along with ``method`` and ``probability_method``, let
users override automatic policy and pin configurations for reproducible runs.
``SROM.fit`` inherits automatic selection without ``optimizer_options``; that
dictionary remains available for overrides.

The full statistical objective and its analytic gradient are compiled together
in float64. The constrained location solver and cached CPU probability subproblem
are independent of this backend choice. The model's directional
derivatives are unrelated to this statistical objective and are not replaced
by full-gradient projections or automatic differentiation.

The compiled callable is shared across fits in a process. Targets, scales,
smoothing widths, grids, moment orders, and nonzero weight values are tensor
inputs, rather than distribution constants embedded in generated code. Each
fit owns its resident target tensors. Dynamic shapes allow compatible size
changes; singleton dimensions and changes to the active statistic groups may
still require specialization. Disabled groups are skipped entirely, including
potentially overflowing powers or cross products.
Each active-statistic combination has its own compiled entry point so that
switching groups does not consume one shared compiler specialization budget.

For reuse across program restarts, configure persistent, writable compiler
cache directories before starting Python, for example:

.. code-block:: bash

   export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/honeycomb-uq/inductor"
   export TRITON_CACHE_DIR="$HOME/.cache/honeycomb-uq/triton"

PyTorch manages these caches; the library does not change global cache settings.
Cache reuse depends on compatible PyTorch/Triton versions and hardware and
does not eliminate Python startup, graph tracing or CUDA initialization. New
specializations may still compile. This backend uses ``torch.compile`` caching;
it does not ship an ahead-of-time binary artifact.

``diagnostics["objective_backend"]`` records the final selected objective backend;
``requested_objective_backend`` records the request, ``objective_backend_selection_reason``
records the workload/explicit-choice reason, and ``objective_backend_fallback``
records an automatic failure (or ``None``). ``probability_objective_backend`` is
``"numpy"``. When GPU execution is attempted,
``objective_first_evaluation_seconds`` measures lazy backend import/setup,
target upload and the first full objective evaluation, including any compilation
or cache loading, including a CPU retry on first-use failure. It is not a pure
compilation timer and is ``None`` when no GPU attempt was made.
The overall ``elapsed_seconds`` and ``max_seconds`` budget include this cost.
Fixed-support-only fitting still performs an initial full evaluation; GPU
compilation is unlikely to help that predominantly CPU probability solve.

Budgets and return status
-----------------------------

The defaults are one seeded start, 150 iterations, 500 objective/gradient
evaluations, and no wall-clock deadline (``max_seconds=None``). An explicit
``max_seconds`` includes setup and compilation. Time/cancellation checks happen
between numerical evaluations and at solver callbacks; a running compilation or
kernel may finish after the deadline.
Both full and cached probability evaluations count toward the shared evaluation
budget. The best finite feasible candidate is retained across both blocks.

The alternating backend uses L-BFGS-B for location coordinates scaled to
:math:`[0,1]^d`, and SLSQP or SPG for probabilities with nonnegativity and a unit-sum
constraint. Each block gets at most 20 iterations. ``max_iterations`` bounds the
sum of the inner solver iterations across all rounds; a round is not an iteration.
Location scaling does not change the statistical objective, physical support,
or prediction metric. Statistical residual scaling remains explicitly controlled
by ``statistic_scales``.

Auto solver selection uses anchor count and conservative workspace estimates;
it does not claim one solver always finds better fits. Joint SLSQP workspace grows quadratically
in :math:`K(d+1)`; alternating workspace grows linearly in the location-variable
count. Probability SLSQP uses quadratic workspace in :math:`K`; SPG uses linear
workspace. At 1,200 anchors and 120 dimensions, the default auto selection uses
SPG with an estimated 35.2 MiB total solver workspace (versus 177 MiB for
probability SLSQP alone). The workspace
limit is not a total-memory cap: it excludes input arrays, objective features,
diagnostics, and numerical-library overhead. Fix ``method`` when comparing
algorithms; increasing the workspace limit can change auto's selected backend.

Inspect ``result.diagnostics["status"]``. Values include ``converged``,
``iteration_budget_exhausted``, ``evaluation_budget_exhausted``,
``time_budget_exhausted``, ``cancelled``, ``solver_stopped``, and
``nonfinite_objective``. A stopped solve returns its best finite feasible iterate.
If no such iterate exists, construction raises an error instead of returning
an unusable SROM.

Diagnostics record bounds, smoothing widths, grids, scales, smooth and discrete
residuals, selected backend, workspace estimates, and work counts.
``projected_gradient_norm`` is the infinity norm of a unit-step projected
gradient mapping: locations use unit-box coordinates and probabilities use the
simplex. It is zero at a first-order stationary point. Alternating convergence
requires this norm to satisfy ``gradient_tolerance``; small objective changes or
successful individual block solves alone do not suffice. The diagnostic is
``None`` if a budget exit occurs after a probability update and before both
gradients can be recomputed. SLSQP retains its own convergence criteria.

The SPG probability solver uses simplex projection, Barzilai--Borwein spectral
step lengths, and a safeguarded nonmonotone Armijo line search with a ten-value
history. It evaluates cached features directly without assembling a Gram matrix
or factoring a Hessian. Every trial remains feasible and counts toward the
evaluation budget, including line-search trials. Accepted steps count toward the
shared iteration budget. The best finite feasible trial is retained even if a
budget or cancellation stops a line search. Exact zero probabilities, duplicate
feature columns and singular positive-semidefinite quadratics are supported.
Small objective changes, step stagnation and line-search failure do not certify
convergence: SPG requires the unscaled unit-step projected-gradient norm to meet
``gradient_tolerance``. Ill conditioning may still require more work.

Diagnostics also expose ``probability_method`` (``None`` for joint SLSQP),
``requested_probability_method``, ``probability_solver_workspace_bytes_estimate``
and ``probability_slsqp_workspace_bytes_estimate``. Workspace estimates exclude
cached objective features and other objective temporaries; they are not RSS limits.

These diagnostics do not certify a global optimum, full joint-law
fidelity, or response accuracy. A zero fitted probability does not remove an
anchor or establish zero mass for its Voronoi cell.

Coverage-based anchor placement
-------------------------------

.. autofunction:: honeycomb_uq.coverage_anchors

The input-SROM optimizer matches the input law's marginal CDFs and moments. In
the comparisons recorded in UQ_DESIGN.md ("Anchor placement by goal"), that
objective did not predict surrogate accuracy, but how close typical inputs lie to
their nearest anchor did.

``coverage_anchors`` places anchors to minimize the probability-weighted average
of :math:`d^r`, where :math:`d` is the distance from a law sample to its nearest
anchor. It uses generalized Lloyd (k-means) iterations: assign samples to their
nearest anchor (the surrogate's own cells, through the C++ lookup), then move
each anchor to the point minimizing its cell's sum of :math:`d^r`. No model is
called, and the result is an ``InputSROM`` whose probabilities are the cells'
masses under the law.

.. code-block:: python

   anchors = hc.coverage_anchors(law, 48, seed=1)                  # power 4, anchor at the mean
   surrogate = hc.SROM.build(anchors, model, order=3, distribution=law)
   surrogate = hc.SROM.fit(law, size=48, model=model, order=3)       # coverage is the fit default

**Defaults** (confirmed with the user, 2026-10-02):

- ``power=4``. Taylor error grows like :math:`d^{P+1}`, so a few far points can
  carry most of a probability-weighted error, and powers above 2 penalize them
  more. Plain k-means (``power=2``) lost to the SROM optimizer on a 1-D
  exponential response, whose error lives in the tails. At power 4, coverage
  anchors gave 0.38-0.75 times the SROM optimizer's surrogate RMSE in all four
  test cases, including the 120-D benchmark 6, and never starved a cell.
- An anchor fixed at the input mean (``fixed="mean"``). It helped or was
  neutral in every case, and it nests expansion at the mean (one anchor), the
  baseline the paper compares against. For an Empirical distribution the
  default (``fixed="auto"``) fixes the data point nearest the mean instead
  (``fixed="medoid"``), so the expansion the workflow starts from is at an input
  the data produce, not at a ring's empty centre; the other anchors move to
  weighted averages of draws, which need not be draws (decided with the user,
  2026-11-24; wording narrowed 2026-11-25).
- ``SROM.fit`` ties the power to the order (decided with the user, 2026-10-04):
  with one fixed order :math:`p` it uses :math:`q=\max(2,p+1)`; staged or mixed
  orders keep :math:`q=4`, and an explicit ``optimizer_options["power"]`` wins.
  The order-:math:`p` Taylor error integrates
  :math:`\mathbb E\|X-x_k\|^{p+1}`, whose optimal point density is
  :math:`\rho^{d/(d+p+1)}` (Zador; Graf and Luschgy), and power :math:`q` targets
  :math:`\rho^{d/(d+q)}`, so :math:`q=p+1` matches; the default 4 matches
  :math:`p=3`. Measured on Genz test functions in :math:`d=1,\dots,6`: for bounded
  laws the power barely mattered (within 16%), while for Gaussian laws at orders
  5-6 power 4 gave 1.6-14 times the error of :math:`q=p+1`.

**Goal.** Coverage is probability-weighted, so this placement targets moments and
global statistics. The mean benefits from cancelling signed errors, but the
variance and higher moments follow the probability-weighted squared error.
Rare-event probabilities need accuracy near a response-dependent threshold region
in the tails, which no input-only criterion can locate. Response-aware placement
from a first surrogate's tail cells is planned for phase II.

``spread=1.5`` gives a tail-oriented starting set. Anchors are placed on a widened
law (standard normals scaled by ``spread``, mapped through ``transform_uniform``),
and cell masses stay those of the true law. It helps when output extremes follow
input extremes: on benchmark 6 the lower-tail RMSE was 4 times smaller at no
global cost. It hurts when they do not: Ishigami's tail-probability errors grew
from about 6% to about 30%, because its extremes come from interior input
combinations. Input rarity is not output rarity.

Defaults stop when the cost improves by less than ``tolerance`` (relative) and
take one improving inner step per anchor per iteration; each iteration's cost
never increases. A 120-D, 48-anchor placement takes about 10 s. ``SROM.fit``
uses coverage anchors by default; ``anchors="srom"`` selects the input-SROM
optimizer, whose options then go in ``optimizer_options``. ``benchmarks/anchor_placement/compare.py``
reproduces the comparisons.

Locality and anchor budgets
---------------------------

.. autofunction:: honeycomb_uq.anchor_budget

.. autoclass:: honeycomb_uq.AnchorBudget

Each anchor's Taylor polynomial is accurate near the anchor, so what matters is
how close typical inputs lie to their own anchor compared with the mean, where an
expansion at the mean would sit. ``coverage_anchors`` reports this as
``diagnostics["locality"]``:
:math:`\rho=E|x-a(x)|^2/E|x-\mu|^2`, in the cell metric. It warns above
``locality_warning`` (0.8).

The anchors needed for a given locality grow exponentially with the input's
effective dimension: :math:`\rho(K)\approx cK^{-2/d_{\mathrm{eff}}}`.
``anchor_budget`` fits that law from coverage placements at a few anchor counts,
in seconds and without model calls. Measured effective dimensions were about 2.2
for a 2-D Gaussian, 3.0 for a 3-D uniform law, 11 for a 10-D isotropic Gaussian,
2.9 for the 120-D correlated loads (their three input modes), and about 150
for 120 independent loads.

From :math:`d_{\mathrm{eff}}` it recommends the anchors for a target locality, or
for a G-fold RMS gain over the expansion at the mean at Taylor order P, roughly
:math:`K\approx G^{d_{\mathrm{eff}}/(P+1)}`. For a 10-fold gain at order 3 that is
about 6 anchors when :math:`d_{\mathrm{eff}}=3`, about 300 at 10, and impossible
at 120. This is a heuristic: it assumes a convergent series and similar
derivatives across cells, so validate the result.

When the effective dimension is too high, reduce it first. ``directions`` (from
``ActiveSubspace`` or a common local-PCA basis) places every anchor in the mean
plus their span, so the full-space cells become slabs across those directions
and localize in the reduced coordinates. On a 20-D ridge response of isotropic
inputs, the full-space effective dimension was about 22, while along the
response's active subspace it was 2.2. Eight anchors along the subspace gave
a quarter of the full-space placement's error at order 1.

For bounded inputs, the projection of an input onto the subspace can leave the
support even when the input itself is inside it. Placement then uses only the
projected draws that remain inside. The support is a box, hence convex, and each
Lloyd update is a convex combination of those draws, so every anchor lies both in
the subspace and in the support. ``diagnostics["projected_outside_fraction"]``
reports the share dropped (1.6--5.3% on the thermal fin's bounded law), and cell
probabilities still come from the true law. If almost no projections remain
inside, the subspace barely meets the support and placement stops with an error.

``cap_in_plane=True`` places the anchors by coverage of the law of the projection itself: the draws are taken in the
plane, and the cap is a ball in the plane's own whitened coordinates rather than the law's ball in all :math:`d`
coordinates, which barely limits the plane. For Gaussian inputs the plane's coordinates are Gaussian and the cap's
radius is exact; for other independent inputs it is the weighted quantile of a fixed-seed pool of the inputs' draws,
widened along the plane in their normal scores and projected. An empirical law is bounded and has no cap: its points,
projected, are the plane's distribution exactly. A surrogate on these anchors clamps in the plane. The workflow's
supplied directions (``directions`` in :func:`honeycomb_uq.problem`) use it.

.. code-block:: python

   hc.anchor_budget(law, order=3, gain=10).message
   selection = hc.ActiveSubspace(gradient_samples=200).select(seed_anchors, law, model)
   anchors = hc.coverage_anchors(law, 16, directions=selection)
