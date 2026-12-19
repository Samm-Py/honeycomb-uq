Local covariance direction selection
========================================

.. autoclass:: honeycomb_uq.LocalPCA
   :members: select

``LocalPCA(...).select(input_srom, distribution)`` returns frozen directions for
already finalized anchors. Alternatively pass the policy as ``directions=`` to
``SROM.build`` or ``SROM.fit``. In ``fit``, selection occurs after input SROM
optimization. The resulting ``surrogate.direction_selection`` retains the
selection and ``construction_diagnostics['direction_selection']`` contains an
independent copy of its report. ``elapsed_seconds`` for a build with an inline
policy includes selection; with a reused selection it excludes that earlier work.
Geometry timings are separately available in the selection diagnostics.

``SROM.from_jets`` accepts a frozen ``DirectionSelection``, but rejects a
``LocalPCA`` policy: coefficients must already correspond to known bases.
A frozen selection cannot be reused after anchors are moved or reordered.
Reusing it does not draw new samples; its statistics continue to describe its
original geometry sample, even if another integration law is later attached.

Rank and sample decisions
-----------------------------

The selector samples the original joint law, assigns cells with the cell metric
(``metric``, standardized by default; see ``lookup_weights``), and accumulates
centered sample covariances of the metric coordinates with denominator
``cell_count - 1``. Bases are converted back to physical coordinates; eigenvalues,
retained-variance fractions, and discarded offsets are in the metric. With
``metric="physical"`` everything is in physical units. Correlated inputs are
not whitened. No response calls or optimized SROM weights are used. A selection
can be reused only under the metric it was estimated with. Eigenvalues are sorted from largest to smallest. The
smallest rank meeting ``variance_fraction`` is used, subject to the explicit
minimum and maximum. A rank cap that misses the target is reported.

At least ``max(min_cell_samples, dimension + 1)`` observations are required per
cell. The initial ``geometry_samples`` expand only if a cell is unresolved.
Each round targets ``min(max_geometry_samples, max(2*N, N + batch_size))`` total
draws. All cells receive the appended joint samples and decisions are recomputed.
The algorithm stops once all cells resolve, or at the total sample budget.
Sparse cells have no automatically invented directions.

The covariance must have full numerical rank. Its eigenvalue rank threshold is
``eps * dimension * largest_absolute_eigenvalue``; negligible negative roundoff
is clipped, whereas material negative eigenvalues are unresolved. ``trace_atol``
is an absolute covariance-trace threshold in squared physical input units.
The default zero detects zero trace; positive settings let users define an
application-specific minimum spread.

Adjacent eigenvalues are grouped when their gap is at most ``tie_rtol`` times
the larger eigenvalue. A cutoff is expanded to include the entire connected
group. If this would exceed ``max_directions``, the cell remains unresolved.
Eigenvector signs make the largest-magnitude component positive. Vectors inside
a repeated-eigenvalue subspace can still vary between linear algebra libraries;
compare their projectors, not individual components. Near-tie detection is a
numerical rule, not a confidence statement about the population eigensystem.
Minimum occupancy likewise does not certify covariance-estimation accuracy.

Explicit fallbacks and failures
-----------------------------------

After exhausting the geometry budget, an unresolved cell requires an explicitly
supplied fallback or construction raises ``DirectionSelectionError``. Fallbacks
may be a shared ``(D,r)`` matrix, a sequence of per-anchor matrices, or a dictionary
mapping affected anchor IDs to matrices. All supplied fallbacks are validated
before sampling. Their ranks must respect the policy's minimum/maximum; they
must also satisfy the normal supplied-basis independence/conditioning checks.
Fallback values are preserved, including non-unit magnitudes.

The selector does not query provider capabilities. Construction checks every
selected rank/order before any derivative-model call. An unsupported or
oversized choice fails; it does not silently reduce the rank or alter the basis.
Use explicit ``select`` followed by ``build`` when you want to inspect or retain
the geometry result before derivative preflight.

.. autoclass:: honeycomb_uq.DirectionSelectionError

The exception exposes ``unresolved_cells`` and ``diagnostics``. No response model
has been evaluated at this stage. Invalid configuration, invalid sampler output,
numerical failures, and storage-limit failures can instead raise ordinary
``ValueError`` or a numerical exception.

Selection results and diagnostics
-------------------------------------

.. autoclass:: honeycomb_uq.DirectionSelection
   :members: ranks, for_input

The result holds read-only ordered support, bases, counts, cell means, and sorted
eigenvalues. Eigenvalues are NaN where sample adequacy prevented an eigensolve;
empty-cell means are NaN. These missing statistics are not estimates of zero.
The diagnostics are a JSON-serializable dictionary with ``None`` for missing
scalar/vector summaries. It records:

* Seed, batch size, sample limits, used draws, and sampling rounds.
* Effective occupancy threshold, rank settings, trace/tie thresholds, and storage.
* Geometry sampling/assignment, covariance accumulation, and eigensolve work.
* Cell occupancy and empirical mass, covariance rank, required/selected rank,
  retained variance, and whether the variance target was met.
* ``status``: ``selected``, ``rank_capped``, ``fallback``, or ``unresolved``.
* ``pca_status``: the original PCA outcome, preserved after fallback. Failures
  include ``insufficient_samples``, ``zero_trace``, ``rank_deficient_covariance``,
  ``non_psd_covariance``, and ``ambiguous_cutoff_at_rank_cap``.
* The discarded component of the cell-mean displacement from the Taylor anchor,
  its norm, and whether a tied cluster was expanded.

A fallback's retained fraction, when estimable, describes the supplied span;
it does not erase a sampling or identifiability failure. A selected/capped status
is a geometry decision, never a certificate of response accuracy.

Memory and reproducibility
------------------------------

Samples are processed in batches rather than retained in full. The dense
scatter accumulator requires ``8 * n_cells * dimension**2`` bytes;
``max_covariance_bytes`` checks this amount before sampling. It is not a peak
process-memory limit: sample batches, sorting, means, spectra, retained bases,
per-cell eigensolver workspace, and library/model memory are additional.
Large-dimensional covariance methods remain a future optimization.

Record the seed and batch size. Repeatability is expected for identical settings
and numerical libraries; some samplers consume their random stream differently
when batch sizes change. Use separate seeds for anchor construction, geometry,
subsequent order-selection pilots, final integration, and response validation.
See :doc:`../tutorials/many_inputs` for both kinds of directions in the workflow.

Response-driven directions (active subspaces)
-----------------------------------------------

.. autoclass:: honeycomb_uq.ActiveSubspace
   :members: select

Directional jets pay off for two different reasons:

- Input-driven: the input law concentrates in a few directions. Local PCA finds
  them from input samples alone.
- Response-driven: the inputs may be spread evenly, but the response varies along
  a few directions. Only the response's gradients reveal those directions: the
  active subspace, the dominant eigenvectors of :math:`C=E[\nabla f\,\nabla f^T]`.

``ActiveSubspace`` estimates :math:`C` from order-1 jets at IID samples of the law.
It uses full jets when the provider has them and directional jets along blocks of
coordinate directions otherwise; ``max_model_evaluations`` bounds those jet
requests before any model call. It returns one basis for every cell; per-cell
active subspaces are planned. Gradients are taken in the cell metric,
:math:`\nabla_z f=\nabla_x f/w`, and bases are returned physically as
:math:`V/w`. With the metric projection of directional cells, a ridge
function :math:`g(U^Tx)` is then reproduced exactly once the subspace is
found.

.. code-block:: python

   surrogate = hc.SROM.build(anchors, model, order=2, distribution=law,
                             directions=hc.ActiveSubspace(gradient_samples=200))
   surrogate.construction_diagnostics["direction_selection"]["eigenvalues"]

On the 120-D implicit system with independent loads, input PCA saw no structure
(every eigenvalue held 0.8% of the input variance), while one response direction
held 99.8% of the gradient variance. On the 20-D ridge polynomial with isotropic
inputs, local PCA capped at rank 3 retained under half the input variance and
gave a normalized error above 0.1. ``ActiveSubspace`` found the exact rank-2
ridge from 100 gradient jets and gave an exact surrogate. The selection's
``diagnostics`` record the spectrum, explained fractions, rank, gradient source,
and model evaluations.

Choosing the rank: projection floors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A surrogate along :math:`r` directions cannot beat its projection floor, the error
of the model with the remaining directions frozen, whatever its order or anchor
count. The Poincaré inequality bounds that floor from the eigenvalues
(Constantine, Dow, and Wang, 2014):

.. math::

   E\bigl[(f-E[f\mid V_r^Tz])^2\bigr]\le C_P\sum_{j>r}\lambda_j,

where :math:`C_P` is the input's Poincaré constant in metric coordinates. Every
selection reports ``diagnostics["predicted_floor"]``, the relative floor
:math:`\sqrt{C_P\sum_{j>r}\lambda_j}/\mathrm{std}(f)` for each rank :math:`r`, with
:math:`\mathrm{std}(f)` taken from the response values the order-1 jets already
contain, so no model calls are added. ``diagnostics["floor_bound"]`` says whether
the bound is ``"rigorous"`` (Gaussian laws, where :math:`C_P` is the largest
eigenvalue of the metric-coordinate covariance) or ``"indicative"`` (other laws,
using the largest metric-coordinate variance; a lognormal input has no finite
Poincaré constant).

The floor scales like the square root of the unexplained gradient energy, so the
default rule, the smallest rank holding ``variance_fraction=0.99`` of the energy,
can still leave a floor near 10%. On the thermal fin at 450 s, two directions held
99.6% of the energy and left a 9% floor; on the 120-D implicit system with
independent loads, three held 99.9% and left 4.3%. Set ``target`` to choose the
smallest rank whose predicted floor is at most that relative RMSE instead:

.. code-block:: python

   selection = hc.ActiveSubspace(gradient_samples=200, target=0.01).select(anchors, law, model)
   selection.diagnostics["rank"], selection.diagnostics["floor_at_rank"]

If ``max_directions`` prevents meeting the target, the status is
``"target_not_met"`` and the largest allowed rank is used. The prediction bounds
the best ridge approximation; anchors and order then decide how close a surrogate
gets to it.
