Surrogate construction and prediction
=========================================

.. autoclass:: honeycomb_uq.SROM
   :members: fit, build, from_jets, refine, release_states, coefficient_rows, coefficients, assign, prepare, to_gpu, predict, predict_truncations, predict_into, make_scratch, moments

Construction paths
----------------------

* ``fit`` combines anchor placement (coverage anchors by default, or the input-SROM
  optimizer with ``anchors="srom"``) and jet-based construction.
* ``build`` starts from an ``InputSROM`` and a derivative provider.
* ``from_jets`` accepts already normalized numeric Taylor coefficients.

All three accept a scalar ``order`` or one nonnegative order per anchor.
Omit ``directions`` for full derivatives; supply a shared ``(D,r)`` basis or
one ``(D,r_k)`` basis per anchor for directional derivatives, including mixed
terms. ``build`` and ``fit`` also accept a ``LocalPCA`` policy in ``directions``;
``build`` and ``from_jets`` accept a frozen ``DirectionSelection`` whose anchors
match. See :doc:`directions` for selection and fallback semantics.
Coefficient rows correspond to original anchor indices. Shape, finiteness, duplicate support, input support,
and configured coefficient limits are checked. ``build`` also checks the provider
shape and anchor-evaluation budget before requesting jets. A PCA policy must first sample geometry to determine
the requested ranks; unsupported ranks then fail before any derivative calls.

``max_coefficient_bytes`` bounds the logical active coefficient payload
(``8*sum(coefficient_counts)``), not peak process memory. Native and Python cell
rows, provider output, schedules, retained prefixes, optional compatibility
matrices, and model temporaries need additional storage. Limits never silently
lower the order.

If an input law is attached, prediction rejects points outside its declared
support. Queries in an unbounded law can still be far outside the optimized
anchor bounds, with no approximation guarantee.

Cell geometry
-------------

.. autofunction:: honeycomb_uq.surrogate.lookup_weights

``from_jets``, ``build`` and ``fit`` take ``metric``. It decides which cell a point
belongs to: cells are Voronoi cells of the weighted distance
:math:`\|w\odot(x-a)\|`. Anchor placement (``coverage_anchors``) and local-PCA
directions use the same metric. Reduced-rank directional cells project
:math:`x-a` onto their basis in the metric, :math:`t=\mathrm{pinv}(DB)\,D(x-a)`
with :math:`D=\mathrm{diag}(w)`, so large-unit inputs do not dominate the
projection; full-rank bases are unaffected. Jets, Taylor polynomials,
predictions, and all inputs and outputs stay in physical units.

- ``"standardized"`` (default) weights each input by the inverse of its marginal
  standard deviation, so inputs count equally whatever their units.
  Correlated Gaussians are scaled per input, not whitened. Without a declared
  law the default falls back to physical units.
- ``"physical"`` uses unit weights.
- An array gives one positive scale per input; distances are measured in
  multiples of it.

Choose ``"physical"`` when inputs share units and their physical geometry is
meaningful, for example a rotated anisotropic law whose principal directions
input PCA should find. Per-input standardization can distort or, for axis-aligned
anisotropy, erase that structure. The local-PCA tutorial is such a case: there
the standardized metric made the reduced surrogate about 25 times less
accurate. Choose ``"standardized"`` (the default) when units differ, as for the
thermal fin.

Weights are normalized by their geometric mean, so laws whose inputs share one
scale (all inputs uniform on the same range, or one Gaussian standard deviation)
take exactly the unweighted lookup. On the thermal fin's Case 2 law, physical
cells left five of seven inputs essentially unresolved, because rho
(standard deviation 886) dominated the distances. Standardized cells resolve
all seven. ``surrogate.lookup_metric`` and
``construction_diagnostics["lookup_metric"]`` record the choice. Refinement
keeps it, and ``save`` stores it; files from before the metric existed load
with physical cells, as they were built. Distances returned by ``predict_into``
are in the metric.

Targeted refinement
-----------------------

``refine`` returns a new surrogate in which the cells named in ``orders`` (a
mapping from original anchor ID to new order) have new orders. Only raised
cells receive new jets, from the same provider that built the surrogate or from
supplied rows in ``jets``. Lowering an order truncates the stored jet without a
provider call, because coefficients are stored lowest degree first. All other
cells keep their coefficients bit for bit, and the original surrogate is not
modified. Anchors, bases, ranks, and the partition never change.

The new snapshot shares immutable geometry, unchanged coefficient rows and
existing rank/order schedules with its source. It copies new coefficient data
only for raised cells; truncations retain views of the original cell row. It
does not repack unchanged jets, recopy coordinate maps, or reconstruct active
schedules. An ``O(n_cells)`` reference table and diagnostics are still copied.
There is no chain of ancestor atlases or global schedule cache, and snapshots
can be independently destroyed or evaluated concurrently.

Schedules store only a parent term, variable and total degree per monomial.
The graded recurrence emits these directly in ``O(M+r)`` work/storage for ``M``
terms in rank ``r``, with no dense exponent table or exponent-vector search tree.
CPU evaluation and CUDA export use the same native schedule. The public
``multi_indices`` function still returns its requested dense exponent array.

Truncation avoids a coefficient copy but retains that cell's original backing
row. Consequently its retained bytes can exceed its logical active bytes, even
after the parent surrogate is deleted. Rebuilding from ``coefficient_rows``
compacts this storage when reclaiming it is more important than avoiding copies.
Unchanged cells never retain an entire old packed coefficient matrix.

These changes support efficient order refinement for the current method.
Spatial refinement, moving anchors and changing bases within ``refine`` remain
outside the API; geometry and cell expansions are separate internally to support
future work. A new ``to_gpu()`` call still creates a complete device snapshot;
incremental device-coefficient updates are not implemented.

.. code-block:: python

   refined = surrogate.refine(model, orders={2: 4, 5: 4, 8: 4})

Before any provider call, ``refine`` checks anchor IDs and orders, provider
identity and shape support, ``max_model_evaluations`` (one per raised cell), and
coefficient limits. It never lowers an order to fit a limit. A provider failure
leaves the original surrogate usable.

Incremental providers
^^^^^^^^^^^^^^^^^^^^^^

A model that implements the residual method itself (for example, an
OTI-enabled MFEM application) can keep a state per anchor and extend it to
higher orders instead of rerunning. Such a provider implements ``open``,
``extend``, and ``release`` (see :doc:`../MODEL_INTEGRATION`). ``build`` then
opens a state for every anchor, keyed by ``(construction_id, anchor_id)``;
``refine`` extends only the raised cells. The state stays inside the model; only
response jets are returned. If a state is missing, ``refine`` opens a fresh one
at the new order and records the rerun. ``release_states=True`` (on ``build`` or
``refine``) uses the rerun path and keeps no states, and
``surrogate.release_states(model)`` discards a construction's states, which
refined surrogates share. ``max_state_bytes`` bounds the provider's estimated
retained state before any model work. Other providers are rerun at the new order.

``construction_diagnostics`` accumulates across refinements:
``model_evaluations``, ``generated_coefficients`` (provider-generated, not
supplied; an extension counts only the coefficients it adds),
``superseded_coefficients`` (rows replaced by rerun jets), ``order_history``
(each cell's sequence of orders), and ``refinements`` (one entry per call, listing
raised, extended, rerun, and truncated cells as ``[cell, old, new]``). It also
records ``construction_id``, ``provider_states``, and ``state_bytes_estimate``.

``construction_diagnostics["atlas_storage"]`` reports native numeric payload:
logical and retained coefficient bytes, geometry bytes, unique active schedule
bytes, cell ownership/evaluation table bytes, new coefficient/schedule bytes allocated by
this build or refinement, reused unchanged cell count, and whether geometry is
shared. These are payload accounting values, excluding allocation headers,
container nodes, Python/provider storage and temporaries; they are not process
RSS or a total-memory limit. Shared payload is counted once within a snapshot
but appears in both snapshots' accounting if both reference it.

Prediction buffers
----------------------

``predict`` accepts a two-dimensional query array and returns a one-dimensional
result. With ``return_cells=True`` it also returns selected anchor IDs.
``predict_into`` requires native, aligned, contiguous buffers:

.. list-table::
   :header-rows: 1

   * - Buffer
     - Shape
     - Type
   * - Queries
     - ``(n_queries, dimension)``
     - ``float64``
   * - Output
     - ``(n_queries,)``
     - writable ``float64``
   * - Scratch
     - returned by ``make_scratch()``
     - writable ``float64``
   * - Optional cell IDs
     - ``(n_queries,)``
     - writable ``uintp``
   * - Optional squared distances
     - ``(n_queries,)``
     - writable ``float64``

Buffers must not overlap. Use separate scratch/output arrays for concurrent
calls. An exception can leave a caller-owned output partially written; do not
consume it as a completed batch.

Reusable assignment and CPU parallelism
---------------------------------------

``assign(x)`` returns nearest-anchor IDs without evaluating Taylor polynomials.
``prepare(x)`` creates an immutable snapshot of points and IDs, preserving query
order, and budgets optional coordinate caches and stable cell groups. Pass it to
``predict``, ``predict_truncations``, or ``predict_into`` to skip lookup and reuse
compatible coordinates. ``predict_into`` accepts output and scratch but no
cell-ID or distance output; use ``prepared.cell_ids`` directly.

.. code-block:: python

   prepared = surrogate.prepare(points, threads=4)
   values = surrogate.predict(prepared, threads=4)
   truncations = surrogate.predict_truncations(prepared, threads=4)
   estimate = prepared.moments(surrogate, orders=(1, 2), threads=4)
   print(prepared.cache_info)

The default ``max_cache_bytes=64*1024**2`` bounds additional owned cache payload.
Grouping takes priority: it stores one ``uintp`` permutation entry per query
and four ``size_t`` values per occupied cell. Grouped coordinates store
``8*sum(rank[cell_id])`` bytes, in contiguous coordinate arrays within each cell.
With grouping disabled, coordinates use ``8*N*max_rank`` bytes. A feature that
does not fit is omitted, preserving correct evaluation. Set
``max_cache_bytes=0`` for assignment-only preparation, or independently disable
``cache_coordinates`` and ``group_by_cell``. ``cache_info`` reports the features
and payload sizes at preparation time; it returns a fresh dictionary.

Grouped evaluation processes up to 32 points from the same cell together,
reusing coefficients and schedules while vectorizing across points. Outputs and
IDs remain in the original query order. Each point retains the scalar
coefficient summation order. Additional polynomial workspace is bounded to
256 KiB per worker; very large schedules use scalar scratch instead. This is
separate from the persistent cache budget and the usual scalar scratch.

Preparation validates input support once; reuse with the same distribution object
does not repeat that support check. The destination surrogate must have identical
ordered anchors. Changing coefficients or orders reuses coordinates. Changed
bases or ranks recompute coordinates during evaluation, retaining the cell
grouping. ``new_surrogate.prepare(prepared)`` refreshes the cache without
repeating assignment or copying the original immutable points and IDs.
Moving, inserting, deleting, or reordering anchors
requires preparing again. Prepared arrays have immutable backing storage and own
``8*N*D + sizeof(uintp)*N`` bytes in addition to cache payload. The plan shares its
source atlas geometry but retains no coefficients. The budget excludes this
shared geometry, allocator headers, original points/IDs, construction temporaries
(including O(number of cells) counters) and evaluation workspace; it is not a
process-memory limit. Stratified samplers and staged order selection use known cell
IDs directly without repeating assignment.

CPU assignment, preparation, prediction and streaming moments accept ``threads``:
one by default, zero for up to eight hardware workers, or a positive explicit
count (at most 1024). Worker counts are limited to at most one per 256 queries;
smaller batches run serially. Each worker has independent scratch allocated once
per call. The Python GIL is released and all workers join before return or error.
Floating-point reduction order within each query is independent of worker count.
Preparation uses workers for assignment; building groups and coordinates is
currently serial. Grouped prediction partitions the grouped point sequence, so
even one heavily populated cell can use multiple workers.

The distance filter uses independent float64 accumulation lanes. A conservative
roundoff envelope sends close distances, ties, and extreme scales to the ordered
long-double reference; the lowest original anchor index wins ties. Requested
squared distances are recomputed with long-double accumulation. Builds using
``-ffast-math`` are unsupported because they invalidate those error checks.

.. autoclass:: honeycomb_uq.PreparedPoints
   :members: predict, predict_truncations, moments, output_distribution, cache_info

Optional CUDA evaluation
-------------------------

``surrogate.to_gpu()`` creates a device snapshot. CuPy is imported only for this
explicit operation and is not a dependency of CPU use. Install a wheel matching
the CUDA toolkit as described in the `CuPy installation guide
<https://docs.cupy.dev/en/stable/install.html>`_.

.. code-block:: python

   gpu = surrogate.to_gpu()
   device_points = gpu.prepare(prepared)  # upload CPU points and existing IDs
   device_values = gpu.predict(device_points)  # CuPy array
   host_values = device_values.get()           # optional explicit download
   estimate = gpu.moments(device_points, orders=(1, 2))

``gpu.prepare`` also accepts host or CuPy arrays and assigns them on the GPU.
Lookup scans tiles of anchors with a fixed-size block reduction and no dense
``N*K`` distance array. Close/overflowed/underflowed comparisons are resolved by
the CPU; ``assignment_fallback_count`` reports how many points needed that path.
Custom distribution support checks run on the host during preparation, including
for device input. Reuse with the same distribution object avoids this transfer.

Prepared device storage is ``8*N*(D + max_rank + 1)`` bytes for points, coordinates
and IDs, excluding the atlas, construction temporaries and allocator cache.
``predict`` and ``predict_truncations`` tile monomial workspace to
``max_workspace_bytes`` (default 64 MiB); the limit excludes resident arrays and
output. A budget smaller than one point's monomials raises. GPU evaluation uses
float64 with fused multiply-add disabled; numerical agreement is tested, but
bitwise identity of predictions or reduction results across devices is not
guaranteed. A scalar error check synchronizes each prediction call.

Prepared device points can be reused by a new GPU snapshot after coefficient or
order refinement. ``new_gpu.prepare(old_device_points)`` recomputes cached
coordinates when bases change, retaining IDs. Changed anchors are rejected.
Use the owning CUDA device and stream; synchronize explicitly before sharing
prepared data between streams. Public point/ID properties return device copies
to protect cached geometry. Download values only when needed; ``gpu.moments``
reduces on-device and transfers only summary statistics and cell counts.

Both prepared moment APIs assume the supplied points are IID draws from the
desired input law. They accept no importance weights, generate no random points,
and return ``seed=None``. Use ``SROM.moments(sampler="stratified")`` for weighted
stratified integration. Streaming sampling itself remains on the CPU.

.. autoclass:: honeycomb_uq.cuda.CudaSROM
   :members: prepare, predict, predict_truncations, moments

.. autoclass:: honeycomb_uq.cuda.CudaPreparedPoints
   :members: points, cell_ids

Output statistics
---------------------

.. autoclass:: honeycomb_uq.MomentEstimate

The result records sample count, requested raw moments, mean, variance,
mean standard error, cell counts, seed, and batch size, plus ``sampler``,
``raw_moment_standard_errors``, ``variance_standard_error`` (stratified only), and
``diagnostics`` (stratified and prepared estimates). All standard errors measure integration
uncertainty, not surrogate approximation error.

``moments`` never multiplies values by fitted SROM probabilities, and performs no
original-model evaluations. A declared distribution is required.

* ``sampler="iid"`` (default): fresh IID draws from the joint law. Variance uses a
  stable centered accumulator with denominator N; the mean's standard error uses
  the sample variance with denominator N-1; cell counts sum to N.
* ``sampler="stratified"``: each cell is drawn from its own
  defensive importance-sampling proposal (see :doc:`orders`). ``n_samples`` final
  draws are allocated by ``allocation`` (``"neyman"``, ``"proportional"``, or
  ``"equal"``) with at least ``min_cell_draws`` per cell, using an independent
  pilot of ``pilot_samples`` draws. Because cell masses sum to one, each
  statistic is estimated as ``c + sum_k I_k[h - c]`` with ``c`` from the pilot,
  which stays unbiased and keeps mass noise from multiplying a large response
  offset; the order-zero raw moment is exactly 1. The variance uses the pilot
  shift and a delta-method standard error. ``cell_counts`` holds in-cell draws per
  cell; ``diagnostics`` holds the allocation, cell masses, effective sample sizes,
  acceptance, and the mass-sum check. ``seed`` must be a nonnegative integer.

In tests so far, stratified moments were less efficient than IID for global
moments of well-behaved responses (efficiency 0.1 to 0.9 in variance terms) and
more efficient for a tail-dominated second moment (about 9x). For nearly
degenerate correlated laws in high dimension the stratified proposal performs
poorly. IID is therefore the default; use ``sampler="stratified"`` mainly for
statistics dominated by rare cells.

Cell metadata and basis validation
--------------------------------------

``orders``, ``ranks``, ``coefficient_counts``, and ``coefficient_offsets`` are
read-only arrays in original anchor order. ``directions`` and ``coordinate_maps``
are tuples of read-only matrices for directional models, or None for full models.
``coefficient_rows`` is always a tuple of immutable per-cell arrays and does not
pack or copy data on access. Prefer it when inspecting individual cells or
passing rows to ``from_jets``. Unchanged rows are shared across refinements.
``coefficients`` remains a two-dimensional array for a uniform full atlas, now
materialized and cached on first access for compatibility. That matrix is an
additional coefficient-sized allocation and is never used by prediction or
refinement. Directional and nonuniform full atlases return the row tuple
directly. There is no eager packed Python coefficient array.
``coefficient_count`` gives the maximum row size for compatibility; use
``coefficient_counts`` for individual cells. Always allocate scratch using
``make_scratch()``.

A direction basis must have independent columns. SVD rejects numerical rank
deficiency using ``eps * max(D,r) * largest_singular_value``. The default
``max_basis_condition=1e10`` also rejects ill-conditioned bases; it is configurable,
finite, and at least one. Condition numbers are recorded in
``construction_diagnostics``. No columns are dropped or normalized silently.
Changing the basis requires compatible regenerated/transformed jets.

Directional coordinates use the precomputed pseudoinverse. A full-rank basis is
a change of coordinates; a reduced basis projects the displacement and can miss
response variation even at high Taylor order. Anchor lookup uses the cell
metric (see "Cell geometry" above).

Derivative provider and layout
----------------------------------

.. autoclass:: honeycomb_uq.SparrowModel
   :members: preflight, jets, preflight_directional, directional_jets

The bundled models support orders 0–6: ``polynomial`` in dimension 2,
``ishigami`` in dimension 3, ``exp`` in dimension 1, ``honeycomb`` (three
cosine waves at 120 degrees, a hexagonal pattern) in dimension 2, and
``quadratic`` in dimensions 1–3. The ``ridge_polynomial`` and ``honeycomb_ridge`` tutorial models
(``honeycomb_ridge``: the honeycomb function of two directions plus a small bowl in every input) support
full jets in dimension 20 at orders 0–2. Directional jets support ranks 1–3 and orders 0–6
for these models; ``quadratic`` also accepts any positive physical dimension
in directional mode. The other models retain their specified physical dimensions.
Unsupported shapes raise before derivative construction. Custom C++ adapters and
supplied jets can use other ranks/orders subject to resource limits.
See :doc:`../MODEL_INTEGRATION` for custom C++ models and numeric jet providers.

.. autoclass:: honeycomb_uq.CppModel
   :members: preflight, jets, values

``CppModel`` loads a model of your own, compiled from C++ with SPARROW: the
model is written once, templated on the number type, and a three-line source
file exports it with ``HONEYCOMB_EXPORT_MODEL(Model, inputs, highest_order)``
from ``honeycomb_uq/export.hpp`` (:doc:`cpp`). Build that file into a shared
library with SPARROW's include folder and ``include_dir()`` on the include
path. The library has no Python dependency, so one build serves every Python.

.. autofunction:: honeycomb_uq.include_dir

.. autofunction:: honeycomb_uq.multi_indices

The layout is graded total degree, with earlier exponents descending inside a
degree. Every coefficient is :math:`D^\alpha f/\alpha!`. The generic supplied-jet
evaluator does not inherit the bundled provider's order-six ceiling, but its
resource limits still apply.
