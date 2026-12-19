# Derivative providers and coefficient contract

The first implementation uses the external SPARROW C++ library for full
and mixed directional derivatives. A value-only Python callable or executable is not automatically
differentiated. There are three integration paths.

## Compiled example models

`SparrowModel(name)` dispatches to scalar-templated C++ models in
`include/honeycomb_uq/sparrow_adapter.hpp`. The Python registry currently contains
`polynomial` (2 inputs), `ishigami` (3), `exp` (1), `honeycomb` (2), and `quadratic` (1–3), for
orders 0–6. `preflight(dimension, order)` rejects unsupported combinations.
The `ridge_polynomial` and `honeycomb_ridge` tutorial models additionally support dimension 20 at
full orders 0–2 (`honeycomb_ridge`: the honeycomb function of two directions plus a small bowl in every input). Order zero evaluates the scalar part without seeding nonexistent derivatives.

## Your own C++ model

```cpp
#include "honeycomb_uq/sparrow_adapter.hpp"

auto model = [](const auto& x) {
    return x[0]*x[0]*x[1] + x[1]*x[1]*x[1];
};
std::vector<double> anchors = {-1.0, 0.0, 1.0, 2.0};
auto coefficients = honeycomb::uq::full_jets<2, 3>(anchors.data(), 2, model);
honeycomb::uq::FullAtlas atlas(2, 2, 3, anchors, coefficients);
```

The model receives `std::array<oti::otinum<D,P>,D>`. Use scalar-generic arithmetic
and SPARROW-compatible functions. For transcendental functions a typical pattern
is `using std::sin; using oti::sin;` followed by unqualified `sin(x)`.
Compiling the adapter at a new shape is explicit; no claim of runtime arbitrary
instantiation is made. Validate coefficient/storage costs before choosing a large
shape. The adapter reads coefficients by multi-index rather than assuming that
SPARROW's internal storage layout matches the surrogate.

To use the model from Python, export it from a source file of its own and build
that file into a shared library:

```cpp
#include "honeycomb_uq/export.hpp"
#include "my_model.hpp"
HONEYCOMB_EXPORT_MODEL(MyModel, 2, 6)     // 2 inputs, TSEs of orders 0..6
```

with SPARROW's include folder and `honeycomb_uq.include_dir()` on the include path
(for example `c++ -O2 -std=c++17 -shared -fPIC -I<sparrow>/include -I<include_dir>
my_module.cpp -o libmy_model.so`). `MyModel` is default-constructible and its
templated `operator()` takes `std::array<T, D>`. Then
`honeycomb_uq.CppModel("libmy_model.so")` is a provider like `SparrowModel`: give it
to `Study.drive` or `SROM.build`. Its TSEs come from `jets`, and its plain runs from
`values`, which runs the model on doubles. A C++ exception in the model becomes a Python
`RuntimeError` with its message, which the workflow records as a failed run. The
library has no Python dependency. Directional TSEs are not exported yet; the
standalone C++ test demonstrates the adapter on its own.

## External normalized jets

```python
import honeycomb_uq as hc

support = hc.InputSROM([[0.0, 0.0]], [1.0])
# Basis: 1, dx0, dx1, dx0^2, dx0*dx1, dx1^2
surrogate = hc.SROM.from_jets(
    support, [[1.0, 1.0, 2.0, 1.0, 1.0, 2.0]], order=2
)
```

Supply all coefficients through the requested total order. They are normalized
Taylor coefficients `c_alpha = D^alpha f / alpha!`. Mixed terms are single
multi-index entries; do not flatten a dense Hessian or tensor into this array.
`hc.multi_indices(dimension, order)` provides the ordering. The evaluation point
uses displacement from its nearest anchor in the same physical coordinates.

For high-level construction, a provider may implement:

- `preflight(dimension, order)`: reject unsupported shapes before model work.
- `jets(anchors, order)`: return finite normalized coefficients with shape
  `(n_anchors, choose(dimension + order, order))`.

`SROM.build` preflights distinct support, shape, coefficient storage, and the
anchor-evaluation budget before calling `jets`. A provider must perform one jet
evaluation per anchor without unreported retries for this budget accounting to
apply. Internal solver evaluations and provider/model working memory are not
bounded by the coefficient-storage limit. Failures propagate; no partial atlas
is returned. Per-anchor checkpoints/resume are a later construction milestone.

The cap `max_coefficient_bytes` covers the logical active coefficient payload,
not peak process memory. Provider output, Python-owned cell rows, native cell
rows, retained truncation backing, lazily requested compatibility matrices,
compact schedules, and model temporaries also consume memory. The native
evaluator has a one-million-coefficient-per-cell guard and may be given a lower
limit. These limits never silently reduce the requested order.

## Directional and nonuniform construction

`SROM.build`, `fit`, and `from_jets` accept `order=p` or a sequence of one order
per anchor. `directions=None` selects full derivatives. For directional jets,
supply a shared `(D,r)` matrix or a sequence of `(D,r_k)` matrices. Rows in a
supplied jet sequence have `choose(r_k+p_k,p_k)` entries, including every mixed
term. Prediction uses `B_k^+ (x-a_k)`, not a transpose unless the columns are
orthonormal. The SVD preflight preserves directions, rejects numerical rank
deficiency/poor conditioning, and records condition numbers.

A directional provider implements:

- `preflight_directional(dimension, rank, order)`: reject unsupported shapes.
- `directional_jets(anchors, bases, order)`: accept `(n,D)` anchors and `(n,D,r)`
  physical seed bases, returning normalized `(n, choose(r+order,order))` jets.

Construction preflights **all** requested shapes before any derivative calls,
then batches cells sharing a rank/order and restores original anchor indexing.
The provider must use one OTI/model execution per anchor for the declared budget.
Construction remains atomic: provider failures return no partial surrogate.

## Refinement

`SROM.refine` requests jets only for cells whose order is raised, through the
same `jets` or `directional_jets` methods and after the same preflight. It checks
the provider's identity against the one that generated the surrogate's jets:
`SparrowModel` records `SPARROW:<name>`, and a custom provider can set a
`provider_id` string (otherwise its class name is used).

## Incremental providers

A model that implements the residual method itself, such as an OTI-enabled
MFEM application, can extend each anchor's jet from a saved state instead of
rerunning. This library does not lift jets; it only orchestrates these calls:

- `open(keys, anchors, bases, order)`: build and keep a state per anchor at
  `order`; return the response jets, shape `(n, choose(r+order, order))`. `bases`
  is an `(n, D, r)` array, or `None` for full derivatives.
- `extend(keys, order)`: return jets at `order` from saved states, lifting further
  when `order` exceeds a state's saved order and returning the prefix otherwise.
  Raise `KeyError` for any key without a saved state.
- `release(keys)`: discard saved states, ignoring unknown keys.
- `estimate_state_nbytes(rank, order)` (optional): per-anchor storage estimate
  used by `max_state_bytes`; without it, retained storage is reported as unknown.

Keys are `(construction_id, anchor_id)` pairs. `SROM.build` creates the
construction ID and `refine` carries it forward, so surrogates refined from the
same build share states; a state is determined by the model, anchor, and basis.
The provider also keeps the ordinary `preflight`/`jets` (or directional)
methods, which are used when `release_states=True`. Extended jets must equal a
direct build at the same order to rounding; the model is responsible for testing
its lifting. How the state is stored (for example, whether the factorization is
kept) is the model's choice, and the state never crosses the interface.

The compiled Python directional registry supports ranks 1–3 and orders 0–6.
Physical dimensions follow the model definitions; `quadratic` supports arbitrary
positive physical dimension in directional mode. These are compilation limits,
not mathematical restrictions on the atlas.

The generic C++ adapter is `directional_jets<R,P>(anchors, count, dimension,
bases, model)`, with bases stored row-major `(count, dimension, R)`. The model
receives `std::vector<oti::otinum<R,P>>` of length `dimension`. A scalar-generic
container model works with both adapters. The adapter seeds each column directly;
it does not first generate a full jet. Its low-level contract assumes the caller
has checked basis independence and conditioning. The C++ `CellAtlas` takes packed
row-major coordinate maps `B_k^+`; its numeric checks cannot establish whether a
caller-provided map is the correct pseudoinverse. The Python construction path
computes and validates these maps.

`directions=LocalPCA(...)` in `SROM.build` or `fit` selects bases from a separate
joint-law geometry sample before provider preflight. No response calls occur in
selection. To inspect/reuse the selection, call `policy.select(input_srom, law)`
and pass its `DirectionSelection` to construction. Supplied jets must already
correspond to these frozen bases; `from_jets` rejects an unfrozen policy.
Unsupported selected shapes stop construction without silently reducing ranks.
Automatic local order selection remains planned.
