# Prepared CPU evaluation

This benchmark separates coordinate caching from grouped polynomial evaluation.
All four variants reuse the **same existing cell assignments**. The baseline is
the existing scalar, assignment-only evaluation path; these numbers do not
include nearest-anchor lookup, input optimization, direction selection, sampling,
or derivative-model evaluations. Directional derivatives are still generated
directly by the model. Only integration-point coordinate transformations and
polynomial evaluation change here.

`results.json` records every timing sample, CPU/compiler/Python/NumPy versions,
cache payload sizes, and source hashes. Measurements use the Ryzen 7 5800HS under
WSL, a Release GCC build, and one BLAS/OpenMP thread. Each reported median uses
five samples of five repeated predictions in one process, after warmup. The
preparation measurements use five individual calls. These are workload-specific
measurements, not whole-application speedups or a claim about other hardware.

Seed 912 generates nonzero random coefficients, random anchors, non-anchor
queries, and dense orthonormal directional bases. The mixed case cycles through
rank/order pairs (1,0), (3,2), and (8,6), with a different basis per cell. Before
timing each variant, predictions and every Taylor prefix must match the
assignment-only result bit for bit.

## Single-thread prediction

| D | Rank | Order | Cells | Queries | Assignment only (ms) | Coordinates (ms) | Grouping (ms) | Both (ms) | Both speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 3 | 2 | 256 | 8192 | 2.724 | 0.098 | 2.666 | 0.042 | 65.09x |
| 120 | 3 | 6 | 1200 | 65536 | 29.133 | 4.556 | 32.825 | 1.845 | 15.79x |
| 120 | 3 | 6 | 1 | 8192 | 2.973 | 0.482 | 2.324 | 0.233 | 12.77x |
| 120 | 120 | 1 | 64 | 8192 | 1.508 | 0.852 | 1.340 | 0.714 | 2.11x |
| 120 | 120 | 2 | 64 | 8192 | 50.729 | 52.018 | 17.176 | 17.004 | 2.98x |
| 20 | 20 | 3 | 64 | 8192 | 12.068 | 12.308 | 5.308 | 5.517 | 2.19x |
| 120 | 1/3/8 | 0/2/6 | 256 | 16384 | 16.601 | 11.732 | 13.494 | 5.156 | 3.22x |
| 120 | 3 | 2 | 256 | 32 | 0.011 | 0.002 | 0.011 | 0.003 | 3.98x |

## Four-worker prediction and preparation

| D / rank / order | Cells / queries | Baseline (ms) | Both (ms) | Both preparation from assigned (ms) | Both cache (MiB) |
|---|---|---:|---:|---:|---:|
| 120 / 3 / 2 | 256 / 8192 | 1.157 | 0.189 | 2.522 | 0.257 |
| 120 / 3 / 6 | 1200 / 65536 | 8.467 | 1.172 | 34.196 | 2.034 |
| 120 / 3 / 6 | 1 / 8192 | 1.216 | 0.279 | 2.554 | 0.250 |
| 120 / 120 / 1 | 64 / 8192 | 0.873 | 0.423 | 4.045 | 7.564 |
| 120 / 120 / 2 | 64 / 8192 | 14.662 | 5.609 | 3.212 | 7.564 |
| 20 / 20 / 3 | 64 / 8192 | 3.987 | 2.007 | 0.452 | 1.314 |
| 120 / 1/3/8 / 0/2/6 | 256 / 16384 | 5.154 | 2.416 | 8.610 | 0.593 |
| 120 / 3 / 2 | 256 / 32 | 0.011 | 0.003 | 0.014 | 0.002 |

## Interpretation

- For reduced directional expansions, converting a 120-D displacement into a
  small set of coordinates can dominate a cheap polynomial. Caching removes that
  repeated work. Grouping then improves coefficient/schedule reuse and enables
  SIMD across independent points.
- Caching alone has little value when full high-order polynomial evaluation
  dominates. Grouping supplies the main improvement for those cases.
- Grouping without caching can be slower for directional workloads because
  gathering physical points adds memory traffic while projections still run.
  For very small batches, grouping overhead can exceed its benefit compared
  with coordinate caching alone. Both features have independent switches.
- The threaded results include thread creation, scratch allocation and output
  allocation. Small batches run serially, so `threads=4` is an upper bound.
  Once coordinates are cached, cheap reduced polynomials can finish faster with
  the default single worker than with four workers and their launch overhead.
- Preparation from assigned points shares the existing immutable queries and
  IDs. Its timings include validation and cache construction, but exclude the
  original assignment and immutable-point copy. Initial preparation still pays
  those costs once. Grouping and coordinate construction are currently serial.

## Storage, reuse and numerical behavior

The default cache budget is 64 MiB of additional owned payload. Grouping gets
priority: one `size_t` permutation entry per point plus four `size_t` values per
occupied cell. Grouped coordinates store eight bytes for each retained coordinate
of each point. Without grouping, coordinates use `8*N*max_rank` bytes. Features
that do not fit are omitted safely; `max_cache_bytes=0` keeps assignment-only
evaluation. `prepared.cache_info` reports what was actually stored.

The cache budget excludes immutable original points/IDs, shared source geometry,
allocator headers, O(number of cells) construction counters, scalar scratch and
temporary evaluation workspace. It is not a peak-RSS limit. No polynomial values
or derivative coefficients are stored in the prepared object.

Grouped evaluation processes up to 32 points at a time with at most 256 KiB of
additional workspace per worker. It retains only monomials used as parents;
highest-degree terms are consumed immediately. Very large parent schedules fall
back to scalar scratch. Results are written directly in original query order.
The recurrence and coefficient summation order within each point are unchanged;
no fast-math reductions or gradient projections are introduced.

Coefficient/order changes reuse the coordinate cache. Changed bases or ranks
recompute coordinates safely, keeping the cell grouping; calling
`new_surrogate.prepare(prepared)` refreshes the cache without reassignment or
copies of the original points/IDs. Changed anchors require fresh preparation.
Plans share immutable geometry without retaining the source surrogate or its
coefficients. Calls own their workspaces and can run concurrently.

## Reproduction and checks

Build the Release extension, then run:

```bash
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/prepared_evaluation/run.py
```

All 136 Python tests pass, including six real CUDA tests covering CPU-prepared
point interoperability, and all three CTest targets pass. Tests cover mixed
ranks/orders, nonorthonormal bases, full 120-D cubics, large schedules using scalar
workspace, changed bases/ranks, exact cache-budget boundaries, empty cells/queries,
ties, original output order, overflow, invalid buffers, refinement reuse, source
destruction and concurrent readers. Sphinx builds with warnings treated as errors.

The native prepared-plan test also passes AddressSanitizer/UBSan, including
concurrent partitioned evaluation and geometry lifetime checks:

```bash
g++ -std=c++17 -O1 -g -fsanitize=address,undefined \
  -fno-omit-frame-pointer -no-pie -pthread -Iinclude \
  tests/test_prepared_core.cpp -o /tmp/srom-prepared-sanitized
ASAN_OPTIONS=detect_leaks=0:handle_segv=0 /tmp/srom-prepared-sanitized
```

The non-PIE build avoids an intermittent sanitizer startup failure in this
environment, independently reproduced before `main` in a trivial control
program. Address/undefined-behavior instrumentation remains enabled; eight
consecutive runs of the non-PIE test completed without findings.
