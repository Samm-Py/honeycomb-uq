# Assignment, prepared evaluation and CUDA benchmarks

These benchmarks separate one-time geometry work from repeated evaluation. All
cases use deterministic Gaussian points/anchors, a shared rank-2 basis, nonzero
random quadratic coefficients, seed 184, and float64. The 120-D cases include
256 and 1,200 anchors; the latter illustrates a `10*d` starting size, not a
recommended universal count. No distribution object is attached during timing.

The checked-in [results.json](results.json) records individual repetitions,
medians, source hashes, versions, hardware and retained cache bytes. Timings are
wall-clock milliseconds, median of five warmed repetitions. Tests and builds
were not run concurrently with these measurements. CUDA timings synchronize;
Python dispatch, validation and allocation are included in the public APIs.
Hardware was an AMD Ryzen 7 5800HS (8 cores, 16 logical CPUs) and NVIDIA GeForce
GTX 1650 (4 GiB), under WSL. NumPy/SciPy numerical threads were limited to one;
CPU query parallelism is independently specified below.

## Lookup plus evaluation

| Points | D | Anchors | Legacy, 1 thread | New CPU, 1 thread | New CPU, 8 threads |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 20 | 32 | 5.350 | 2.429 | 1.222 |
| 8,192 | 120 | 256 | 335.086 | 79.736 | 20.457 |
| 65,536 | 120 | 256 | 2,681.333 | 644.350 | 157.526 |
| 8,192 | 120 | 1,200 | 1,553.380 | 375.262 | 89.939 |

The [reference](reference.cpp) reproduces the previous serial ordered
long-double nearest-anchor scan, directional projection and quadratic
polynomial accumulation. It omits Python support/finiteness checks, so it is a
conservative arithmetic baseline rather than a full prior-release wrapper.
Current cell IDs must match exactly and values must agree numerically before a
case is recorded. This is a direct scan; neither backend uses an approximate
nearest-neighbor index.

## Preparation and repeated evaluation

| Points / D / anchors | CPU prepare, 8 threads | GPU prepare from host | Upload CPU-prepared data | CPU cached prediction, 8 threads | GPU cached prediction |
|---|---:|---:|---:|---:|---:|
| 8,192 / 20 / 32 | 1.436 | 1.402 | 0.443 | 0.489 | 0.128 |
| 8,192 / 120 / 256 | 23.243 | 28.676 | 2.094 | 1.025 | 0.242 |
| 65,536 / 120 / 256 | 184.275 | 183.794 | 18.656 | 4.343 | 0.274 |
| 8,192 / 120 / 1,200 | 81.945 | 99.850 | 2.747 | 1.252 | 0.125 |

Preparation includes copying input data and assignment; CUDA preparation also
caches projected coordinates. CPU prepared points cache IDs and physical points
and recompute local coordinates per evaluation. Thus the last two columns
compare the implemented reusable pipelines, not isolated CPU/GPU arithmetic on
identical intermediate representations. GPU prediction leaves values on-device;
downloading them raised the four medians to 0.190, 0.369, 0.402 and 0.188 ms.

At 120 dimensions and 256 anchors, filtering the distance arithmetic reduced
serial fused time about 4.2x. Eight threads reduced it about 16–17x against the
legacy serial reference. Reusing assignments removes that scan entirely.
Threads also have overhead: for the small 20-D case, single-threaded prepared
prediction was 0.322 ms, faster than eight threads (0.489 ms).

GPU preprocessing was not consistently faster than eight CPU workers on this
machine. Uploading CPU-prepared points is an alternative when assignments are
already available. No automatic GPU selection or universal crossover threshold
is inferred from one device. See the recorded four-thread timings as well:
maximum thread count is not always the fastest choice.

## End-to-end prepared moments

Both calls evaluate prepared points and compute mean, centered variance, first
and second raw moments, their standard errors, and cell counts. CUDA returns
only these summaries to the host.

| Points / D / anchors | CPU, 8 threads | GPU |
|---|---:|---:|
| 8,192 / 20 / 32 | 0.659 | 1.329 |
| 8,192 / 120 / 256 | 1.249 | 1.337 |
| 65,536 / 120 / 256 | 4.965 | 1.410 |
| 8,192 / 120 / 1,200 | 1.004 | 1.292 |

Small GPU reductions have noticeable dispatch/synchronization overhead. The
larger 65,536-point batch benefits here; small batches favor CPU moments even
when GPU prediction alone is faster. All prepared moment estimates assume IID
points, without importance weights. This benchmark concerns surrogate evaluation
cost, not response approximation error or a comparison of sampling strategies.

## Memory and numerical behavior

CPU cache storage is `N*(8*D + sizeof(uintp))`. GPU cache storage is
`8*N*(D + max_rank + 1)` bytes. In the 65,536-point 120-D rank-2 case these are
60.5 MiB and 61.5 MiB respectively. These are retained cache sizes, **not** peak
process/device memory: input arrays, atlas coefficients/maps/schedules, output,
preparation temporaries and the CuPy allocator cache also occupy memory.

Assignment never creates an `N*K` distance matrix. GPU evaluation tiles the
monomial workspace to a configurable limit (64 MiB by default); that limit does
not include cache or output storage. CPU workers own scratch once per call.

Both distance filters resolve close comparisons and extreme scales using the
CPU long-double convention, including the lowest-index tie rule. The random
benchmark cases needed zero GPU fallback points; adversarial tests separately
exercise ties, underflow, overflow, large offsets, mixed orders/ranks, and
120-dimensional full quadratic and reduced high-order predictions. Cases where
many points require CPU fallback will have different GPU preprocessing costs.
Do not build the CPU library with `-ffast-math`.

The timing comparison uses low-rank quadratic expansions. Full/high-rank,
higher-order models, other anchor layouts, distributions with expensive support
checks, more devices, and different CPU thread counts need their own benchmarks.
CUDA keeps float64 throughout and disables fused multiply-add in custom kernels;
predictions/reductions are checked within numerical tolerance, not promised
bitwise identical across backends.

The JSON includes a first upload/prepare/predict time for each shape. These are
not clean-install startup measurements: CUDA/CuPy initialization and cached
kernel compilation can carry over from earlier cases or prior runs. JIT, context
startup and transfers should be budgeted separately in an application. Keeping
intermediates resident follows the [CUDA best-practices guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device).

## Reproduction

Build the Release extension first, then run from the repository root:

```bash
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/cell_assignment/run.py --output cpu-results.json

# Install the CuPy wheel matching the CUDA toolkit first.
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/cell_assignment/run.py --gpu --output gpu-results.json
```

The driver builds its small C++ reference in a temporary directory. `--quick`
runs just the first two shapes, and `--repeats` changes the repetition count.
Without `--gpu`, no CuPy import or device access is required. CuPy itself is an
optional dependency; follow its [installation guide](https://docs.cupy.dev/en/stable/install.html).

Correctness checks:

```bash
PYTHONPATH=python python -m unittest discover -s tests -v
# On a CUDA test host, fail rather than silently skipping unavailable GPU tests:
PYTHONPATH=python SROM_REQUIRE_CUDA=1 python -m unittest discover -s tests -p test_cuda.py -v
ctest --test-dir build --output-on-failure
```
