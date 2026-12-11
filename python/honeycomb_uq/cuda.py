"""Optional float64 CUDA backend. CuPy is imported only when explicitly requested.

One block per query scans anchor tiles; no N-by-K distance array is stored.
Ambiguous GPU distances fall back to the CPU's ordered long-double comparison.
Prepared points retain device arrays and projected coordinates across evaluations.
"""
from hashlib import sha256
from dataclasses import dataclass
import numpy as np
from . import _core
from .optimizer import _integer
from .prepared import PreparedPoints, _queries, _moment_estimate, _clamp

_KERNELS = r'''
// NVRTC provides device math builtins without host C-library headers.
#define DBL_EPSILON 2.2204460492503130808472633361816e-16
#define DBL_MIN 2.2250738585072013830902327173324e-308
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
extern "C" __global__ void assign(const double* x, const double* anchors,
    long long n, int d, long long kmax, unsigned long long* ids, unsigned char* uncertain) {
    const long long i = blockIdx.x;
    const int t = threadIdx.x;
    if (i >= n) return;
    double best = INFINITY, second = INFINITY;
    unsigned long long id = 0;
    for (long long k = t; k < kmax; k += blockDim.x) {
        double sum = 0;
        for (int a = 0; a < d; ++a) {
            const double dx = x[i*d+a]-anchors[a*kmax+k];
            sum += dx*dx;
        }
        if (sum < best) { second = best; best = sum; id = k; }
        else if (sum < second) second = sum;
    }
    __shared__ double firsts[128], seconds[128];
    __shared__ unsigned long long indices[128];
    firsts[t] = best; seconds[t] = second; indices[t] = id;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (t < step) {
            const double b = firsts[t+step];
            if (b < firsts[t] || (b == firsts[t] && indices[t+step] < indices[t])) {
                seconds[t] = fmin(firsts[t], seconds[t+step]);
                firsts[t] = b; indices[t] = indices[t+step];
            } else seconds[t] = fmin(seconds[t], b);
        }
        __syncthreads();
    }
    if (t == 0) {
        best = firsts[0]; second = seconds[0];
        const double eps = DBL_EPSILON*(8.0*d+32.0);
        const double tiny = DBL_MIN*(8.0*d+32.0);
        ids[i] = indices[0];
        uncertain[i] = !(isfinite(best) && eps < 0.01 &&
            (kmax == 1 || (isfinite(second) && second-best > eps*second+tiny)));
    }
}
extern "C" __global__ void coordinates(const double* x, const double* anchors,
    const unsigned long long* ids, const long long* ranks, const long long* offsets,
    const double* maps, long long n, int d, long long kmax, int directional, double* out) {
    const long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const long long k = ids[i];
    for (int r = 0; r < ranks[k]; ++r) {
        double value = 0;
        if (!directional) value = x[i*d+r]-anchors[r*kmax+k];
        else for (int a = 0; a < d; ++a)
            value += maps[offsets[k]+(long long)r*d+a]*(x[i*d+a]-anchors[(long long)a*kmax+k]);
        out[(long long)r*n+i] = value;
    }
}
extern "C" __global__ void evaluate(const double* coords, const unsigned long long* ids,
    const double* coefficients, const long long* coffsets, const long long* soffsets,
    const long long* counts, const long long* orders, const long long* parents,
    const int* variables, const int* degrees, long long n, long long begin, long long batch,
    int max_order, int prefixes, double* work, double* out, int* invalid) {
    const long long local = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (local >= batch) return;
    const long long i = begin+local, k = ids[i], m = counts[k], s = soffsets[k];
    const double* c = coefficients+coffsets[k];
    double value = c[0];
    work[local] = 1;
    if (prefixes) out[i*((long long)max_order+1)] = value;
    for (long long j = 1; j < m; ++j) {
        const double term = work[parents[s+j]*batch+local]*coords[(long long)variables[s+j]*n+i];
        work[j*batch+local] = term;
        value += c[j]*term;
        if (prefixes && (j+1 == m || degrees[s+j+1] != degrees[s+j])) {
            out[i*((long long)max_order+1)+degrees[s+j]] = value;
            if (!isfinite(value)) atomicExch(invalid,1);
        }
    }
    if (prefixes) for (int p = orders[k]+1; p <= max_order; ++p)
        out[i*((long long)max_order+1)+p] = value;
    else out[i] = value;
    if (!isfinite(value)) atomicExch(invalid,1);
}
'''


def _cupy():
    try:
        import cupy
    except ImportError as error:
        raise ImportError("CUDA evaluation requires CuPy; install the CuPy wheel matching your CUDA toolkit") from error
    return cupy


@dataclass(frozen=True, init=False)
class CudaPreparedPoints:
    """Device-owned query snapshot, created by CudaSROM.prepare.

    Array properties return copies to protect cached assignments/coordinates.
    Reuse across coefficient/order changes is supported; changed bases require
    ``new_gpu.prepare(old_prepared)`` to refresh the projected coordinates.
    """
    _points: object
    _ids: object
    _coordinates: object
    _geometry_key: tuple
    _coordinate_key: tuple
    _distribution: object
    assignment_fallback_count: int
    device_id: int

    @classmethod
    def _build(cls, x, ids, coordinates, geometry_key, coordinate_key, distribution,
               fallback_count, device_id):
        result = object.__new__(cls)
        for name, value in zip(cls.__dataclass_fields__,
                               (x, ids, coordinates, geometry_key, coordinate_key, distribution,
                                fallback_count, device_id)):
            object.__setattr__(result, name, value)
        return result

    def __len__(self):
        return len(self._points)

    @property
    def points(self):
        return self._points.copy()

    @property
    def cell_ids(self):
        return self._ids.copy()


class CudaSROM:
    """Device snapshot of a CPU surrogate, using float64 throughout.

    Prediction returns a CuPy array; call ``.get()`` only when host values are
    needed. ``moments`` reduces on-device and returns only summary statistics.
    Use the device/current stream that owns this object (synchronize explicitly
    before using prepared data from another CUDA stream).
    """
    def __init__(self, surrogate):
        cp = self._cp = _cupy()
        self.device_id = cp.cuda.Device().id
        self._cpu = surrogate
        self._geometry_key = (surrogate._geometry_key, surrogate.cap)     # clamped points depend on the cap
        self.dimension = surrogate.dimension
        self._anchors = cp.asarray(np.ascontiguousarray(surrogate.input_srom.support.T))
        # Cell assignment uses the surrogate's lookup metric on scaled copies, rounded as the CPU
        # core rounds them; local coordinates and Taylor evaluation stay physical.
        weights = surrogate._lookup_weights
        self._lookup_weights = None if weights is None else cp.asarray(weights)
        self._lookup_anchors = (self._anchors if weights is None else
                                cp.asarray(np.ascontiguousarray((surrogate.input_srom.support*weights).T)))
        self._ranks = cp.asarray(surrogate.ranks, dtype=cp.int64)
        self._orders = cp.asarray(surrogate.orders, dtype=cp.int64)
        self._counts = cp.asarray(surrogate.coefficient_counts, dtype=cp.int64)
        self._coffsets = cp.asarray(surrogate.coefficient_offsets, dtype=cp.int64)
        self._coefficients = cp.asarray(np.concatenate(surrogate.coefficient_rows))
        self._directional = surrogate.coordinate_maps is not None
        maps = np.concatenate([m.ravel() for m in surrogate.coordinate_maps]) if self._directional else np.empty(0)
        offsets = np.cumsum([0]+[int(r)*self.dimension for r in surrogate.ranks])
        self._map_offsets, self._maps = cp.asarray(offsets, dtype=cp.int64), cp.asarray(maps)
        self._coordinate_key = (tuple(surrogate.ranks), sha256(maps.tobytes()).digest())
        # Share polynomial schedules across equal rank/order shapes.
        parents, variables, degrees, schedule_offsets, shared = [], [], [], [], {}
        total = 0
        for k, (rank, order) in enumerate(zip(surrogate.ranks, surrogate.orders)):
            key = (int(rank), int(order))
            if key not in shared:
                shared[key] = total
                m = int(surrogate.coefficient_counts[k])
                parent, variable, degree = (np.empty(m, dtype=np.uintp) for _ in range(3))
                _core.copy_schedule_into(surrogate._atlas, k, parent, variable, degree)
                parents.append(parent); variables.append(variable); degrees.append(degree)
                total += m
            schedule_offsets.append(shared[key])
        self._soffsets = cp.asarray(schedule_offsets, dtype=cp.int64)
        self._parents = cp.asarray(np.concatenate(parents), dtype=cp.int64)
        self._variables = cp.asarray(np.concatenate(variables), dtype=cp.int32)
        self._degrees = cp.asarray(np.concatenate(degrees), dtype=cp.int32)
        options = ('--std=c++11', '--fmad=false')
        self._assign_kernel = cp.RawKernel(_KERNELS, 'assign', options=options)
        self._coordinates_kernel = cp.RawKernel(_KERNELS, 'coordinates', options=options)
        self._evaluate_kernel = cp.RawKernel(_KERNELS, 'evaluate', options=options)

    def _device(self):
        if self._cp.cuda.Device().id != self.device_id:
            raise ValueError("use the CUDA device owning this surrogate")

    def prepare(self, x):
        """Assign once and cache device points, IDs and local coordinates.

        Accepts host arrays, CuPy arrays, CPU PreparedPoints or compatible CUDA
        prepared points. Custom distribution support checks run on the CPU once;
        reuse with the same distribution object requires no repeated transfer.
        """
        self._device()
        cp = self._cp
        fallbacks = 0
        if isinstance(x, CudaPreparedPoints):
            if x.device_id != self.device_id or x._geometry_key != self._geometry_key:
                raise ValueError("prepared points require the same device and identical ordered anchors")
            if x._distribution is not self._cpu.distribution:
                _queries(self._cpu, cp.asnumpy(x._points))
            if x._coordinate_key == self._coordinate_key and x._distribution is self._cpu.distribution:
                return x
            points, ids, fallbacks = x._points, x._ids, x.assignment_fallback_count
        elif isinstance(x, PreparedPoints):
            x._check(self._cpu)
            points, ids = cp.asarray(x.points), cp.asarray(x.cell_ids, dtype=cp.uint64)
        else:
            if isinstance(x, cp.ndarray):
                if x.device.id != self.device_id:
                    raise ValueError("query array belongs to a different CUDA device")
                if x.ndim != 2 or x.shape[1] != self.dimension:
                    raise ValueError("queries must have shape (n, dimension)")
                if not bool(cp.isfinite(x).all()):
                    raise ValueError("nonfinite query")
                if self._cpu._cap is not None:      # clamping runs on the host
                    points = cp.asarray(_clamp(self._cpu, _queries(self._cpu, cp.asnumpy(x))))
                else:
                    if self._cpu.distribution is not None:
                        _queries(self._cpu, cp.asnumpy(x))
                    points = cp.array(x, dtype=cp.float64, order='C', copy=True)
            else:
                points = cp.asarray(_clamp(self._cpu, _queries(self._cpu, x)))
            ids = cp.empty(len(points), dtype=cp.uint64)
            uncertain = cp.empty(len(points), dtype=cp.uint8)
            if len(points):
                lookup = points if self._lookup_weights is None else cp.ascontiguousarray(points*self._lookup_weights)
                self._assign_kernel((len(points),), (128,),
                    (lookup, self._lookup_anchors, np.int64(len(points)), np.int32(self.dimension),
                     np.int64(len(self._cpu.orders)), ids, uncertain))
                ambiguous = cp.flatnonzero(uncertain)
                fallbacks = len(ambiguous)
                if fallbacks:
                    # Usually empty. Resolve boundaries/extreme scales exactly as
                    # the CPU core rather than accepting silently changed cells.
                    exact = self._cpu.assign(cp.asnumpy(points[ambiguous]))
                    ids[ambiguous] = cp.asarray(exact, dtype=cp.uint64)
        n = len(points)
        coordinates = cp.empty((int(np.max(self._cpu.ranks)), n), dtype=cp.float64)
        if n:
            self._coordinates_kernel(((n+127)//128,), (128,),
                (points, self._anchors, ids, self._ranks, self._map_offsets, self._maps,
                 np.int64(n), np.int32(self.dimension), np.int64(len(self._cpu.orders)),
                 np.int32(self._directional), coordinates))
        return CudaPreparedPoints._build(points, ids, coordinates, self._geometry_key, self._coordinate_key,
                                         self._cpu.distribution, fallbacks, self.device_id)

    def _predict(self, points, prefixes, max_workspace_bytes):
        self._device()
        budget = _integer(max_workspace_bytes, "max_workspace_bytes")
        m = int(np.max(self._cpu.coefficient_counts))
        if budget < 8*m:
            raise ValueError("max_workspace_bytes cannot hold one point's monomials")
        points = self.prepare(points)
        cp, n = self._cp, len(points)
        order = int(np.max(self._cpu.orders))
        out = cp.empty((n, order+1) if prefixes else (n,), dtype=cp.float64)
        batch = min(max(n, 1), 8192, budget//(8*m))
        work, invalid = cp.empty((m, batch), dtype=cp.float64), cp.zeros(1, dtype=cp.int32)
        for begin in range(0, n, batch):
            size = min(batch, n-begin)
            self._evaluate_kernel(((size+127)//128,), (128,),
                (points._coordinates, points._ids, self._coefficients, self._coffsets, self._soffsets,
                 self._counts, self._orders, self._parents, self._variables, self._degrees,
                 np.int64(n), np.int64(begin), np.int64(size), np.int32(order), np.int32(prefixes),
                 work, out, invalid))
        if int(invalid.get()[0]):
            raise FloatingPointError("nonfinite Taylor prediction or prefix")
        return out

    def predict(self, points, *, max_workspace_bytes=64*1024**2):
        """Evaluate on device; workspace limit excludes resident data and output."""
        return self._predict(points, False, max_workspace_bytes)

    def predict_truncations(self, points, *, max_workspace_bytes=64*1024**2):
        """Every Taylor truncation on device, including mixed per-cell orders."""
        return self._predict(points, True, max_workspace_bytes)

    def moments(self, points, *, orders=(1, 2), max_workspace_bytes=64*1024**2):
        """Empirical moments of prepared IID draws; only summaries return to host.

        Caller must supply IID draws from the desired input law. Importance or
        stratified weights are not inferred. No new random points are drawn.
        """
        points = self.prepare(points)
        values = self.predict(points, max_workspace_bytes=max_workspace_bytes)
        return _moment_estimate(self._cp, values, points._ids, len(self._cpu.orders), orders, "cuda")
