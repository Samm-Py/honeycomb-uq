"""End-to-end and prepared CPU/CUDA timings; no timing assertions in CI.

PYTHONPATH=python OPENBLAS_NUM_THREADS=1 python benchmarks/cell_assignment/run.py --output results.json [--gpu]
"""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import sparrow_srom as ss


def measure(fn, repeats, synchronize=lambda: None):
    fn(); synchronize()  # warm code, kernels and allocator
    times = []
    for _ in range(repeats):
        start = time.perf_counter(); fn(); synchronize()
        times.append(time.perf_counter()-start)
    return {'median_seconds': statistics.median(times), 'seconds': times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', required=True)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    result = {'metadata': {'platform': platform.platform(), 'numpy': np.__version__,
                           'python': platform.python_version(), 'logical_cpus': os.cpu_count(),
                           'threads_env': {k: os.getenv(k) for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS']},
                           'seed': 184, 'source_sha256': {}}, 'cases': []}
    root = here.parent.parent
    for path in ['include/sparrow_srom/atlas.hpp', 'src/python_module.cpp',
                 'python/sparrow_srom/prepared.py', 'python/sparrow_srom/cuda.py',
                 'benchmarks/cell_assignment/reference.cpp', 'benchmarks/cell_assignment/run.py']:
        result['metadata']['source_sha256'][path] = sha256((root/path).read_bytes()).hexdigest()
    if Path('/proc/cpuinfo').exists():
        result['metadata']['cpu'] = next(line.split(':', 1)[1].strip() for line in
                                        Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    if args.gpu:
        import cupy as cp
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        result['metadata']['gpu'] = {'name': props['name'].decode(), 'cupy': cp.__version__,
                                     'total_memory': props['totalGlobalMem'],
                                     'runtime': cp.cuda.runtime.runtimeGetVersion(),
                                     'driver': cp.cuda.runtime.driverGetVersion()}
    result['metadata']['reference_compiler'] = subprocess.check_output(['c++', '--version'], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory() as directory:
        lib = Path(directory)/'reference.so'
        subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC', str(here/'reference.cpp'), '-o', str(lib)], check=True)
        reference = ctypes.CDLL(str(lib)).reference
        dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        ip = np.ctypeslib.ndpointer(dtype=np.uintp, flags='C_CONTIGUOUS')
        reference.argtypes = [dp, dp, dp, dp, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, dp, ip]
        reference.restype = None
        cases = [(8192, 20, 32), (8192, 120, 256), (65536, 120, 256), (8192, 120, 1200)]
        if args.quick: cases = cases[:2]
        for n, d, k in cases:
            rng = np.random.default_rng(184)
            anchors = rng.normal(size=(k, d)); x = rng.normal(size=(n, d))
            basis, _ = np.linalg.qr(rng.normal(size=(d, 2)))
            coefficients = rng.normal(size=(k, 6))*.1
            s = ss.SROM.from_jets(ss.InputSROM(anchors, np.full(k, 1/k)), coefficients, order=2, directions=basis)
            maps = np.stack(s.coordinate_maps)
            output, ids = np.empty(n), np.empty(n, dtype=np.uintp)
            old = lambda: reference(x, anchors, maps, coefficients, n, k, d, output, ids)
            old()
            prepared = s.prepare(x)
            assert_array_equal(prepared.cell_ids, ids)
            assert_allclose(s.predict(prepared), output, rtol=1e-13, atol=1e-13)
            row = {'n': n, 'dimension': d, 'anchors': k, 'rank': 2, 'order': 2,
                   'cpu_prepared_bytes': prepared.points.nbytes+prepared.cell_ids.nbytes,
                   'timings': {'legacy_fused_1': measure(old, args.repeats)}}
            timings = row['timings']
            for threads in (1, 4, 8):
                timings[f'cpu_assign_{threads}'] = measure(lambda: s.assign(x, threads=threads), args.repeats)
                timings[f'cpu_fused_{threads}'] = measure(lambda: s.predict(x, threads=threads), args.repeats)
                timings[f'cpu_prepare_{threads}'] = measure(lambda: s.prepare(x, threads=threads), args.repeats)
                timings[f'cpu_prepared_predict_{threads}'] = measure(lambda: s.predict(prepared, threads=threads), args.repeats)
                timings[f'cpu_prepared_moments_{threads}'] = measure(lambda: prepared.moments(s, threads=threads), args.repeats)
            if args.gpu:
                sync = cp.cuda.get_current_stream().synchronize
                start = time.perf_counter(); gpu = s.to_gpu(); gp = gpu.prepare(x); gpu.predict(gp); sync()
                row['cuda_first_upload_compile_prepare_predict_seconds'] = time.perf_counter()-start
                assert_array_equal(gp.cell_ids.get(), ids)
                assert_allclose(gpu.predict(gp).get(), output, rtol=2e-12, atol=2e-12)
                cpu_m, gpu_m = prepared.moments(s), gpu.moments(gp)
                assert_allclose([gpu_m.mean, gpu_m.variance], [cpu_m.mean, cpu_m.variance], rtol=2e-12)
                row['cuda_prepared_bytes'] = gp._points.nbytes+gp._ids.nbytes+gp._coordinates.nbytes
                row['cuda_assignment_fallbacks'] = gp.assignment_fallback_count
                timings['cuda_prepare_host'] = measure(lambda: gpu.prepare(x), args.repeats, sync)
                timings['cuda_upload_cpu_prepared'] = measure(lambda: gpu.prepare(prepared), args.repeats, sync)
                timings['cuda_prepare_predict_host'] = measure(lambda: gpu.predict(x), args.repeats, sync)
                timings['cuda_prepared_predict_device'] = measure(lambda: gpu.predict(gp), args.repeats, sync)
                timings['cuda_prepared_predict_host_output'] = measure(lambda: gpu.predict(gp).get(), args.repeats, sync)
                timings['cuda_prepared_moments'] = measure(lambda: gpu.moments(gp), args.repeats, sync)
            result['cases'].append(row)
            Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps({key: row[key] for key in ('n', 'dimension', 'anchors')}), flush=True)
    print(args.output)


if __name__ == '__main__': main()
