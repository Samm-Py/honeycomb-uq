"""Exercise the installed package; --gpu also requires both real CUDA backends."""
import argparse
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="require compiled Torch and CuPy CUDA checks")
    args = parser.parse_args()

    import numpy as np
    import scipy
    import honeycomb_uq as ss
    from numpy.testing import assert_allclose, assert_array_equal

    print(f"Python {platform.python_version()} ({sys.executable})", flush=True)
    print(f"Honeycomb UQ {ss.__version__}: {ss.__file__}", flush=True)
    print(f"NumPy {np.__version__}; SciPy {scipy.__version__}", flush=True)
    law = ss.MultivariateNormal([0., 0.], np.eye(2))
    fit = ss.optimize_input_srom(law, size=4, max_iterations=10)
    surrogate = ss.SROM.build(fit, ss.SparrowModel("polynomial"), order=2)
    points = np.array([[0., 0.], [1., 1.], [-.5, .3]])
    x, y = points.T
    expected = 1 + x + 2*y + x*x + x*y + 2*y*y
    assert_allclose(surrogate.predict(points), expected, rtol=1e-12, atol=1e-12)
    print("CPU optimization, compiled model, and prediction: PASS", flush=True)
    from pathlib import Path
    headers = Path(ss.include_dir())
    if not (headers / "honeycomb_uq" / "export.hpp").is_file() or Path(ss.__file__).parent not in headers.parents:
        raise RuntimeError(f"the C++ headers did not ship inside the installed package: {headers}")
    print(f"C++ headers for custom models: PASS ({headers})", flush=True)

    if args.gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in this Python environment; check the GPU profile and host driver")
        print(f"Torch {torch.__version__}; CUDA {torch.version.cuda}; {torch.cuda.get_device_name()}", flush=True)
        print("Checking compiled GPU objective (first use can take several minutes)...", flush=True)
        options = dict(size=4, max_iterations=10, max_evaluations=32)
        cpu_fit = ss.optimize_input_srom(law, objective_backend="numpy", **options)
        gpu_fit = ss.optimize_input_srom(law, objective_backend="torch-cuda", **options)
        if gpu_fit.diagnostics["objective_backend"] != "torch-cuda":
            raise RuntimeError("GPU objective was not used")
        assert_allclose(gpu_fit.support, cpu_fit.support, rtol=1e-7, atol=1e-8)
        assert_allclose(gpu_fit.probabilities, cpu_fit.probabilities, rtol=1e-7, atol=1e-8)
        print("Compiled GPU optimization: PASS", flush=True)
        import cupy as cp
        gpu = surrogate.to_gpu()
        prepared = gpu.prepare(points)
        assert_array_equal(prepared.cell_ids.get(), surrogate.assign(points))
        assert_allclose(gpu.predict(prepared).get(), expected, rtol=1e-12, atol=1e-12)
        print(f"CuPy {cp.__version__} assignment and prediction: PASS", flush=True)
    print("Installation checks passed.", flush=True)


if __name__ == "__main__":
    main()
