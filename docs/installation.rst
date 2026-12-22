Installation
============

The reference environments pin the numerical and build packages, including the
CUDA components used in testing. Start in a fresh environment so packages from
another project cannot silently change the selected backend.

Supported reference setup
-------------------------

* Linux x86_64, Python 3.11, a C++17 compiler, Git, and Python development headers.
* CPU: ``environment.yml`` (NumPy 2.4.1 and SciPy 1.17.0).
* NVIDIA GPU: ``environment-gpu.yml`` adds PyTorch 2.6.0/CUDA 12.4,
  Triton 3.2.0, and CuPy 14.2.0. It includes CPU operation too.
* SPARROW headers from its ``master`` branch, which the GitHub workflow tests every week.

The GPU profile uses a Linux x86_64 CPython 3.11 wheel. Native Windows, macOS,
ARM, and AMD GPUs are not covered by this profile. WSL2 users can follow the Linux
instructions with GPU access enabled; validation includes Linux running under WSL2.
The package's broader minimum versions in ``pyproject.toml`` are not a claim
that every combination has been tested. These are pinned reference environments,
not complete operating-system or Conda build locks.

On Ubuntu, install the compiler with ``sudo apt install build-essential git``.
Conda's Python includes its development headers. A system Python used with
``venv`` needs its matching development and venv packages as well.

Get the sources
---------------

Both repositories are public:

.. code-block:: console

   git clone https://github.com/Samm-Py/honeycomb-uq
   cd honeycomb-uq
   git clone https://github.com/ORNL-MDF/Sparrow .deps/sparrow
   export SPARROW_ROOT="$PWD/.deps/sparrow"

SPARROW is a header-only external build dependency. It does not need a separate
Python installation, and its source is not bundled here. An existing checkout
can be used by setting ``SPARROW_ROOT`` to its directory. Alternatively, an
installed ``otinum`` CMake package can be found through ``CMAKE_PREFIX_PATH``.

The research paper's results were computed with SPARROW at revision ``bc95a4e``; to
reproduce them exactly, run ``git -C .deps/sparrow checkout bc95a4e32804bd3db0d4c2c5c4fdea658456c197``
before building.

Create one environment
----------------------

From the Honeycomb UQ repository root, choose the profile for your machine.
For CPU:

.. code-block:: console

   conda env create -f environment.yml
   conda activate honeycomb-uq

For NVIDIA GPU (also supports CPU):

.. code-block:: console

   conda env create -f environment-gpu.yml
   conda activate honeycomb-uq-gpu

The GPU profile installs the user-space CUDA libraries. The host NVIDIA driver
must already work: check ``nvidia-smi``. For this profile use Linux driver
550.54.15 or newer, corresponding to
`CUDA 12.4 Update 1 <https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html>`_.
The original validation machine uses driver 555.97 and a GTX 1650. The compiled
Torch backend requires an NVIDIA GPU supported by
`Triton 3.2 <https://github.com/triton-lang/triton/tree/v3.2.0#compatibility>`_
(compute capability 7.0 or newer for this version). A newer architecture may need a newer CUDA/Torch
profile; the strict check below catches unsupported configurations.

The Torch wheel comes directly from the
`official CUDA 12.4 distribution <https://pytorch.org/get-started/previous-versions/#v2-6-0>`_.
CuPy shares the pinned NVIDIA component wheels; do not install another ``cupy``
distribution alongside ``cupy-cuda12x``. See also the
`CuPy installation guide <https://docs.cupy.dev/en/stable/install.html>`_.

Without Conda, the equivalent isolated environment is:

.. code-block:: console

   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install pip==25.3
   python -m pip install -r requirements/cpu.txt

Replace the last file with ``requirements/gpu-cu124.txt`` for GPU use. Do not use
``--system-site-packages``. The requirements files are also used by the Conda
profiles; the compiler and driver remain host prerequisites.

Install and verify
------------------

In the active environment, with ``SPARROW_ROOT`` set as above:

.. code-block:: console

   python -m pip install . --no-build-isolation
   python -m pip check
   python tools/check_install.py

For the GPU profile, also run:

.. code-block:: console

   python tools/check_install.py --gpu

This strict check runs the compiled GPU optimizer and CuPy cell assignment and
prediction, comparing against CPU results. It fails if either GPU backend is
unusable; an import or ``torch.cuda.is_available()`` alone is insufficient.
First-use compilation can take several minutes and needs writable Torch/Triton
and CuPy cache directories. Subsequent runs reuse compiled kernels where possible.

Normal optimization calls need no backend choice:

.. code-block:: python

   import honeycomb_uq as hc
   fit = hc.optimize_input_srom(law, size=1200)

Small or short fits use CPU; eligible larger fits try the compiled GPU objective.
Automatic mode falls back to CPU on GPU failure. Inspect
``fit.diagnostics["objective_backend"]`` and
``fit.diagnostics["objective_backend_fallback"]`` to see what actually ran.
GPU surrogate evaluation is a separate, explicit ``surrogate.to_gpu()`` API;
see :doc:`api/optimization` for the selection policy and overrides.

Troubleshooting
---------------

* **SPARROW not found:** check that
  ``$SPARROW_ROOT/include/otinum/otinum.hpp`` exists.
* **No matching wheel / Python version error:** use Python 3.11 for these profiles.
  The GPU wheel specifically requires Linux x86_64.
* **CPU-only Torch / CUDA unavailable:** check ``sys.executable``, activate the GPU
  environment, and run ``nvidia-smi``. GPU hardware alone is insufficient.
* **Compiler, CUDA library, or kernel errors:** run the strict GPU check to see the
  actual exception. Recreate the pinned environment before mixing CUDA versions;
  remove stale ``CUDA_PATH``/``LD_LIBRARY_PATH`` overrides from your shell if they
  point at an incompatible installation. Containers need driver/device access.
* **Dependency conflicts:** run ``python -m pip check``. These instructions use
  ``--no-build-isolation`` only after installing the declared build dependencies.

Build and test from source
--------------------------

For development, native tests, and the optional implicit-model benchmark:

.. code-block:: console

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
     -DSPARROW_ROOT="$SPARROW_ROOT" \
     -DPython3_EXECUTABLE="$(command -v python)" \
     -DSROM_PYTHON_OUTPUT_DIR="$PWD/python/honeycomb_uq"
   cmake --build build --parallel 2
   ctest --test-dir build --output-on-failure
   PYTHONPATH=python python -m unittest discover -s tests -v

Use a separate build directory after changing Python environments.
The benchmark templates can use several GiB during compilation; use
``--parallel 1`` on machines with limited RAM, as the GitHub workflow does.
GPU tests skip on CPU machines. In the GPU environment, first run the strict installation
check, then run the suite with ``SROM_REQUIRE_CUDA=1 PYTHONPATH=python``.
The GitHub workflow runs the CPU suite, native checks, wheel installation, and
documentation build; it does not certify GPU behavior on a CPU-only runner.
See :doc:`github_setup` for what the workflow checks.

For C++-only development set ``-DSROM_BUILD_PYTHON=OFF``. Disable the implicit
benchmark with ``-DSROM_BUILD_BENCHMARKS=OFF``. The Python binding uses the native
buffer protocol and needs neither pybind11 nor NumPy C headers.

Run a tutorial and build the documentation
------------------------------------------

.. code-block:: console

   python examples/tutorial_workflow.py --no-plot
   python -m pip install -c requirements/cpu.txt -r docs/requirements.txt
   python -m sphinx -b html -W --keep-going docs docs/_build/html

Open ``docs/_build/html/index.html``. For a source build, prefix tutorial commands
with ``PYTHONPATH=python``. Matplotlib is included in the documentation dependencies;
omit ``--no-plot`` to generate tutorial figures. See :doc:`contributing` for
regenerating checked-in tutorial assets.
