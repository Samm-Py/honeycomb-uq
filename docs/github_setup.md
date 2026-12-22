# GitHub setup

The repository is public at [Samm-Py/honeycomb-uq](https://github.com/Samm-Py/honeycomb-uq), under the
Apache License v2.0 with LLVM Exceptions (see `LICENSE` at the repository root). SPARROW is an external
dependency, public at [ORNL-MDF/Sparrow](https://github.com/ORNL-MDF/Sparrow). The workflow checks out its
`master` branch without credentials, as the installation guide does, and records the commit it tested.

## What CI checks

On pushes, pull requests, manual dispatch, and every Monday (so that a SPARROW change shows up between pushes),
Ubuntu 22.04/Python 3.11:

1. Installs the pinned CPU requirements.
2. Builds a source distribution, then builds a wheel from that distribution.
3. Installs the wheel and checks it outside the source tree.
4. Builds and runs the C++ tests (and the benchmark applications, when `benchmarks/` is present),
   and runs the Python suite.
5. Builds Sphinx documentation with warnings treated as errors. On pushes to `main` of the public repository,
   a second job publishes it to GitHub Pages: <https://samm-py.github.io/honeycomb-uq/>.

GPU execution is checked on a real NVIDIA machine using the installation guide's
`tools/check_install.py --gpu` command and GPU test suite. A passing CPU workflow
does not mean CUDA tests ran. No package release workflow is enabled.

The initial profiles were validated on 2026-10-01 in fresh Python 3.11 virtual
environments: CPU 147 tests passed / 13 GPU tests skipped; GPU 159 passed / one
unavailable-CUDA test skipped. All three native tests and the Sphinx build passed.
The wheel was built from the source distribution and checked outside the source
tree. The CPU Conda environment was also created from `environment.yml` and passed
the installed-package check on Python 3.11.16. GPU validation used a GTX 1650,
driver 555.97, and the pinned CUDA 12.4 runtime without inherited Python packages.

## Updating dependencies

Keep the CPU requirements, CUDA profile, and documented reference versions in sync.
Recreate fresh environments and run `pip check`, installation checks, and the tests
before changing pins. SPARROW is not pinned: a failure of the weekly run means a SPARROW change
broke the build or the tests. The research paper's results used revision `bc95a4e` (the installation
guide says how to reproduce them). The pinned files
cover Python packages; they are not hash-verified supply-chain locks or complete
OS/driver snapshots.
