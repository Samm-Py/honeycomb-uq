<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/lockup_dark.svg">
    <img alt="Honeycomb UQ" src="docs/_static/logo/lockup_light.svg" width="460">
  </picture>
</h1>

<p align="center">
  <a href="https://samm-py.github.io/honeycomb-uq/"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://samm-py.github.io/honeycomb-uq/tutorials/workflow.html">Tutorial</a> &nbsp;·&nbsp;
  <a href="https://samm-py.github.io/honeycomb-uq/how_it_works.html">How it works</a>
</p>

Honeycomb UQ propagates uncertainty through expensive models with SROM-TSE, a surrogate built from derivatives of any
order. Anchors placed by quantizing the input distribution split the inputs into Voronoi cells, and each cell carries
the model's Taylor series expansion (TSE) about its anchor. A cost-aware workflow chooses the order and the number of
cells for a target error, checks the surrogate against the runs it has already made, and refines it until its error
estimate meets the target or the budget runs out. The TSEs come from [SPARROW](https://github.com/ORNL-MDF/Sparrow) or
from any tool that supplies derivatives, and the runs can be made in Python or anywhere else, through files.

## Quick start

```python
import numpy as np
import honeycomb_uq as hc

law = hc.Independent([hc.Uniform(-np.pi, np.pi)] * 3)        # the input distribution
problem = hc.problem(law, eps=1e-2, P=6, costs=[1, 1.05, 1.1, 1.2, 1.4, 1.65, 2])
study = hc.Study(problem)
report, state = study.drive(hc.SparrowModel("ishigami"))     # ask, run, tell, until the workflow finishes

moments = study.surrogate.moments(n_samples=200_000, seed=1)
print(report["outcome"], moments.mean, moments.variance)     # exact mean 3.5, variance 13.845
```

The [tutorial](https://samm-py.github.io/honeycomb-uq/tutorials/workflow.html) follows each step of the workflow in a
figure.

## Install

On Linux x86_64 with Python 3.11 and a C++17 compiler. SPARROW is a header-only build dependency:

```bash
git clone https://github.com/Samm-Py/honeycomb-uq && cd honeycomb-uq
git clone https://github.com/ORNL-MDF/Sparrow .deps/sparrow
git -C .deps/sparrow checkout bc95a4e32804bd3db0d4c2c5c4fdea658456c197
export SPARROW_ROOT="$PWD/.deps/sparrow"
conda env create -f environment.yml && conda activate honeycomb-uq
python -m pip install . --no-build-isolation
python tools/check_install.py
```

The [installation guide](https://samm-py.github.io/honeycomb-uq/installation.html) covers GPU support, a `venv` setup
and troubleshooting.

## Documentation

The documentation is at **https://samm-py.github.io/honeycomb-uq/**, a work in progress:

- [The workflow, start to finish](https://samm-py.github.io/honeycomb-uq/tutorials/workflow.html): a tutorial with a
  figure for each step.
- [How it works](https://samm-py.github.io/honeycomb-uq/how_it_works.html): each step explained, with a clickable
  flowchart.
- [API reference](https://samm-py.github.io/honeycomb-uq/api/index.html).

## License

Apache License v2.0 with LLVM Exceptions, like SPARROW; see [LICENSE](LICENSE). Copyright (c) 2026 The University of
Texas at San Antonio.
