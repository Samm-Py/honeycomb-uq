Honeycomb UQ
============

.. note::

   This documentation is a work in progress. The quick start, the first five tutorials and :doc:`how_it_works`
   follow the workflow as it stands; the last tutorial predates it.

Honeycomb UQ propagates uncertainty through a model with SROM-TSE, a surrogate built from derivatives of any
order. The inputs are split into Voronoi cells, as in a stochastic reduced order model (SROM), around anchors:
points placed by quantizing the input distribution. Each cell carries a Taylor series expansion (TSE) of the model
about its anchor. The derivatives come from SPARROW's hypercomplex automatic differentiation or from any tool that
supplies them. Moments, output distributions and sensitivity indices are then computed on the surrogate.

The workflow
------------

The workflow needs four things: the input distribution, a target error, the highest derivative order the tool
gives, and the cost of a TSE of each order in model runs. It then

1. takes the TSE at the input mean, with a few plain runs to test it, and stops there if it already meets the
   target;
2. chooses the order and the number of cells predicted to meet the target at the least cost;
3. builds the cells, checks them against the runs already made, and refines them until the estimated error meets
   the target or the budget ends;
4. delivers the surrogate with its error estimate.

For many inputs, each cell's TSE is taken along a few directions: those along which the input distribution varies
most in the cell (``rank``), or directions you supply (``directions``). The workflow never calls the model
itself: it asks for the runs each step needs and waits for their results, so the runs can be made anywhere, in any
tool, and a study can be resumed days later (:doc:`api/study`).

Quick start
-----------

The Ishigami function, with three uniform inputs and its TSEs from SPARROW (about a minute):

.. code-block:: python

   import numpy as np
   import honeycomb_uq as hc

   law = hc.Independent([hc.Uniform(-np.pi, np.pi)] * 3)       # the input distribution
   problem = hc.problem(
       law,
       eps=1e-2,                                     # the target: RMS error relative to the output's spread
       P=6,                                          # the highest order the derivative tool gives
       costs=[1, 1.05, 1.1, 1.2, 1.4, 1.65, 2],      # c(p): a TSE of order p, in runs; time them on your tool
   )
   study = hc.Study(problem)                         # in memory; Study.create(folder, problem) keeps it on disk
   report, state = study.drive(hc.SparrowModel("ishigami"))    # ask, run, tell, until the workflow finishes

   surrogate = study.surrogate
   print(report["outcome"], report["final_order"])  # accepted 6
   moments = surrogate.moments(n_samples=200_000, seed=1)
   print(moments.mean, moments.variance)             # 3.4992 13.825; exact: 3.5 and 13.845
   sobol = surrogate.sobol_indices(n_samples=2**18, seed=2)
   print(sobol.first_order)                          # 0.317 0.444 0.002; exact: 0.314, 0.442, 0

``drive`` asks and tells in a loop, for a model that Python can call. For a model run elsewhere, a study kept in a
folder writes each request's runs to a file, and ``tell`` reads their results back.

Where next
----------

- :doc:`installation`: install the library and check the install, on CPU or GPU.
- :doc:`tutorials/workflow`: the workflow step by step, with a figure for each step.
- :doc:`tutorials/surrogate`: inside the surrogate, with anchors, cells and order chosen by hand.
- :doc:`tutorials/files`: models that run elsewhere, through a study kept in a folder and its request files.
- :doc:`api/study`: the ask-tell interface, for models run outside Python.
- :doc:`how_it_works`: each step of the workflow explained, with a clickable flowchart.
- :doc:`tutorials/many_inputs`: 20 inputs, with each cell's TSE along a few directions.
- :doc:`tutorials/index`: every tutorial.
- :doc:`api/index`: the reference for every class and function.

:doc:`IMPLEMENTATION_STATUS` lists what is implemented and its known limits.

.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   installation

.. toctree::
   :maxdepth: 2
   :caption: Background
   :hidden:

   how_it_works
   computing_tses

.. toctree::
   :maxdepth: 2
   :caption: Tutorials
   :hidden:

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   api/index
   MODEL_INTEGRATION

.. toctree::
   :maxdepth: 1
   :caption: Development
   :hidden:

   IMPLEMENTATION_STATUS
   contributing
   github_setup
