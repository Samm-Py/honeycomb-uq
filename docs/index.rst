SPARROW-SROM documentation
==============================

SPARROW-SROM builds local Taylor surrogates around optimized stochastic reduced
order model (SROM) points. SPARROW supplies full or mixed directional derivative jets, and a C++ core
selects the nearest anchor and evaluates its polynomial. Python connects input
distributions, optimization, model construction, and output statistics.

Start with :doc:`installation`, then follow the :doc:`tutorials/index`. Each
tutorial has a runnable program, explains the choices it makes, and shows how to
interpret the result. The code excerpts are included directly from those programs.

.. note::

   The current release supports full and directional expansions with supplied or
   automatically selected per-cell orders, supplied or local-PCA directions,
   variable ranks, output CDFs and quantiles, budgeted validation against the
   original model, Sobol indices, and Shapley effects. The
   :doc:`IMPLEMENTATION_STATUS` page distinguishes working features from the
   research roadmap.

Suggested learning path
---------------------------

1. :doc:`tutorials/correlated_polynomial`: complete the workflow and compare with
   exact polynomial values and Gaussian moment formulas.
2. :doc:`tutorials/ishigami`: compare Taylor orders on identical anchors and learn
   why a good input-distribution fit does not certify the surrogate.
3. :doc:`tutorials/supplied_jets`: bring your own normalized coefficients and
   reuse prediction buffers.
4. :doc:`tutorials/directional`: reduce a twenty-dimensional response to two
   directions and construct cells with different ranks and orders.
5. :doc:`tutorials/local_pca`: estimate bases from local input covariance and
   examine a response-sensitivity counterexample.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   concepts

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   MODEL_INTEGRATION

.. toctree::
   :maxdepth: 1
   :caption: Development

   IMPLEMENTATION_STATUS
   contributing
   github_setup

Documentation and research
------------------------------

These pages teach the library that is available today. Tutorial outputs are reproducible examples, not completed
multi-seed paper experiments or universal performance claims.
