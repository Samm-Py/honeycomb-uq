Tutorials
=============

Each tutorial combines a short explanation, source excerpts from a runnable
program, and checks that help you interpret the output. Start with the
polynomial example even if Ishigami is your eventual application: its exact
solution makes the coefficient and moment conventions easier to verify.

.. toctree::
   :maxdepth: 1

   correlated_polynomial
   ishigami
   supplied_jets
   directional
   local_pca

The :doc:`../installation` page explains how to run from a source build or an
installed package. Plotting is optional; the numerical scripts accept
``--no-plot``. Output folders are created under ``examples/results/`` and can
be changed with ``--output-dir``.

As implementation progresses, tutorials will be added for local order selection, sensitivity analysis, Borehole, and the fin
capstone. Those planned topics are not presented as working examples here.
