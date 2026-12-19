Tutorials
=============

Each tutorial combines a short explanation, source excerpts from a runnable
program, and checks that help you interpret the output. Start with
:doc:`workflow`: it runs the whole workflow and follows each of its steps in a
figure. :doc:`surrogate` then builds surrogates by hand, to show what anchors, cells and order each do, and
:doc:`files` runs the workflow for a model that runs outside Python, through files, :doc:`cpp_model` links a
model of your own, written in C++ and differentiated by SPARROW, and :doc:`many_inputs` takes the workflow to 20
inputs, along directions of the input distribution or of the response.

.. note::

   The last tutorial, :doc:`supplied_jets`, predates the workflow: it builds a surrogate from given Taylor
   coefficients, without running it.

.. toctree::
   :maxdepth: 1

   workflow
   surrogate
   files
   cpp_model
   many_inputs
   supplied_jets

The :doc:`../installation` page explains how to run from a source build or an
installed package. Plotting is optional; the numerical scripts accept
``--no-plot``. Output folders are created under ``examples/results/`` and can
be changed with ``--output-dir``.

As implementation progresses, tutorials will be added for local order selection, sensitivity analysis, Borehole, and the fin
capstone. Those planned topics are not presented as working examples here.
