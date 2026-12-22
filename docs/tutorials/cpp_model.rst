Your SPARROW code
=================

This tutorial is for a C++ code that already runs on SPARROW's hypercomplex numbers: written once for any number type,
it gives a plain run on doubles and a TSE on SPARROW's numbers (:doc:`../computing_tses`). Linking it to Honeycomb UQ
takes three pieces: a small wrapper around the code, one export line, and a CMake build into a shared library that
Python loads. The example code gives the friction factor of a pipe.

Run the example
---------------

The example needs a C++17 compiler, CMake 3.16 or later, and `SPARROW <https://github.com/ORNL-MDF/Sparrow>`_ (its
headers are enough: clone it and point ``SPARROW_ROOT`` at the clone):

.. code-block:: console

   SPARROW_ROOT=/path/to/Sparrow PYTHONPATH=python python examples/tutorial_cpp_model.py

Download :download:`tutorial_cpp_model.py <../../examples/tutorial_cpp_model.py>` and the model's folder:
:download:`colebrook.hpp <../../examples/cpp_model/colebrook.hpp>`, :download:`module.cpp
<../../examples/cpp_model/module.cpp>` and :download:`CMakeLists.txt <../../examples/cpp_model/CMakeLists.txt>`. It
takes about a minute and writes the build, the figures and the output to ``examples/results/cpp_model/``.

1. The code to link
-------------------

The Darcy friction factor :math:`f` of a full pipe in turbulent flow is given by the Colebrook equation,

.. math::

   \frac1{\sqrt f}=-2\log_{10}\Bigl(\frac{\epsilon/D}{3.7}+\frac{2.51}{Re\,\sqrt f}\Bigr),

from the Reynolds number :math:`Re` and the pipe's relative roughness :math:`\epsilon/D`. The inputs here describe a
steel pipe of 100 mm, with an uncertain flow and a roughness known within a factor of about two:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [law]
   :end-before: # [/law]
   :dedent: 4

.. figure:: ../_static/tutorials/cpp_model/model.png
   :alt: Left: the friction factor against the Reynolds number for three roughnesses, falling and levelling off, with
         the inputs' range of Reynolds numbers shaded. Right: draws of the two inputs on log axes, with 16 anchors.

   The model, and the anchors of the surrogate built in step 6.

The code stands in for yours. It is a function templated on its number type, in ``colebrook.hpp``:

.. code-block:: cpp

   // The friction factor f from the Reynolds number Re and the relative roughness eps/D.
   template<class T>
   T friction_factor(const T& Re, const T& roughness);

``T`` is ``double`` for a plain run and ``oti::otinum<2, p>`` for a TSE of order :math:`p`. The steps below only call
the function, whatever its body does; the last section, :ref:`cpp-model-inside`, looks inside.

2. The wrapper and the export line
----------------------------------

A second source file wraps the code and exports it for Python:

.. literalinclude:: ../../examples/cpp_model/module.cpp
   :language: cpp

The wrapper is a struct whose templated ``operator()`` takes the inputs as ``std::array<T, D>`` and returns one ``T``,
here by calling ``friction_factor``. Three rules come with it:

- it must be default-constructible, so settings the code needs, such as a mesh or a file name, are fixed inside it;
- it returns one output;
- a library holds one model.

``HONEYCOMB_EXPORT_MODEL(FrictionFactor, 2, 6)`` exports the wrapper with its number of inputs and the highest order of
TSE to compile. It compiles each order once, so a higher order takes longer to build, and it turns a C++ exception into
a failed run that keeps its message.

3. Build and load
-----------------

CMake builds the file into a shared library:

.. literalinclude:: ../../examples/cpp_model/CMakeLists.txt
   :language: cmake

.. code-block:: console

   cmake -S examples/cpp_model -B build-colebrook -DSPARROW_ROOT=/path/to/Sparrow -DPython3_EXECUTABLE=$(which python)
   cmake --build build-colebrook

The CMake file takes SPARROW from an installed package or from ``SPARROW_ROOT``, and asks Python for Honeycomb UQ's
headers (:func:`honeycomb_uq.include_dir`). The script runs the same two commands, then loads the library:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [load]
   :end-before: # [/load]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 1

The library's name depends on the system (``libcolebrook.so`` on Linux, ``libcolebrook.dylib`` on macOS,
``colebrook.dll`` on Windows); ``CppModel`` takes its path. The loaded model has the two methods the workflow calls,
``jets(x, order)`` for TSEs and ``values(x)`` for plain runs; any Python object with them can be driven the same way.

4. Check it
-----------

Two checks catch the two ways a conversion to SPARROW's numbers can go wrong (SPARROW's guide, `Checking An
Integration <https://ornl-mdf.github.io/Sparrow/tutorials/checking_an_integration.html>`_): the values must match the
plain runs, bit for bit, and the derivatives must match finite differences.

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [check]
   :end-before: # [/check]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 2-4

The first derivatives agree to about :math:`10^{-8}`, as closely as differences with this step can tell.

5. What a TSE costs
-------------------

The workflow chooses the order by its cost, so time the TSEs on the model itself:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [costs]
   :end-before: # [/costs]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 5-7

:func:`honeycomb_uq.workflow.timed_costs` divides the time of the TSEs of each order by that of the plain runs. A TSE of
order 6 costs about 8 plain runs here, against the 1.3 assumed in Tutorial 1. That assumption fits a large model
whose run is dominated by its solve, where the residual method's extra orders cost little; this model's run is a few
microseconds of arithmetic, so the hypercomplex arithmetic is most of a TSE's time (:doc:`../computing_tses`).

Timings differ from one machine to the next, and this model sits close to a tie between orders 1 and 2, so the script
uses the costs timed when this page was written; the end of step 6 shows what a different timing changes.

6. Run the workflow
-------------------

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [run]
   :end-before: # [/run]
   :dedent: 4

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [truth]
   :end-before: # [/truth]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 8-10

The workflow accepts order 2 on 16 cells, and fresh plain runs put the surrogate's :ref:`relative RMS error
<hiw-error>` at 0.41%, inside the 1% target.

With a TSE of order 2 timed 12% dearer, the workflow chooses order 1:

.. literalinclude:: ../../examples/tutorial_cpp_model.py
   :language: python
   :start-after: # [tie]
   :end-before: # [/tie]
   :dedent: 4

.. literalinclude:: ../_static/tutorials/cpp_model/output.txt
   :language: text
   :lines: 11

That surrogate, on 40 cells, misses the target: its error is 1.31% while its estimate says 0.99%, and more than half of
its squared error comes from the 1.1% of inputs beyond 3 standard deviations. The workflow's estimates are not bounds;
when the accuracy matters, check the surrogate against fresh runs, as here.

.. _cpp-model-inside:

Inside the example code
-----------------------

This section is optional: the steps above did not need it. It shows how ``friction_factor`` gets its derivatives:

.. literalinclude:: ../../examples/cpp_model/colebrook.hpp
   :language: cpp
   :start-at: // Two helpers
   :end-before: }  // namespace colebrook

The function finds :math:`w=1/\sqrt f` from the Colebrook equation by fixed-point iteration. Run whole on SPARROW's
numbers, the iteration's stopping test reads only the value, which converges before the derivatives, and the higher
orders later still (a): a test at :math:`10^{-6}` stops while the coefficients of order 6 are about 1% off. The function
therefore solves for the value in doubles and then lifts the derivatives by the residual method: one correction per
order, with the Jacobian :math:`dR/dw` at the solution, each correction making one more order exact (b).
:doc:`../computing_tses` explains the method, and how it compares with Newton's method run on hypercomplex numbers.

.. figure:: ../_static/tutorials/cpp_model/routes.png
   :alt: Left: errors of the TSE's orders 0, 2, 4 and 6 against iterations of the solver run on SPARROW numbers; the
         higher the order, the later it converges, and tests on the value stop at iterations 5 and 10. Right: the
         same errors against the residual method's corrections; order k drops to rounding at correction k.

   The TSE of order 6 at :math:`Re=10^5` and :math:`\epsilon/D=4.5\times10^{-4}`. Errors below :math:`10^{-16}` are
   drawn at :math:`10^{-16}`.

Where next
----------

- :doc:`../computing_tses`: where TSEs come from, the residual method, and what a TSE costs.
- :doc:`files`: a model that cannot be linked, run elsewhere through request files.
- :doc:`../api/cpp` and :doc:`../MODEL_INTEGRATION`: the export header in full, and codes that implement the residual
  method themselves and keep their state between orders.
