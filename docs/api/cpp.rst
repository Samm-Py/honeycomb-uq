C++ core and SPARROW adapter
================================

The core is header-only in namespace ``honeycomb::uq``. CMake consumers within
this source tree can link the ``honeycomb::uq`` interface target, which carries
the external SPARROW dependency. Installing/exporting a separate C++ package is
not yet part of the build.

Headers
-----------

``honeycomb_uq/atlas.hpp``
   Defines ``coefficient_count``, ``multi_indices``, ``Atlas``, ``FullAtlas``, and
   ``CellAtlas``. Construct
   an atlas from row-major anchors and coefficient rows. Its ``predict_into``
   method takes caller-owned output and scratch; ``scratch_size()`` reports the
   required number of doubles. Raw C++ callers must provide adequately sized,
   nonoverlapping buffers. Optional ID/distance buffers have one entry per query.

``CellAtlas(dimension, anchors, ranks, orders, coefficients, maps, limit)``
   Stores variable cell shapes, packed coefficient rows, and shared schedules.
   ``maps`` packs row-major pseudoinverses of shape ``(rank_k, dimension)``; the
   caller must compute/validate them. Empty maps select full-coordinate cells,
   requiring every rank to equal dimension. Basis factorization is provided by
   the Python construction path. ``schedule_count()`` reports shared shape count.
   Both atlas classes implement the ``Atlas`` prediction interface.

``honeycomb_uq/sparrow_adapter.hpp``
   Defines ``full_jets<D,P>`` for a compatible scalar-templated model. It returns
   normalized coefficients in the atlas layout, reading SPARROW coefficients
   by multi-index. A new dimension/order pair is an explicit C++ instantiation,
   subject to provider compilation and memory costs. ``directional_jets<R,P>``
   accepts runtime physical dimension and packed physical seed bases. Its model
   receives ``std::vector<oti::otinum<R,P>>``. The algebra is sized by R, without
   first constructing a full-dimensional derivative tensor.

``honeycomb_uq/export.hpp``
   Defines ``HONEYCOMB_EXPORT_MODEL(Model, D, P_max)``, which exports a
   default-constructible scalar-templated model through a plain C interface for
   ``honeycomb_uq.CppModel``: ``honeycomb_abi_version``, ``honeycomb_dimension``,
   ``honeycomb_max_order``, ``honeycomb_jets`` and ``honeycomb_values``.
   ``honeycomb_jets`` computes full TSEs with ``full_jets<D,p>``, each order
   ``p = 0..P_max`` compiled once; ``honeycomb_values`` runs the model on doubles,
   a plain run. Both turn a C++ exception into an error code and its message. One model per shared library.
   ``honeycomb_uq.include_dir()`` gives the folder to put on the include path; an
   installed package ships the headers.

See :doc:`../MODEL_INTEGRATION` for a complete custom-model snippet and the Python
integration paths. The C++ correctness test exercises a custom cubic model as
well as mixed quadratic reconstruction, ties, and duplicate rejection:

.. literalinclude:: ../../tests/test_core.cpp
   :language: cpp

This reference describes the existing source interface. A generated Doxygen
reference can be added as the C++ API grows; it is not required to read or build
the current documentation.
