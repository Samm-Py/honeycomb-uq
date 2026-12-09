Saving, loading, and checkpoints
==================================

Saved surrogates
----------------

.. automethod:: sparrow_srom.SROM.save

.. automethod:: sparrow_srom.SROM.load

.. code-block:: python

   surrogate.save("bracket.srom")
   surrogate = ss.SROM.load("bracket.srom")      # no model needed; same predictions, bit for bit

**Contents.** A file holds:

- everything needed to predict: anchors, coefficients, orders, ranks, and
  direction bases with their coordinate maps;
- everything needed for statistics: the input law and the anchor probabilities;
- provenance: the construction ID, provider identity, construction diagnostics,
  the ``StagedOrder`` order selection, and the library version;
- an attached ``surrogate.validation`` report, whose model runs are expensive
  to repeat.

It does not hold the model, analysis results (output distributions, Sobol,
Shapley), or the internal states of incremental providers. Those states live in
the model's process, so ``refine`` after ``load`` reopens them and records the
anchors as reruns.

**Format.**

- One NumPy ``.npz`` archive of arrays plus a JSON metadata string.
- It is read without pickle, so opening a file cannot execute code, and it is
  portable across machines and Python/NumPy versions.
- Every array and the metadata carry SHA-256 checksums: a damaged file fails to
  load with a "corrupted" error instead of predicting wrongly.
- A format version lets later releases read today's files. A file from a newer
  release is refused with a request to upgrade.
- Saves are atomic (a temporary file is written, then renamed), so a crash never
  leaves a partial file that looks complete.

Direction coordinate maps are stored too. They are pseudo-inverses whose last
bits can differ between LAPACK builds. Loading recomputes them, checks agreement
to rounding, and uses the saved ones, so predictions match exactly across
machines.

**Input laws.** The built-in laws (``Normal`` and ``Uniform`` marginals of an
``Independent`` law, and ``MultivariateNormal``) are saved by their parameters.
A custom law object raises an error naming it. ``include_distribution=False``
saves the surrogate without its law: the loaded surrogate predicts, but
statistics then require a law.

Construction checkpoints
------------------------

For expensive models, pass ``checkpoint`` to ``build`` (or ``fit``, ``refine``,
and ``StagedOrder`` builds through ``build``):

.. code-block:: python

   surrogate = ss.SROM.build(anchors, model, order=3, checkpoint="run.ckpt")
   # After a crash, run the same line again: only the missing anchors call the model.

- **Saving:** the model is called in chunks of ``checkpoint_every`` anchors
  (default 1). After each chunk the completed jets are saved atomically. On the
  benchmark-6 application, one-anchor calls cost no more than grouped calls.
- **Reuse:** a rerun with the same path reuses the saved jets and requests only
  the missing anchors. A saved higher-order jet also serves lower-order requests
  through its prefix.
- **Mismatches:** reuse requires the same provider identity, anchor locations,
  ranks, and direction bases. Any difference raises an error naming it, so jets
  from different setups are never mixed.
- **Budgets:** ``max_model_evaluations`` counts only the anchors the checkpoint
  lacks.
- **Staged order selection:** ``build`` with a ``StagedOrder`` policy also saves
  each refinement round's jets. A rerun repeats the deterministic policy (same
  seeds) and takes jets from the file, so it reproduces the same orders without
  model calls.
- **Provider states** are not saved. Anchors taken from a checkpoint have no
  state, and a later ``refine`` reopens them.
- **Not a surrogate file:** ``load`` refuses a checkpoint, so an unfinished
  construction cannot be mistaken for a finished one. The file is kept after a
  successful build, so it can serve later rebuilds or refinements.

``construction_diagnostics["checkpoint"]`` records the path, reused anchors, and
number of writes. A ``refine`` entry lists cells taken from the checkpoint under
``from_checkpoint``.
