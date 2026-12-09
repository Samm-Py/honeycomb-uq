Keeping documentation and code together
===========================================

Documentation is part of each library milestone. Add or update the relevant
guide, API page, and runnable example when behavior changes. Mark planned
features as planned until their public interfaces and checks are available.

Tutorial source of truth
----------------------------

Tutorial programs live in ``examples/tutorial_*.py``. Their Sphinx pages use
``literalinclude`` to extract marked blocks from the actual files. Edit the
program first, then revise the explanation and regenerate example output.
Do not maintain a second independent copy of executable tutorial code in prose.

A tutorial should explain:

* The problem, input law, and prerequisites.
* Construction choices, budgets, and random streams.
* How to run the full program and where it writes results.
* How to check or interpret its numerical output, including limitations.
* Which API/reference page to read next.

Use figures when they help interpret the result. Keep scripts usable without
plotting through ``--no-plot`` where appropriate. Scientific plots should come
from computed results, with generating code and configuration available.

Generate the published snapshots
------------------------------------

After building the library and installing ``docs/requirements.txt``:

.. code-block:: console

   PYTHONPATH=python python docs/generate_tutorial_assets.py

The generator runs the complete tutorials with their default numerical budgets,
records stdout, summaries, and plots under ``docs/_static/tutorials/``, and writes
script/library Python source hashes, the compiled module hash, and environment
versions to a manifest. These small assets are
kept with the documentation so normal HTML builds do not rerun simulations.
Review numerical changes rather than silently accepting refreshed snapshots.

The generator does not regenerate or validate the research paper's results.
Tutorial outputs may vary across numerical-library versions and should not be
used as exact timing or optimizer-output regression fixtures.

Check before completing a change
------------------------------------

.. code-block:: console

   PYTHONPATH=python python -m unittest discover -s tests -p 'test_tutorials.py' -v
   python -m sphinx -b doctest -W --keep-going docs docs/_build/doctest
   python -m sphinx -b html -W --keep-going docs docs/_build/html

The tutorial tests run the actual programs with smaller integration/validation
budgets and inspect their outputs. The doctest builder checks short executable
snippets. The warning-as-error HTML build checks includes, API imports, assets,
and internal references. Run the broader library tests when implementation
changes warrant them.

For external URL checking, use Sphinx's optional ``linkcheck`` builder when
network access is available. Hosted publication is a separate step; a local
HTML build does not deploy anything.
