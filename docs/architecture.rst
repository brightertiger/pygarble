Module layout and compatibility
===============================

pygarble is a gibberish detector. Its code is in ``pygarble.gibberish``;
the old 0.8.0 import paths remain as small compatibility pointers. The base
install has no runtime dependencies.

Source tree
-----------

.. code-block:: text

   pygarble/
     gibberish/
       detector.py   # one strategy
       ensemble.py   # profiles and voting
       strategies/   # individual checks, loaded lazily
       analysis.py   # immutable gibberish result types
       calibration.py
       preprocessing.py # canonical text, tokens, shared features
       pieces.py     # the evidence layer: word weights and one sum
       registry.py
       scoring.py
       options.py
     data/           # dictionaries and portable JSON tables
     validation.py   # common input validation
     cli/            # line-oriented pygarble command
       __init__.py   # main and the public names
       _io.py        # input reading, escaping, exit codes
       _stdout.py    # UTF-8, "\n" stdout and quiet closed pipes
       _parser.py    # argument parser
       _gibberish.py # check, score, analyze, calibrate

The old detector modules (``core``, ``detector``, ``ensemble``, ``registry``,
``strategies`` and others) also remain at the root as compatibility pointers.
Add implementation changes to the canonical folders above. Portable JSON
copies stay under ``pygarble/data/`` for existing consumers. Runtime
detectors use Python tables, not those JSON copies.

Processing and cost
-------------------

Gibberish detectors extract text features and evaluate the selected
strategies. Ensembles combine applicable evidence according to their voting
policy. Strategies and the dictionary load lazily, on first use.

No built-in path calls an LLM. The base install downloads nothing; only the
optional ``neural`` strategy downloads its model, on first use. Measure the
configurations and input sizes you intend to deploy.

Compatibility pointers
----------------------

.. list-table:: Representative import paths
   :header-rows: 1
   :widths: 45 55

   * - Supported existing path
     - Canonical path for new code
   * - ``pygarble.GarbleDetector``, ``pygarble.core.GarbleDetector``
     - ``pygarble.gibberish.GarbleDetector``
   * - ``pygarble.EnsembleDetector``, ``pygarble.ensemble.EnsembleDetector``
     - ``pygarble.gibberish.EnsembleDetector``
   * - ``pygarble.Strategy``, ``pygarble.registry.Strategy``
     - ``pygarble.gibberish.Strategy``
   * - ``pygarble.analysis``, ``pygarble.calibration``
     - ``pygarble.gibberish.analysis``, ``pygarble.gibberish.calibration``
   * - ``pygarble.strategies`` and its submodules
     - ``pygarble.gibberish.strategies`` and its submodules

Old and new paths share classes, strategy enums, rule tables and module
caches. The old strategy package forwards exports lazily; its submodules
point to canonical modules. There are no duplicate detection implementations
or new deprecation warnings.

Pickles referencing the old paths still load. Class introspection and newly
written pickles use canonical paths; loading those new pickles in older
pygarble versions is not guaranteed. See :doc:`migration` for a runnable
import example and :doc:`contributing` for the compatibility checks.

Research and maintenance layout
-------------------------------

The preprint describes the software and measures it on public data. The
repository keeps that evidence apart from the library:

.. code-block:: text

   pygarble/           # installable library and compatibility pointers
   tests/              # package unit and integration tests
   tools/              # data and documentation generation, discovery checks
   conformance/        # golden vectors (port contract)
   docs/               # maintained website and user guides
   paper/
     preprint/         # preprint LaTeX source, generated tables and PDF
     benchmark/        # frozen protocol, deviations, manifest and results
     scripts/
       benchmark/      # benchmark scoring, verification and preprint tables

Only ``pygarble`` is installed as library code. The benchmark's baselines and
plotting packages are installed in a separate environment and add no
dependencies to the base package.
Measured results and benchmark scope are linked from :doc:`benchmarks`.

Within gibberish analysis, every strategy declares a ``Kind`` in
``strategies/base.py``: what it is asked about and what its answer means.

* ``FIT``, ``PATTERN`` and ``SHARE`` strategies judge one word at a time;
  ``POOL`` judges all doubtful words together; ``STREAM`` judges all words in
  order.
* ``TEXT`` strategies read the canonical text and ``RAW`` strategies the text
  as given. ``TEXT`` is the default, so a subclass written for an earlier
  release works unchanged.

For the first five, ``BaseStrategy.evaluate`` takes the weighted words from
``TextFeatures.pieces``, applies the strategy's rule to each, and adds the
answers up in ``pieces.strongest``. The word weights and the constants of the
sum are in ``pieces.py`` and nowhere else; a strategy holds only its own rule.
:doc:`strategy-guide` describes the layer for users.

Evidence consists of a score, applicability,
reason and optional spans; the ensemble combines only applicable signals.
``analyze()`` records all signals, while ``predict()`` can short-circuit ``any``
and ``all`` decisions.
