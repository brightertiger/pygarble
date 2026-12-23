Contributing
============

pygarble is a Python package for detecting gibberish, with deterministic
English checks and optional multilingual strategies.
Keep runtime dependencies at zero, document heuristic limitations, and include
regression cases for behavior changes.

Set up a checkout
-----------------

Clone your fork, or use the upstream repository if you have write access:

.. code-block:: bash

   git clone https://github.com/brightertiger/pygarble.git
   cd pygarble
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[dev]"
   python -m pip install -e ".[dev,docs]"
   git switch -c docs/my-change

On Windows, activate with ``.venv\Scripts\activate`` instead.

Validation
----------

Run the checks relevant to your change. The CI test matrix covers Python 3.10 to 3.14.

.. code-block:: bash

   python -m pytest -q   # the package tests
   make lint             # black, isort, flake8 and mypy
   make check            # what CI runs, except the wheel build

``make check`` needs the ``dev``, ``docs`` and ``neural`` extras, the packages the
``training`` job in ``.github/workflows/test.yml`` installs (the training code
needs tokenizers below 1.0), uv (for the Python 3.10 run) and network access: it
downloads the pinned word list, or takes a copy from
``WORDLIST=/path/to/count_1w.txt``. CI also tests the Python versions in between,
macOS and Windows. CI calls the same targets, and
``make help`` lists them for running one at a time. Pass ``PYTHON=`` to choose
the interpreter. ``pre-commit run --all-files`` adds the YAML, TOML, file-size
and merge-conflict checks.

The strategy reference is generated from ``pygarble/gibberish/registry.py`` and
``pygarble/gibberish/options.py``. Update those sources when supported settings
change, then run ``python tools/update_strategy_docs.py``. Keep practical usage guidance in
``docs/strategy-guide.rst`` and runnable examples in the quick start and README.

Module ownership and compatibility
----------------------------------

Make gibberish changes under ``pygarble/gibberish/``. Shared validation and
data stay at the root.
See :doc:`architecture` for the source tree and import mappings.

The old root modules are compatibility pointers.
Preserve class/enum identity, mutable module state and lazy imports when
changing them. ``tests/project/test_module_layout.py`` exercises imports in both
orders, patching through old paths and pickles created before the move.

The documentation uses the sphinx-immaterial theme (CI builds it on Python
3.14). Its captioned toctrees in ``docs/index.rst``
become the navigation tabs.
For documentation changes, build with Sphinx warnings treated as errors,
check local links, and execute the affected Python examples. Mark unreleased
features clearly.
The base suite executes every block labelled ``python`` via
``tests/project/test_docs_snippets.py``. Use a ``text`` block for an
example that should not run.

Data and evaluation
-------------------

Use :doc:`benchmarks` for the preprint benchmark. ``make benchmark-verify``
recomputes its metrics from the committed predictions and needs only numpy.
``make preprint`` rebuilds the preprint and needs matplotlib and tectonic.
Neither replaces the committed results; report a new run as a new version.

.. code-block:: bash

   make benchmark-verify PYTHON=/path/to/venv/bin/python
   make check-data

Data generation downloads a pinned source and verifies its checksum. For offline
verification, supply ``--source /path/to/count_1w.txt``. Curated exclusions and additions (``exclude_words`` and ``include_words``) live in
``tools/data_curation.json``; artifact hashes live in ``pygarble/data/manifest.json``.
Do not edit generated tables directly. The generator also writes
language-neutral JSON copies of the tables (``words.json``, ``bigrams.json``,
``trigrams.json``, ``reference.json``, ``ngram_ranks.json``,
``calibration.json``) for ports to other languages; they are hashed in
``manifest.json`` and verified by ``--check``. The ``primed_compression`` rows of
``calibration.json`` are compressed sizes, so ``--check`` expects a stock zlib
build; zlib-ng emits different streams and reports those rows as changed.

The golden corpus ``conformance/golden.jsonl`` freezes the detector output
(``garbled``, ``score``, ``status`` and spans) under every profile. Its inputs
are ``conformance/golden_inputs.json``, a seeded sample of 300 random
strings and 300 tweets from the preprint benchmark's open dataset (Hugging Face
Sowmya15/gibberish_multilingual, Apache-2.0), followed by hand-written edge
inputs in ``golden.py``. ``sample_golden_inputs.py`` records how the sample was
drawn and needs the raw dataset; the golden check does not. CI runs
``python conformance/golden.py --check``; regenerate with
``python conformance/golden.py --write`` only when a behaviour change is
intended, and review the diff. Any port must reproduce it exactly; span offsets
are Unicode code points.

``make stability`` applies small edits to a fixed corpus and fails when too
many verdicts flip, or when the default profile flags too many ordinary
sentences in five other languages. Its limits are in
``conformance/stability_limits.json``; a change that misses one needs a fix in
the evidence layer, not a higher limit.

``conformance/golden_strategies.jsonl`` is checked and written by the same
command. It freezes the scores the profiles do not reach: each strategy alone,
the remaining voting modes and allowlists. It is a regression check for this
package, not part of the port contract.

Package validation
------------------

.. code-block:: bash

   python -m pip install build twine
   python -m build
   python -m twine check --strict dist/*

Also verify the wheel in a fresh environment with ``pip install --no-deps``.
Building artifacts does not publish them. Publishing is a separate maintainer
action; do not create release tags or dispatch publishing workflows as part of
routine documentation or implementation changes.

Pull requests and issue reports
-------------------------------

Use a feature or fix branch and open a pull request with the problem, resulting
behavior, and relevant validation. Update user documentation when the API or
classification policy changes. Include tests for new behavior or fixes; avoid
claiming unexecuted checks passed.

For an issue, include a minimal input, expected and actual results, Python and
package versions, profile or strategy, and configuration. See existing tests for
examples of batch contracts, explanations, and English-specific behavior.
