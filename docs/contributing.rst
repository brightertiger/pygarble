Contributing
============

pygarble is a deterministic Python package for text screening: secrets, PII,
profanity and English gibberish.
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

Run the checks relevant to your change. The CI test matrix covers Python 3.8–3.13.

.. code-block:: bash

   python -m pytest -q
   black --check pygarble tests paper/scripts paper/regression docs/_ext
   isort --check-only pygarble tests paper/scripts paper/regression docs/_ext
   flake8 pygarble tests paper/scripts paper/regression docs/_ext
   mypy pygarble
   pre-commit run --all-files
   python paper/scripts/update_strategy_docs.py --check
   python -m sphinx -n -W --keep-going -b html docs /tmp/pygarble-docs

The strategy reference is generated from ``pygarble/gibberish/registry.py`` and
``pygarble/gibberish/options.py``. Update those sources when supported settings
change, then run ``python paper/scripts/update_strategy_docs.py``. Keep practical usage guidance in
``docs/strategy-guide.rst`` and runnable examples in the quick start and README.

Module ownership and compatibility
----------------------------------

Make gibberish changes under ``pygarble/gibberish/`` and screening changes
under ``pygarble/screening/``. Keep category-specific rules beside their
detector; shared findings, redaction, validation and data stay at the root.
See :doc:`architecture` for the source tree and import mappings.

The old root modules and category packages are compatibility pointers.
Preserve class/enum identity, mutable module state and lazy imports when
changing them. ``tests/test_module_layout.py`` exercises imports in both
orders, patching through old paths and pickles created before the move.
``tests/test_screening.py`` checks that standalone screening does not load
the gibberish engine or optional dependencies by default.

For backend changes, install the Python extras and Gitleaks, then run:

.. code-block:: bash

   python -m pip install -e ".[screening,dev]"
   gitleaks version
   python -m pytest tests/test_screening*.py -q

Set ``PYGARBLE_GITLEAKS`` to an executable path for integration tests if
Gitleaks is not on PATH. Tests requiring unavailable optional tools skip;
report those skips rather than treating them as executed checks. CI tests
all backends on Python 3.8 and 3.12, including a pinned Gitleaks executable.
Keep backend imports optional and do not add inference-time network calls.

The documentation uses the sphinx-immaterial theme, so build it on Python
3.10 or newer (CI uses 3.12). Its captioned toctrees in ``docs/index.rst``
become the navigation tabs.
For documentation changes, build with Sphinx warnings treated as errors,
check local links, and execute the affected Python examples. Optional-backend
examples need their dependencies installed. Mark unreleased features clearly
and keep the standalone and combined scanner contracts distinct.
The base suite executes every block labelled ``python`` via
``tests/test_docs_snippets.py``. Follow the existing ``text`` block convention
for examples requiring optional packages or external executables, and execute
those examples separately with their dependencies installed.

Data and evaluation
-------------------

Use :doc:`benchmarks` for the preprint benchmark. ``make benchmark-verify``
recomputes its metrics from the committed predictions and needs only numpy.
``make preprint`` rebuilds the preprint and needs matplotlib and tectonic.
Neither replaces the committed results; report a new run as a new version.

.. code-block:: bash

   make benchmark-verify PYTHON=/path/to/venv/bin/python
   python paper/scripts/generate_data.py --check

Data generation downloads a pinned source and verifies its checksum. For offline
verification, supply ``--source /path/to/count_1w.txt``. Curated exclusions and additions (``exclude_words`` and ``include_words``) live in
``paper/scripts/data_curation.json``; artifact hashes live in ``pygarble/data/manifest.json``.
Do not edit generated tables directly. The generator also writes
language-neutral JSON copies of the tables (``words.json``, ``bigrams.json``,
``trigrams.json``, ``reference.json``, ``ngram_ranks.json``,
``calibration.json``) for ports to other languages; they are hashed in
``manifest.json`` and verified by ``--check``. The ``primed_compression`` rows of
``calibration.json`` are compressed sizes, so ``--check`` expects a stock zlib
build; zlib-ng emits different streams and reports those rows as changed.

The golden corpus ``paper/regression/golden.jsonl`` freezes the detector output
(``garbled``, ``score``, ``status`` and spans) under every profile. Its inputs
are ``paper/regression/golden_inputs.json``, a seeded sample of 300 random
strings and 300 tweets from the preprint benchmark's open dataset (Hugging Face
Sowmya15/gibberish_multilingual, Apache-2.0), followed by hand-written edge
inputs in ``golden.py``. ``sample_golden_inputs.py`` records how the sample was
drawn and needs the raw dataset; the golden check does not. CI runs
``python paper/regression/golden.py --check``; regenerate with
``python paper/regression/golden.py --write`` only when a behaviour change is
intended, and review the diff. Any port must reproduce it exactly; span offsets
are Unicode code points.

Screening rules
---------------

Rule tables live in ``pygarble/screening/secrets/patterns.py``,
``pygarble/screening/pii/patterns.py`` and
``pygarble/screening/profanity/wordlist.py``. Their
JSON copies for ports are regenerated by ``python paper/scripts/generate_data.py``
and verified by ``--check``. Vectors in the JSON table are split into
8-character chunks so secret scanners do not flag them. When you add a rule, extend the matching
precheck and anchor tables too; a length guard raises at import otherwise.
Every new rule needs positive and negative cases in
``paper/regression/scan_vectors.json``; a new PII rule must add at least one
positive vector, so the golden scan corpus covers it.

.. code-block:: bash

   python paper/regression/golden_scan.py --check
   python paper/regression/throughput.py
   python paper/regression/throughput.py --chunk-bytes 4096

``paper/regression/scan_vectors.json`` holds the expected findings for every rule
and ``paper/regression/clean_corpus/`` holds ordinary prose that must stay free of
findings; the test suite checks both. ``golden_scan.py --check`` runs in CI
and compares full :class:`pygarble.Scanner` output over the vectors, the
clean corpus and the gibberish golden inputs with
``paper/regression/golden_scan.jsonl``, which stores text hashes, never text.
Regenerate it with ``--write`` only for an intended behaviour change. The throughput
script reports MB/s per category on a synthetic corpus; use it to compare
before and after a change on the same machine.

Package validation
------------------

.. code-block:: bash

   python -m pip install build twine
   python -m build
   python -m twine check dist/*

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
