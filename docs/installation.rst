Installation
============

pygarble requires Python 3.8 or later. The base install has no runtime
dependencies; its bundled character statistics and dictionary require no
inference-time downloads.

This documentation describes the current source. ``pip install pygarble``
installs the latest release. Screening (secrets, PII, profanity and redaction)
was removed after 0.11; pin ``pygarble<0.12`` to keep using it. See
:doc:`migration` for the version boundary.

Install a release
-----------------

.. code-block:: bash

   python -m pip install pygarble
   python -m pip show pygarble

Install from source
-------------------

To use unreleased changes from ``main``, with Git installed:

.. code-block:: bash

   python -m pip install "pygarble @ git+https://github.com/brightertiger/pygarble.git@main"

Replace ``main`` with a reviewed commit SHA to pin a reproducible installation.
For an editable checkout:

.. code-block:: bash

   git clone https://github.com/brightertiger/pygarble.git
   cd pygarble
   python -m pip install -e .

When evaluating an unmerged change, check out its reviewed branch or commit
before the install command.

Optional learned strategies
---------------------------

.. code-block:: bash

   python -m pip install 'pygarble[multilingual]'  # subword_classifier
   python -m pip install 'pygarble[neural]'        # neural
   python -m pip install -e ".[neural]"            # from a source checkout

Both extras need Python 3.9 or newer. ``multilingual`` adds only tokenizers,
for the ``subword_classifier`` strategy; ``neural`` adds onnxruntime,
tokenizers, huggingface_hub and numpy for the ``neural`` strategy, and also
covers ``subword_classifier``. See :doc:`strategy-guide`. The base package,
including the ``ngram_classifier`` strategy, needs none of them.

Verify the installation
------------------------------

.. code-block:: python

   import pygarble
   from pygarble.gibberish import EnsembleDetector

   print(pygarble.__version__)
   detector = EnsembleDetector()
   assert detector.predict("Hello world") is False
   assert detector.predict("asdfghjkl") is True

Development tools
-----------------

The ``dev`` extra installs test, formatting, lint, and typing tools. The
``docs`` extra installs Sphinx and the sphinx-immaterial theme. The theme
needs Python 3.10 or newer; the documentation is built on Python 3.12.
Neither is required to use the package.

.. code-block:: bash

   python -m pip install -e ".[dev,docs]"

See :doc:`quickstart` for usage and :doc:`migration` when upgrading.
