Installation
============

.. code-block:: bash

   python -m pip install pygarble

The base install has no runtime dependencies and downloads nothing. It
supports Python 3.10 to 3.14. Python 3.8 and 3.9 users keep
``pygarble<0.12``; see :doc:`migration`.

Optional extras
---------------

.. code-block:: bash

   python -m pip install 'pygarble[neural]'        # neural strategy
   python -m pip install 'pygarble[multilingual]'  # subword_classifier (experimental)

* ``neural`` adds onnxruntime, tokenizers, huggingface_hub and numpy for the
  ``neural`` strategy. It downloads a model of about 108 MB on first use.
  For offline machines, see "Optional neural strategy" in
  :doc:`strategy-guide`. It also covers ``subword_classifier``.
* ``multilingual`` adds only tokenizers, for ``subword_classifier``, whose model
  is not shipped yet, so for now it needs a model directory of your own.

``ngram_classifier`` is in the base install and needs neither.

Verify the installation
-----------------------

.. code-block:: python

   import pygarble
   from pygarble.gibberish import EnsembleDetector

   print(pygarble.__version__)
   detector = EnsembleDetector()
   assert detector.predict("Hello world") is False
   assert detector.predict("asdfghjkl") is True

Install from source
-------------------

For unreleased changes from ``main``, with Git installed:

.. code-block:: bash

   python -m pip install "pygarble @ git+https://github.com/brightertiger/pygarble.git@main"

Replace ``main`` with a reviewed commit SHA for a reproducible install. For an
editable checkout, clone the repository and run ``python -m pip install -e .``.

Development tools
-----------------

The ``dev`` extra installs test, lint and typing tools; ``docs`` installs
Sphinx and the sphinx-immaterial theme (built on Python 3.14). Neither is
needed to use the package.

.. code-block:: bash

   python -m pip install -e ".[dev,docs]"

See :doc:`quickstart` for usage.
