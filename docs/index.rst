pygarble: detect garbled text
=============================

**Detect gibberish (keyboard mashing, random strings, mojibake) in Python,
locally, with no API calls. The base install has no dependencies.**

.. code-block:: bash

   pip install pygarble

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   print(detector.predict("asdkjh qwpoeiru zmxncb"))  # True
   print(detector.score("asdkjh qwpoeiru zmxncb"))  # 0.97 (rounded)
   print(detector.predict("Thanks, lgtm. See you at 10."))  # False

``predict`` returns ``True`` when the text is flagged as gibberish. ``score`` is
a number from 0 to 1; it is not a probability.

`Try it in the browser <https://huggingface.co/spaces/brightertiger/pygarble-demo>`_.

Which detector should I use?
----------------------------

.. list-table::
   :header-rows: 1

   * - Your text
     - Use
     - Needs
   * - English
     - ``EnsembleDetector()`` (default profile ``english``)
     - nothing
   * - Many languages (24), no dependencies
     - ``GarbleDetector(Strategy.NGRAM_CLASSIFIER)``
     - nothing (a 4.2 MB table is in the package)
   * - Many languages, most accurate
     - ``GarbleDetector(Strategy.NEURAL)``
     - ``pip install "pygarble[neural]"``; about 108 MB model downloaded on first use

.. code-block:: python

   from pygarble import GarbleDetector, Strategy

   detector = GarbleDetector(Strategy.NGRAM_CLASSIFIER)
   print(detector.predict("नमस्ते दुनिया"))  # False
   print(detector.predict("asdkjh qwpoeiru"))  # True

The default checks are for English and can flag other languages and personal
names. A clean result does not prove the text is meaningful. See
:doc:`quickstart` for more examples, :doc:`strategy-guide` for choosing and
tuning, :doc:`cli` for the command line and :doc:`migration` when upgrading.

Measured results
----------------

A preprint measures the English detectors on two public English datasets,
Survey Junk and Tweets vs. Random Strings, against two CPU baselines at default
settings. It used pygarble 0.12. On the current code the ``english_fusion``
profile captures 86.5% of the survey junk and recalls 98.1% of the random
strings at a precision of 0.966. The default ``english`` profile is tuned for
form-field junk and flags 25.2% of tweets. The table in :doc:`strategy-guide` compares the profiles with
``ngram_classifier`` and ``neural``. Read :doc:`benchmarks` for every result,
the limitations and the reproduction commands.

Citing pygarble
---------------

Cite the preprint for the benchmark results and the software entry for the
library. The preprint is archived on Zenodo under DOI
`10.5281/zenodo.23312785 <https://doi.org/10.5281/zenodo.23312785>`_, which always resolves to the latest version.

.. code-block:: bibtex

   @misc{rao2026pygarble,
     author       = {Rao, Ujjwal Singh and Singh, Ricky},
     title        = {How Much Junk Do Rules Catch? Evaluating and Tuning pygarble, a Dependency-Free Gibberish Screener, on Survey Responses and Social-Media Text},
     year         = {2026},
     howpublished = {Preprint, Zenodo},
     doi          = {10.5281/zenodo.23312785},
     url          = {https://doi.org/10.5281/zenodo.23312785}
   }

   @misc{pygarble,
     author       = {Rao, Ujjwal Singh and Singh, Ricky},
     title        = {pygarble: deterministic detection of garbled text (gibberish)},
     year         = {2026},
     howpublished = {\url{https://github.com/brightertiger/pygarble}},
     note         = {Version 0.12.2, https://github.com/brightertiger/pygarble/releases/tag/v0.12.2}
   }

.. The captions below become the navigation tabs of the Material theme.

.. toctree::
   :hidden:

   Home <self>

.. toctree::
   :maxdepth: 2
   :caption: Use

   installation
   quickstart
   detect-gibberish-python
   cli
   examples
   migration

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   remove-gibberish-rows-pandas
   validate-user-input-before-llm-gibberish
   find-mojibake-encoding-errors-python

.. toctree::
   :maxdepth: 2
   :caption: Gibberish

   strategy-guide
   strategies
   calibration

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   architecture
   benchmarks

.. toctree::
   :maxdepth: 2
   :caption: Maintainers

   contributing
   publishing
