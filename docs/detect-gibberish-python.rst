How to detect gibberish text in Python
======================================

Free-text fields collect junk: keyboard mashing in a survey box, random
strings in a sign-up form, mojibake from a bad decode. pygarble flags these
locally, in plain Python, with no API calls and no runtime dependencies.

.. code-block:: bash

   pip install pygarble

The three kinds of junk
-----------------------

``EnsembleDetector`` runs several checks and flags a text when any of them
does. ``predict`` returns ``True`` for gibberish and ``score`` returns a
number from 0 to 1. The score is not a probability.

**Keyboard mashing.** Runs of adjacent keys and strings that no English word
resembles.

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   for text in ["asdkjh qwpoeiru zmxncb", "qwertyuiop", "hjkhjkhjk"]:
       print(repr(text), detector.predict(text), round(detector.score(text), 2))

.. code-block:: text

   'asdkjh qwpoeiru zmxncb' True 0.97
   'qwertyuiop' True 0.94
   'hjkhjkhjk' True 0.94

**Random strings.** Letters with no language structure.

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   for text in ["qzxjkvwpfhtr", "bkqwzxvjmpl rtfgh"]:
       print(repr(text), detector.predict(text), round(detector.score(text), 2))

.. code-block:: text

   'qzxjkvwpfhtr' True 0.95
   'bkqwzxvjmpl rtfgh' True 0.96

**Mojibake.** Text decoded with the wrong encoding, such as UTF-8 read as
Latin-1.

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   for text in ["Ã©lÃ¨ve cafÃ© naÃ¯ve", "Hello wÃ¶rld"]:
       print(repr(text), detector.predict(text), round(detector.score(text), 2))

.. code-block:: text

   'Ã©lÃ¨ve cafÃ© naÃ¯ve' True 0.95
   'Hello wÃ¶rld' True 0.57

Ordinary text scores low:

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   print(detector.score("Thanks, the delivery arrived on time."))  # 0.0

The default checks are not exhaustive. A made-up word that is easy to
pronounce can pass, and so do identifiers such as UUIDs, hashes and base64,
which are recognised by their shape. Test your own junk before relying on a
profile.

Choosing a threshold
--------------------

``predict`` is ``score(text) >= threshold``, with a default threshold of 0.5.
Pass ``threshold`` to the constructor to change it. Scores in the middle of
the range are where the choice matters:

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   texts = ["asdf jkl", "Hello wÃ¶rld", "qwerty uiop", "n/a",
            "My name is Xiomara Quispe"]
   for text in texts:
       print(repr(text), round(detector.score(text), 3))

   for threshold in (0.5, 0.8, 0.9):
       strict = EnsembleDetector(threshold=threshold)
       print(threshold, [strict.predict(text) for text in texts])

.. code-block:: text

   'asdf jkl' 0.675
   'Hello wÃ¶rld' 0.569
   'qwerty uiop' 0.908
   'n/a' 0.0
   'My name is Xiomara Quispe' 0.0
   0.5 [True, True, True, False, False]
   0.8 [False, False, True, False, False]
   0.9 [False, False, True, False, False]

A higher threshold flags fewer texts: fewer false positives and more misses.
Because scores are heuristic, pick the threshold from labelled examples of
your own data. :doc:`calibration` shows how to sweep candidate thresholds and
read precision, recall and the false-positive rate.

Recipes
-------

Validate form or survey free text
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Reject or ask again when the answer looks like junk. Flagging a real answer
costs the user a retry, so use a higher threshold if that matters more than
catching junk.

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()

   def check_comment(text: str) -> str | None:
       """Return an error message, or None when the text is acceptable."""
       if detector.predict(text):
           return "That doesn't look like a real answer. Please rewrite it."
       return None

   print(check_comment("The checkout page was slow on my phone."))
   print(check_comment("asdfgh jkl;"))

.. code-block:: text

   None
   That doesn't look like a real answer. Please rewrite it.

Screen inputs before an LLM call
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Skip the request when the input is junk, so you do not pay for a response to
keyboard mashing. ``predict`` also accepts a list and returns one result per
text.

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   prompts = ["Summarise this contract clause.", "jkl;jkl;jkl; qwpoeiru"]

   for prompt, junk in zip(prompts, detector.predict(prompts)):
       if junk:
           print("skipped:", prompt)
       else:
           print("send:", prompt)  # call your LLM client here

.. code-block:: text

   send: Summarise this contract clause.
   skipped: jkl;jkl;jkl; qwpoeiru

Filter a list or a pandas column
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``predict`` takes a list and returns one boolean per text, so filtering is a
comprehension.

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   answers = [
       "The checkout page was slow.",
       "asdfgh jkl",
       "qwpoeiru zmxn",
       "Support fixed it quickly.",
   ]
   flags = detector.predict(answers)
   print([text for text, junk in zip(answers, flags) if not junk])

.. code-block:: text

   ['The checkout page was slow.', 'Support fixed it quickly.']

With pandas, pass the column as a list and store the result as a new column:
``df["gibberish"] = detector.predict(df["answer"].tolist())``, then keep the
clean rows with ``df[~df["gibberish"]]``. pandas is not a pygarble dependency.

How it compares
---------------

The numbers below are for pygarble 0.12 (current figures are in
:doc:`strategy-guide`). They are from :doc:`benchmarks`, which describes the datasets,
the 95 percent intervals and how to reproduce them. The comparison uses the
preprint `How Much Junk Do Rules Catch?
<https://doi.org/10.5281/zenodo.23312785>`_. Every method ran at its default
settings with no tuning, on two English datasets: 3,513 Survey Junk rows
(capture rate only) and 4,000 random strings with 5,971 tweets.

.. list-table::
   :header-rows: 1

   * - Method
     - Survey junk captured
     - Random-string recall
     - Tweets flagged
     - Install (MB)
   * - pygarble ``english`` (default)
     - 0.830
     - 0.947
     - 0.332
     - 1.05
   * - pygarble ``english_fusion``
     - 0.895
     - 0.991
     - 0.068
     - 1.05
   * - gibberish-detector 0.1.1
     - 0.722
     - 0.822
     - 0.003
     - 6.51
   * - lingua 2.2.0
     - 0.989
     - 0.994
     - 0.094
     - 307.47

What this means in practice:

* gibberish-detector flags far fewer tweets (0.3 percent against 6.8 percent
  for ``english_fusion``). It misses more than a quarter of the survey junk.
  When wrongly flagging real text costs more than missing junk, it is the
  better default.
* lingua captures more survey junk (98.9 percent against 89.5 percent) and
  its random-string recall is about the same (0.994 against 0.991). It flags more tweets and needs a
  307 MB install. It identifies a language rather than detecting junk, and the
  benchmark treats any text not detected as English as junk.
* The default ``english`` profile flags 33.2 percent of tweets, so it suits
  form-field junk better than informal text. ``EnsembleDetector(
  profile="english_fusion")`` is the profile measured on tweets.

The datasets are English and short. Long documents are not measured.

Limits
------

* The default checks are for English. They can flag other languages and
  personal names. ``GarbleDetector(Strategy.NGRAM_CLASSIFIER)`` covers 24
  languages with no extra install, and ``Strategy.NEURAL`` is more accurate
  but needs ``pip install "pygarble[neural]"`` and downloads about 108 MB.
  See :doc:`strategy-guide`.
* A clean result does not mean the text is meaningful, correct or in a
  particular language.
* Very short tokens can go either way, and one damaged character in a long
  text does not flag it. ``analyze(text).damage`` lists every damaged
  character; the ``corruption`` profile flags on the first.
* pygarble detects gibberish only. It does not detect secrets, personal data
  or profanity (see :doc:`migration`).

Related pages: :doc:`quickstart`, :doc:`strategy-guide`, :doc:`calibration`,
:doc:`cli`, :doc:`benchmarks`.
