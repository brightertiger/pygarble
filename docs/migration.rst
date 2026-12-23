Upgrading
=========

Unreleased: scores and verdicts change
--------------------------------------

Names, signatures, options and old pickles keep working. Scores do not stay
the same, so **a threshold tuned on an earlier release must be tuned again**
(see :doc:`calibration`). What changes in practice:

* **Small edits swing the verdict far less.** A digit added to a mashed word,
  or an invisible character inside it, used to move the default profile
  between 0 and 1.
* **Unknown lowercase words count more.** Flipping the case of a word no longer
  takes it out of judgement, but an unknown lowercase word counts more than a
  capitalised one, which is often a name. The dictionary is larger, so fewer
  words are unknown: in our tests lowercase names in a sentence went from 23%
  flagged to 7.5%, while rare lowercase words, on their own, went from 1.1% to
  3.3%. Pass known terms in ``allowlist``.
* **The dictionary is new.** It has about 180,000 words instead of 49,534, with
  inflected forms, names and recent words. Some web slang, misspellings and
  abbreviations it used to know are gone. From import to the first verdict
  now takes about 205 ms instead of 30, and the process peaks at 70 MB instead
  of 29.
* **Short mash is caught less by the default profile**: 82% of 5-letter strings
  (86% before), 73% of 4 letters (81%) and 51% of 3 letters (61%), partly
  because more of them are now one edit from a known word. Mash of 6 letters or
  more is caught more often.
* **Technical prose is flagged more often**: 4.0% of sentences from manual
  pages, 2.6% before. Pass known terms in ``allowlist``.
* **One stray damaged character in a sentence no longer flags it** in the
  ``english`` and ``english_extended`` profiles. Several close together do,
  also inside a long text, and in a text of two or three words one can still
  be enough. If you relied on that, read
  ``analyze(text).damage``, use the ``corruption`` profile, which still flags
  the first damaged character, or pass
  ``strategy_kwargs={"control_characters": {"by_amount": False}, "mojibake": {"by_amount": False}}``.
* **Identifiers are recognised by shape.** URLs, paths, UUIDs, JWTs, hex and
  base64 are left out of the evidence, so a base64 string is not gibberish.
  Their content is not judged: mash dressed as an address or a path
  (``sdkfjhskdjfh.com``, ``/sdkfj/hskdj``) passes, and so does a long random
  string of mixed case and digits, which looks like base64. A random string that mixes letters and digits but has no such shape is now
  flagged.
* **Other languages are flagged more often by the English profiles**, most of
  all Polish, Turkish and Dutch, and short German sentences. Use
  ``ngram_classifier`` or ``neural`` for text that is not English.
* **Scores are rarely exactly 1.0** for language evidence. A threshold of 1.0
  flags almost nothing.
* **The n-gram classifier moves too.** It leaves identifiers out, so a URL
  appended to a mashed word no longer hides it.
* **english_fusion catches less short mash** (3 to 5 letters: 83% before, 54%
  now) and flags far fewer tweets (6.8% before, 1.7% now).
* **Pickles.** A pickled profile scores like a new one. A single strategy or a
  custom ensemble keeps the option values stored in it, old defaults
  included; rebuild the detector to get the new defaults.
* ``skip_known_words`` and ``window_words`` are accepted and have no effect.
* ``pattern_matching`` with your own ``patterns`` is scored on the whole text,
  as before, because an expression may span several words. Without that option
  it judges one word at a time.
* A strategy class of your own that extends ``BaseStrategy`` works unchanged: it is
  given the text exactly as you passed it.

``Analysis.model_version`` is ``english-v4``, so stored results from before and
after can be told apart. Compare old and new decisions on a sample of your
inputs before you upgrade.

Screening removed in 0.12.0
---------------------------

Screening was removed in pygarble 0.12.0, and pygarble is a gibberish
detector only. These were removed: secrets, PII and profanity detection and
redaction; ``Scanner``, ``scan``, ``redact``, ``Finding``, ``ScanReport`` and
``Redaction``; ``SecretsDetector``, ``PIIDetector`` and ``ProfanityDetector``;
the ``pygarble.screening`` package; the ``pygarble scan`` and
``pygarble redact`` subcommands and the ``pygarble-screen`` command; and the
``phones``, ``stdnum``, ``secrets`` and ``screening`` extras with their
optional backends.

To keep using any of them, pin ``pygarble<0.12``. Accessing a removed
top-level name raises ``AttributeError``:

.. code-block:: text

   pygarble.Scanner was removed: screening (secrets, PII, profanity, redaction) was removed after pygarble 0.11; pin "pygarble<0.12" to keep using it

The gibberish APIs (``GarbleDetector``, ``EnsembleDetector``, ``Strategy``,
``calibrate``), the ``check``, ``score``, ``analyze`` and ``calibrate``
commands, and the 0.8.0 import paths are unchanged.

Python 3.10 and newer from 0.12.0
---------------------------------

From 0.12.0, pygarble supports Python 3.10 to 3.14. Python 3.8 and
3.9 are no longer supported; on them, ``pip`` keeps installing 0.11.x, and
you can pin ``pygarble<0.12`` to make that explicit.

Upgrading from 0.8.0 to 0.11.0
------------------------------

0.11.0 is the first release after 0.8.0. Versions 0.9.0 and 0.10.0 were
development milestones and were never published to PyPI, so everything below
reaches 0.8.0 users at once. ``pip install --upgrade pygarble`` installs
0.11.0; see :doc:`installation`.

**0.11.0 is a breaking release relative to 0.8.0.** Imports, constructor
signatures and ``Strategy`` members from 0.8.0 keep working, but gibberish
scores and decisions change, and no setting reproduces 0.8.0 output exactly.
The `changelog <https://github.com/brightertiger/pygarble/blob/main/CHANGELOG.md>`_
lists every change.

For how the new defaults perform, see :doc:`benchmarks`. It reports two public
English datasets: Survey Junk (Kaggle, 3,513 junk-only rows, so it measures the
capture rate) and Tweets vs. Random Strings (Hugging Face, 9,971 rows, so it
measures precision, recall and false-positive rate). The default
``english_fusion`` figures are untuned; tuned figures use a 20 percent labelled
sample with group-aware splitting. Baselines ran as installed with default
settings. Reproduce with ``make benchmark-verify``; the full write-up is
`doi:10.5281/zenodo.23312785 <https://doi.org/10.5281/zenodo.23312785>`_.

Find what affects you
~~~~~~~~~~~~~~~~~~~~~

1. Record 0.8.0 decisions and scores on a sample of your real inputs, upgrade
   in a separate environment, and compare. Review both new flags and lost
   flags; neither the preprint benchmark nor the repository's regression checks
   are a production accuracy estimate for your inputs.
2. Run your tests with deprecation and future warnings as errors. This finds
   the 0.8.0 import paths and the settings that will become errors:

   .. code-block:: bash

      python -W error::DeprecationWarning -W error::FutureWarning -m pytest

3. Check the sections below for each exception type your code catches, and for
   any code that compares scores exactly or iterates over all strategies.

Scores changed in every 0.8.0 strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Strategies share one tokeniser. A whitespace-separated chunk that contains a
digit, ``://``, ``@`` or a backslash, starts with ``www.``, ``data:`` or a path
prefix, or has a lowercase-to-uppercase step (camelCase) is treated as
structured, and its letters are not scored as words. Most JWTs, base64 blobs,
GitHub-style tokens, PEM private key blocks, URLs, email addresses, paths and
code identifiers are therefore no longer flagged as gibberish. Affected
strategies include ``MARKOV_CHAIN``, ``LOG_LIKELIHOOD_RATIO``,
``NGRAM_FREQUENCY``, ``WORD_ANOMALY``, ``KEYBOARD_ADJACENCY``,
``KEYBOARD_PATTERN`` and ``LETTER_FREQUENCY``. Some inputs move the other way:
zero-width-joined letters and homoglyph domains can now be flagged. Correctness
fixes in other strategies, listed in the changelog, change further scores.

The gibberish detector does not catch credentials. The secrets detector that
0.11.0 offered for that was removed after 0.11; pin ``pygarble<0.12`` or use a
dedicated secret scanner.

``LOG_LIKELIHOOD_RATIO``, and every ensemble containing it, also differs from
0.8.0 in the last one or two floating-point digits. Regenerate exact-equality
golden files. There is no escape hatch for these changes.

The default ensemble has six members
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``EnsembleDetector()`` adds mojibake, keyboard adjacency and control-character
checks to the 0.8.0 members (Markov chain, likelihood ratio and word anomaly),
still with ``any`` voting. Inputs such as ``qwerty``, mojibake, text containing
NUL and some long URLs can now be flagged, and ``.strategies`` and ``.weights``
have six entries. ``profile="legacy"`` selects the three 0.8.0 members:

.. code-block:: python

   from pygarble import EnsembleDetector

   current = EnsembleDetector()
   former_members = EnsembleDetector(profile="legacy")
   assert current.predict("qwerty") is True
   assert [s.name for s in former_members.strategies] == [
       "MARKOV_CHAIN", "LOG_LIKELIHOOD_RATIO", "WORD_ANOMALY"
   ]

``legacy`` restores the 0.8.0 membership, not the 0.8.0 output: the shared
tokeniser and the correctness fixes apply to it too.

Weighted voting with three weights on the default set now raises
``ValueError``, because the default set has six members. The message gives both
lengths. Select the legacy profile to keep three weights:

.. code-block:: python

   from pygarble import EnsembleDetector

   detector = EnsembleDetector(
       profile="legacy", voting="weighted", weights=[2.0, 1.0, 1.0]
   )
   assert len(detector.weights) == 3

Long tokens are not garbled by length alone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In 0.8.0 every strategy scored text with a single token over 1,000 characters
as 1.0 and garbled. That rule is now opt-in: pass ``max_string_length=1000`` to
classify long non-URL tokens as garbled again. To reject oversized input with
``ValueError`` instead, set ``max_input_length``.

.. code-block:: python

   from pygarble import GarbleDetector, Strategy

   long_token = "abc" * 700
   default = GarbleDetector(Strategy.SYMBOL_RATIO, threshold=1.0)
   old_rule = GarbleDetector(
       Strategy.SYMBOL_RATIO, threshold=1.0, max_string_length=1000
   )
   assert default.predict(long_token) is False
   assert old_rule.predict(long_token) is True

Empty input and ``threshold=0.0``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Empty or wholly inapplicable input predicts ``False``, and ``analyze()``
reports ``insufficient_evidence``. ``applicable("")`` and ``applicable("!!!")``
return ``False``. ``threshold=0.0`` therefore no longer flags every non-empty
text.

Exceptions and newly rejected values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check any ``except`` clause around detector construction:

.. list-table::
   :header-rows: 1

   * - Input
     - 0.8.0
     - 0.11.0
   * - Wrongly typed ``threshold``, ``threads``, ``threshold_per_char`` or weight
     - ``TypeError``
     - ``ValueError``
   * - Huge integer weight such as ``10**400``
     - ``OverflowError``
     - ``ValueError``
   * - Unknown strategy name
     - ``AttributeError``
     - ``ValueError``
   * - ``None`` or a number as the strategy
     - ``AttributeError``
     - ``TypeError``
   * - ``EnsembleDetector(strategies=[None])``
     - ``AttributeError``
     - ``ValueError`` naming the bad member
   * - Invalid custom regex for ``pattern_matching``
     - ``re.error``
     - ``ValueError`` chained from ``re.error``
   * - A bare string where a list of names belongs
     - varies
     - an error that is both ``TypeError`` and ``ValueError``

Some values that 0.8.0 accepted now raise. ``threshold=True``,
``threads=2.5``, NaN weights and a non-bool ``override_defaults`` raise
``ValueError``. So does a huge integer such as ``10**400`` for any numeric
option: in 0.8.0 ``threads``, ``timeout_per_text``, ``max_string_length`` and
``min_length`` accepted it, as did settings 0.8.0 ignored, such as ``n``. ``applicable(None)`` and a batch with a non-string entry, such
as ``predict([None])``, raise ``TypeError``; batches are validated before any
work starts. Worker errors and timeouts propagate. ``timeout_per_text`` bounds
the wait for threaded results; it is not a hard execution deadline.

Future warnings
~~~~~~~~~~~~~~~

Two settings that 0.8.0 accepted silently now emit ``FutureWarning`` at your
call site and will become errors in a future release:

* Unknown strategy settings. Check the accepted names in :doc:`strategies`.
* ``weights`` with a voting mode other than ``weighted``, where they are
  ignored.

Test suites run with ``-W error`` or ``filterwarnings = error`` fail on these.
Remove the setting, or filter ``FutureWarning`` from ``pygarble`` while you
migrate. ``EnsembleDetector`` forwards shared keyword arguments only to members
that accept them, with one warning for a key that no selected member accepts.
Use ``strategy_kwargs`` for per-member settings, including a strategy's own
``threshold``, which is independent of the detector's decision threshold.

More strategies
~~~~~~~~~~~~~~~

``Strategy`` and ``STRATEGY_MAP`` have 32 entries instead of 26. Code that
iterates either to build "all strategies" also gets ``CONTROL_CHARACTERS``,
``LOCAL_ANOMALY``, ``CROSS_PARSING``, ``PRIMED_COMPRESSION``, ``NGRAM_RANK``
and ``PERMUTATION_TEST``. ``STRATEGY_MAP`` is still a plain ``dict``, and
detectors use its entries as in 0.8.0.

Deprecated import paths
~~~~~~~~~~~~~~~~~~~~~~~

These 0.8.0 imports still work but emit a ``DeprecationWarning`` naming the
canonical home. They will be removed in a future release.

.. list-table::
   :header-rows: 1

   * - 0.8.0 import
     - Canonical import
   * - ``from pygarble.core import BaseStrategy`` and the 26 strategy classes
     - ``from pygarble.gibberish.strategies import ...``
   * - ``BIGRAM_LOG_PROBS`` and ``DEFAULT_LOG_PROB`` from
       ``pygarble.strategies.markov_chain``, ``word_anomaly`` or
       ``log_likelihood_ratio``
     - ``from pygarble.data import BIGRAM_LOG_PROBS, DEFAULT_LOG_PROB``
   * - ``from pygarble.strategies.zipf_conformity import FunctionWordDensityStrategy``
     - ``from pygarble.gibberish.strategies import FunctionWordDensityStrategy``

``pygarble.core`` no longer re-exports incidental names that 0.8.0 exposed
through its own imports, such as the ``typing`` helpers ``Callable``,
``Dict``, ``Optional``, ``Type`` and ``Union``. In 0.11.0 these names, and
the ``pygarble.core.concurrent`` and ``pygarble.strategies.base.unicodedata``
module attributes, still resolve for compatibility; the typing names emit the
same ``DeprecationWarning`` as the other moved names. Import them from the
standard library.
``from pygarble import GarbleDetector, EnsembleDetector, Strategy`` works
without warnings.

Pickles
~~~~~~~

``GarbleDetector`` and ``EnsembleDetector`` objects pickled by 0.8.0 load and
predict in 0.11.0; a 0.8.0 default ensemble loads as the ``legacy`` profile.
They then score with 0.11.0 behaviour. Pickles created by 0.11.0 use the new
module paths and are not guaranteed to load in 0.8.0.

Scores and settings
~~~~~~~~~~~~~~~~~~~

* ``score`` is a new alias of ``predict_proba``; neither is a calibrated
  probability.
* ``WORD_LOOKUP``'s ``unknown_threshold`` now affects the score. Its default 0.5
  keeps the 0.8.0 mapping; other values change results.
* Calling a strategy's ``predict`` or ``predict_proba`` directly scores text the
  strategy deems not applicable as 0.0.
* Invalid numeric settings, including nonfinite weights and huge integers,
  raise ``ValueError``.
* Majority voting uses a strict majority of applicable decisions; its reported
  score is their mean and need not cross the threshold with the same result.
* Meaningful Hindi and other non-English text scoring as gibberish remains
  expected.

Module layout
~~~~~~~~~~~~~

0.11.0 adds two focused modules: ``pygarble.gibberish`` for gibberish
detection and ``pygarble.screening`` for secrets, PII and profanity (removed
after 0.11). Top-level imports and old module paths point to the same
implementations, so classes, enums and caches are shared and mixing old and
new imports is supported. See
:doc:`architecture` for the complete layout.

.. code-block:: python

   from pygarble import EnsembleDetector as ExistingDetector
   from pygarble.gibberish import EnsembleDetector

   assert ExistingDetector is EnsembleDetector

Command line and optional dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

0.8.0 had no command line. 0.11.0 adds two:

* ``pygarble`` (also ``python -m pygarble``) reads one text per line:
  ``check``, ``score``, ``analyze`` and ``calibrate``, plus ``scan`` and
  ``redact`` (removed after 0.11). See :doc:`cli`.
* ``pygarble-screen`` (also ``python -m pygarble.screening``) reads whole
  documents for screening (removed after 0.11).

The base install remains dependency-free. 0.11.0 also offers the extras
``phones``, ``stdnum``, ``secrets`` and ``screening`` for optional screening
backends (removed after 0.11). The JSON data tables under ``pygarble/data/`` ship in the
repository and source distribution only, not the wheel, and the detector does
not read them at runtime.

What is new
~~~~~~~~~~~

* Screening for secrets, PII and profanity with redaction: ``pygarble.scan``,
  ``pygarble.redact``, ``pygarble.Scanner`` and ``pygarble.screening``
  (removed after 0.11).
* Profiles (``english``, ``english_extended``, ``legacy``, ``corruption``,
  ``spoofing``, ``llm_output``, ``english_fusion``), ``analyze()`` with spans,
  allowlists, ``strategy_kwargs`` and ``max_input_length``: :doc:`api` and
  :doc:`strategy-guide`.
* Fisher voting and four English-reference strategies: :doc:`strategy-guide`.
* Threshold calibration from labeled samples: :doc:`calibration`.
* The command lines: :doc:`cli` (``pygarble-screen`` removed after 0.11).
