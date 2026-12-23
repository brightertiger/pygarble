Choosing strategies
===================

Start here
----------

* **English text:** ``EnsembleDetector()``. For informal text and
  answers of more than a few letters, try
  ``EnsembleDetector(profile="english_fusion")``.
* **Many languages, no dependencies:** ``GarbleDetector(Strategy.NGRAM_CLASSIFIER)``.
* **Many languages, most accurate:** ``GarbleDetector(Strategy.NEURAL)`` after
  ``pip install "pygarble[neural]"``.

The rest of this page is for tuning: what the measurements support, how to
learn weights from your own labelled sample, and the details of each learned
strategy.

Details
-------

``EnsembleDetector()`` selects the default English profile. It combines three English
language heuristics with mojibake, keyboard adjacency, and control-character
checks. Meaningful Hindi may be flagged; this is expected behavior.

The ``english_extended`` profile adds localized anomalies, repetition, and pattern
matching. Measure its false positives before using it for automatic rejection.
Use ``corruption`` for encoding/control artifacts without English plausibility
scoring. ``spoofing`` is a Unicode script/confusable heuristic, not a full phishing
or Unicode security implementation. Profile membership is listed in :doc:`strategies`.

What the preprint tells us about strategy choice
------------------------------------------------

The preprint in :doc:`benchmarks` runs two profiles at their defaults on two
English datasets: Survey Junk, which holds only junk survey answers, and
Tweets vs. Random Strings. It supports three choices. The figures below were
measured again on the current code, except in the last point, whose study used
pygarble 0.12.

* **Survey and form free text: use** ``english_fusion``. It captured 86.5% of
  the survey junk, against 84.8% for the default profile, and flagged 2.3% of
  tweets against 25.2%. It is weaker on very short mash: it caught 54% of mash
  of 3 to 5 letters, the default 62%. Add a minimum-length rule if one- and
  two-character answers count as junk.
* **Social-media text: do not use the default profile as shipped.** The
  default ``english`` profile flagged 25.2% of tweets. Its ``mojibake`` and
  ``control_characters`` members target encoding damage, and about a quarter
  of the tweets carry mojibake that the dataset labels clean. Keep them when
  encoding damage counts as junk for you. Without
  the two encoding checks the profile flags 10.5% of tweets, nearly all of
  them through its ``markov_chain`` member.
* **With a labelled sample, learn a weight per strategy.** The
  preprint's tuning study learned a weight for each of the 32 strategies and
  a threshold under ``weighted`` voting from a 20 percent labelled sample
  (about 2,700 rows),
  in about 17 seconds of Optuna search. On the held-out 80 percent it
  flagged 4.9% of tweets against 6.9% for ``english_fusion``, at about
  the same survey-junk capture but lower random-string recall (97.6%
  against 99.1%), averaged over five samples. It gave the encoding-damage
  checks little or no weight. The weights fit these
  datasets, so learn your own; :doc:`benchmarks` has the full results.

.. code-block:: python

   from pygarble import EnsembleDetector

   # Learned on the preprint's primary tuning sample (seed 20261011).
   weights = {
       "local_anomaly": 0.05,
       "entropy_based": 1.0,
       "vowel_ratio": 0.05,
       "keyboard_pattern": 0.35,
       "markov_chain": 0.8,
       "ngram_frequency": 0.65,
       "word_lookup": 1.0,
       "symbol_ratio": 0.85,
       "repetition": 0.3,
       "hex_string": 0.85,
       "pronounceability": 0.65,
       "unicode_script": 0.45,
       "bigram_probability": 0.55,
       "letter_position": 0.25,
       "consonant_sequence": 0.5,
       "vowel_pattern": 0.65,
       "letter_frequency": 0.75,
       "rare_trigram": 0.7,
       "function_word_density": 0.45,
       "affix_detection": 0.15,
       "zipf_conformity": 0.25,
       "word_collocation": 0.05,
       "log_likelihood_ratio": 0.9,
       "word_anomaly": 1.0,
       "keyboard_adjacency": 0.6,
       "cross_parsing": 0.6,
       "primed_compression": 0.95,
       "ngram_rank": 0.05,
       "permutation_test": 0.25,
   }
   tuned = EnsembleDetector(
       strategies=list(weights),
       weights=list(weights.values()),
       voting="weighted",
       threshold=0.16,
   )
   assert tuned.predict("asdfghjkl qwpoeiru")
   assert not tuned.predict("Thanks for the quick reply, see you on Monday!")

When wrongly flagging real text costs much more than missing junk, the
preprint found a character Markov baseline with a far lower false-positive
rate. Otherwise, measure a threshold on labelled rows of your own data with
:doc:`calibration`. The datasets are English and short; results on long
documents and other languages are not measured.

How word evidence is added up
-----------------------------

Most strategies judge words, and they share one evidence layer, so the same
text gets the same treatment from each of them:

1. **One canonical text.** Invisible characters are dropped, compatibility
   characters and curly apostrophes are replaced by plain ones, and accents
   are composed. Spans still point into your original string.
2. **Pieces with a weight.** The text is cut into words. A known word weighs
   nothing. A word one edit from a known word, a capitalised word (likely a
   name), a short acronym and a hashtag weigh less than an unknown word.
   URLs, e-mail addresses, paths, UUIDs, JWTs, hex and base64 are recognised
   by their shape and left out, as are allowlisted words. Their content is
   not judged, so mash dressed as an address or a path
   (``sdkfjhskdjfh.com``) passes, and so does a long random string of mixed
   case and digits, which looks like base64.
3. **One question.** The strategy's own rule says how odd each piece is.
4. **One sum.** The score is ``M / (M + 0.52 + 0.0085 * letters)``, where
   ``M`` is the evidence in letters. A long unknown word outweighs a short
   one, one odd word does not flag a page, and in text over 600 letters the
   strongest 600-letter window decides.

Small edits therefore move most scores a little instead of switching them
between extremes. Two limits remain. An edit that completes or breaks the shape
of an identifier still switches a string in or out. And an unknown lowercase
word counts more than a capitalised one, so names written in lower case and
rare words are flagged when the dictionary lacks them. A strategy's
options still set its own rule for one word; they no longer set the share of
the text that must be bad, except ``word_lookup``'s ``unknown_threshold``.

Lexical and statistical strategies
----------------------------------

* ``word_lookup`` folds diacritics (and transliterates ø æ œ ß ẞ ł đ þ ı;
  ð stays unfolded because it leads mojibake emoji) and checks Latin-letter words of at least
  two letters against the embedded dictionary. The score reaches 0.5 when
  unknown words hold a little more than ``unknown_threshold`` (default 0.5)
  of the letters. No eligible tokens yields zero,
  which is not evidence of linguistic understanding. Word lookup is not a
  member of the ``english``, ``english_extended`` or ``legacy`` profiles; it
  is a member of the opt-in ``english_fusion`` profile described below.
* ``markov_chain`` measures English character-transition likelihood over
  novel tokens. Dictionary-supported and recognized structured tokens do
  not contribute novelty evidence. Unlikely transitions increase the score.
* ``log_likelihood_ratio`` compares English bigram likelihood with a uniform
  reference. Its sigmoid maps that statistic to a heuristic score, not a
  calibrated probability. Text made only
  of known words is never flagged on character statistics, so the
  ``skip_known_words`` option is accepted but has no effect.
* ``word_anomaly`` judges each unfamiliar word on its own, so one mashed word
  in a sentence still registers.
* ``entropy_based`` combines character entropy and bigram improbability.

Scores are strategy-specific evidence. Named English ensembles use ``any``
voting across applicable strategies, except ``english_fusion``, which uses
``fisher``; an inapplicable strategy does not vote.
When all strategies are inapplicable, ``analyze()`` reports
``insufficient_evidence`` and an unflagged decision. That differs from a
positive assertion that the text is meaningful. See :doc:`api` for other
voting policies and score semantics, and :doc:`calibration` for threshold
selection on your own labelled data.

English-reference window strategies
-----------------------------------

Four strategies compare text with frequent English instead of applying
hand-written rules. They read only the lowercase ASCII words, so numbers,
URLs, versions and allowlisted words are left out. ``cross_parsing`` is a
member of the opt-in ``english_fusion`` profile; the other three are not
members of any named profile.

* ``cross_parsing`` counts how many pieces are needed to spell the text from
  a reference built from common English words. English reuses long pieces;
  invented or mashed text breaks into many short ones.
* ``primed_compression`` compresses the text with the same English words as
  a preset dictionary. English compresses well against it; invented text
  does not. Compressed sizes come from the platform's zlib, so scores can
  differ slightly between zlib builds (for example zlib-ng).
* ``ngram_rank`` ranks the text's one- to three-letter sequences by
  frequency and measures how far those ranks are from English.
* ``permutation_test`` asks how much more English-like the letter order is
  than shuffles of the same letters. It detects text whose letter order
  carries no English structure, such as keyboard mash or random letters.
  Pronounceable invented words already have English-like letter order, so
  it often misses them at any length, not only in short text; it is the
  weakest of the four on such text.

Each statistic is measured against synthetic English of the same length,
and a score of 0.5 sits beyond the 99th percentile of that English. They are
English-reference methods, so meaningful text in other languages written in
Latin letters can be flagged. In spot checks, some ordinary French, German and
Spanish sentences scored above 0.5 on ``cross_parsing`` and
``primed_compression`` while others did not, and romanised Hindi and
Indonesian crossed 0.5 more often. Text in other scripts has no ASCII letters
and is not scored (it reports ``insufficient_evidence``). They need at least
4 letters (``min_length``) and become more reliable as text gets longer; text
beyond 127 characters is split into windows and the median window decides, so
one odd passage in a long document does not flag it. They read known words
too, because word order is their evidence, but the score is scaled down when
the text is very short or nearly all of its words are known.

Fisher voting and the english_fusion profile
--------------------------------------------

``voting="fisher"`` treats each applicable member's score as a test
statistic. A table shipped with the package records what that strategy
scores on synthetic English (word salads drawn by word frequency, with
target lengths from 8 to 480 characters; a text stops before the word that
would pass its target and always has at least one word, so some are shorter
than 8 characters), and the member's p-value is the smallest tail
probability, from 0.5 down to 0.001, whose threshold the score strictly
exceeds. Fisher's method combines the p-values, and ``fisher_alpha`` (default
0.001) places the combined p-value that scores exactly 0.5. Fisher voting is opt-in and works with any
profile or strategy list.

The ``english_fusion`` profile uses it over three views of the same question:
unknown words (``word_lookup``), character transitions
(``log_likelihood_ratio``) and reuse of English phrases (``cross_parsing``).
A member's p-value never goes below 0.001, so when several members apply, one
member cannot flag a text on its own at the default ``fisher_alpha``: one
member at 0.001 combines with two quiet members (p-value 1) to about 0.032,
and with one quiet member to about 0.0079. At least two members must exceed
their null thresholds, for example two at 0.001 with the third quiet (about
0.00011), or one at 0.001 with one at 0.01 (about 0.00079). A single member
flags on its own only when it is the only applicable member.

This is a heuristic, not a test with a guaranteed error rate. The members are
correlated, which Fisher's method does not account for, and synthetic word
salads are not real English, so the real false-positive rate at a given
``fisher_alpha`` can be higher or lower. All three members are
English-reference methods. The profile can flag meaningful text in other
languages written in Latin letters: in spot checks some French, German and
Spanish sentences were flagged and others were not, and an Indonesian sentence
was flagged. It gives no signal on other scripts. ``word_lookup`` applies to
any non-empty text and scores 0 when there are no Latin-letter words, while
the other two members do not apply, so Russian or Chinese text reads as clean;
that is not evidence that the text is meaningful. Measure the profile on your
own data before relying on it.

.. code-block:: python

   from pygarble.gibberish import EnsembleDetector

   fusion = EnsembleDetector(profile="english_fusion")
   assert fusion.predict("Please send the signed contract by Friday.") is False
   assert fusion.predict("asdkfj qwpoeiru zxmcnv lkjasdf poiuqwer") is True

   strict = EnsembleDetector(profile="english_fusion", fisher_alpha=0.0001)

Control characters: new in 0.11.0
---------------------------------

``Strategy.CONTROL_CHARACTERS`` examines raw Unicode characters before English
normalization. It detects unexpected control characters, U+FFFD replacement
characters, lone surrogates, and combining-mark runs exceeding a configurable
limit. Ordinary tabs, line breaks, accents, and emoji joiners are not themselves
flagged. This strategy belongs to ``english``, ``english_extended``,
``corruption``, and ``llm_output``.

.. code-block:: python

   from pygarble.gibberish import GarbleDetector, Strategy

   detector = GarbleDetector(
       Strategy.CONTROL_CHARACTERS,
       strategy_kwargs={"max_combining_run": 8},
   )
   assert detector.predict("hello\x00world") is True
   assert detector.predict("hello\nworld") is False
   assert detector.predict("hello\ufffdworld") is True

``max_combining_run`` defaults to 8 and must be a positive integer. A detected
artifact scores 0.9; otherwise the score is 0.0. A detector threshold above 0.9
therefore suppresses these detections. These are fixed heuristic scores.

Damage by amount
~~~~~~~~~~~~~~~~

``control_characters`` and ``mojibake`` take ``by_amount`` (default ``False``).
With ``True`` the score grows with the square of the number of damaged
characters in the worst 600-letter stretch, so one stray character in a sentence is
noise and several decide. The ``english`` and ``english_extended`` profiles
set it; ``corruption`` and ``llm_output`` flag on the first damaged character.

.. code-block:: python

   from pygarble.gibberish import EnsembleDetector

   text = "Please read the report\x00 before the meeting."
   result = EnsembleDetector().analyze(text)
   assert result.garbled is False
   assert [text[s.start:s.end] for s in result.damage] == ["\x00"]
   assert EnsembleDetector(profile="corruption").predict(text) is True

Localized anomalies: new in 0.11.0
----------------------------------

``Strategy.LOCAL_ANOMALY`` finds severely unlikely words in otherwise readable
English. It uses the bundled English dictionary and shared bigram likelihood,
with a stricter bar than ``word_anomaly``. It belongs to
``english_extended`` and ``llm_output`` and can also be selected independently.

.. code-block:: python

   from pygarble.gibberish import GarbleDetector, Strategy

   detector = GarbleDetector(
       Strategy.LOCAL_ANOMALY,
       strategy_kwargs={
           "min_word_length": 4,
           "word_log_prob_threshold": -5.5,
       },
   )
   text = "Please review qxzjkwpvm before delivery."
   result = detector.analyze(text)
   assert result.garbled is True
   assert any(text[s.start:s.end] == "qxzjkwpvm" for s in result.spans)

The example shows the defaults. ``min_word_length`` is the shortest word
judged. ``word_log_prob_threshold`` must be finite and negative; a more
negative value requires a lower likelihood. ``window_words`` is accepted for
compatibility and has no effect: the shared layer weighs every bad word.

Dictionary words, allowlisted terms and identifiers are not candidates.
This is not a grammaticality or semantic-coherence check, and rare English words
can still produce false positives.

Keyboard paths and repetition
-----------------------------

Keyboard adjacency supports QWERTY, AZERTY, and QWERTZ with digit-row neighbors.
It checks straight rows and substantially covered adjacent-key paths. A walk
from one digit to another does not count, so IDs such as ``IMG20231204`` stay
clean. It does not detect every possible keyboard walk. Repetition detects
character, word, and bounded phrase repetition of units that contain a letter.
Short digit repeats (``Scores: 1, 1, 1, 2``), MAC addresses, timecodes and
IPv6-like groups are not repetition, and neither is a held letter in an
English word (``sooooo``). A digit-only unit counts again from ten repeats
with a separator (``0 0 0 ...``) or twenty without (``1111...``). Other
intentional repetition can still be flagged.

.. code-block:: python

   from pygarble.gibberish import GarbleDetector, Strategy

   keyboard = GarbleDetector(
       Strategy.KEYBOARD_ADJACENCY, keyboard_layout="azerty"
   )
   assert keyboard.predict("azerty") is True

   repetition = GarbleDetector(Strategy.REPETITION)
   assert repetition.predict("hello " * 10) is True

LLM output: new in 0.11.0
-------------------------

The ``llm_output`` profile is a cheap deterministic pre-check for degenerate
model output, not a hallucination detector. It combines repetition, control
characters, mojibake and local anomaly, so it catches repetition loops,
encoding damage from bad decoding, stray control characters and dense token
salad. It deliberately leaves out the Markov and word-anomaly members, so code,
identifiers, product names and technical prose stay quiet. Use it as a guard
that retries or rejects a response before it reaches a user.

It is not a general gibberish check: it flags about 35% of the survey junk in
:doc:`benchmarks`, where the default profile flags 85%.

.. code-block:: python

   from pygarble.gibberish import EnsembleDetector

   guard = EnsembleDetector(profile="llm_output")
   assert guard.predict("and so on and so on and so on and so on") is True
   assert guard.predict("The answer is CafÃ© au lait.") is True
   assert guard.predict('def parse(row): return row.split(",")') is False

   response = "Restart the service, then confirm the new log file appears."
   if guard.predict(response):
       raise RuntimeError("degenerate response; retry the request")

Tune on your own data
---------------------

All 35 strategies are individually available. Check both valid English inputs
and expected corruption, including domain terms, identifiers, and short strings.
Scores are not calibrated probabilities, and no strategy guarantees zero false
positives. See :doc:`api` for voting and abstention, and :doc:`migration` for changes
from the previous default. The earlier conditional-trigram experiment is retained in Git history;
no additional trigram model is shipped.

N-gram classifier strategy
--------------------------

``Strategy.NGRAM_CLASSIFIER`` (``"ngram_classifier"``) is a linear
classifier over hashed character 1- to 5-grams, trained in the NB-SVM style.
It is multilingual, trained on the same 24 core languages as the neural
strategy below, and needs no dependencies: scoring is pure standard library,
and its weight table ships inside the package. It is in no profile and not
in the golden corpus; use it on its own, as a member of
``EnsembleDetector(strategies=[...])``, or with
``--strategy ngram_classifier`` on the command line. ``voting="fisher"`` does
not accept it, because it has no null-score table.

The classifier reads the canonical text without its identifiers (URLs, UUIDs,
hashes), unless there is nothing else. Very short text stays unsteady: about
one small edit in eight flips the verdict on a text of 1 to 10 characters,
because one character is much of the evidence there. Only retraining the
table on edited short texts would settle that.

The text is normalised (NFKC, lower case, digits to ``0``,
whitespace collapsed), and only its first 2,000 characters are read. Each n-gram of the
space-padded text is hashed (CRC-32) as its UTF-8 bytes, with lone
surrogates encoded as they are (``surrogatepass``, as in training), so text
decoded with ``surrogateescape`` is scored rather than rejected. The score is
the classifier's calibrated probability of gibberish. The ``model`` setting (or
``--model DIR``) loads another table from a directory holding
``ngram_classifier.bin`` and ``ngram_classifier.json``; the table is read
once per process, on first use.

The shipped table (linear v3) has 4,194,304 buckets of one signed byte each:
4.2 MB on disk, about 2.4 MB compressed in the wheel. It was fitted on 24.9
million clean rows (19.9 million sampled from a corpus of 83 million: Leipzig
Corpora web, Wikipedia and mixed collections, Wikipedia, FineWeb and
FineWeb-2; 2.5 million from the neural strategy's clean text; 2.5 million
frequent standalone tokens) and 24.9 million gibberish rows (generated per
script and language, plus real OCR, malware-domain and vandalism sources).
The training code is under ``training/`` in the repository.

Cost, measured on one thread of an Apple M2 (CPython
3.12): about 56 ms per 1,000 texts of about 30 characters (``markov_chain``: 27 ms on the same
texts) and 348 ms per 1,000 texts of about 200 characters
(``markov_chain``: 145 ms). A process that has loaded the table is about 54
MB resident; after scoring 20,000 varied texts it is about 86 MB.

Validation (the 20,000-row set shared with the neural strategy): precision
0.975, recall 0.962, F1 0.969, false-positive rate 0.024 (neural: F1 0.986,
FPR 0.013). These rows also chose the regularisation strength and fitted the
calibration, so these figures are optimistic; the held-out news text and the
benchmark below are the out-of-sample numbers. On Leipzig news text never
used in training (5,000 rows per language), the false-positive rate is at
most 0.034 (Chinese; Japanese 0.013) and 0.0022 on average over the 23 core
languages that have held-out news (Thai has none).

On the two public datasets of :doc:`benchmarks` (table under the neural
strategy below; same decision rule), it captures 0.929 of
Survey Junk and reaches precision 0.982, recall 0.978 and FPR 0.012 on the
English Tweets vs. Random Strings rows. Generated, augmented and standalone
training rows equal to a benchmark text were redrawn, so no training row
equals a row of either dataset. On that dataset's other languages,
precision / recall / FPR are 0.996 / 0.962 / 0.003 in German, 0.992 / 0.947
/ 0.005 in Spanish, 0.956 / 0.968 / 0.036 in French, 0.998 / 0.808 / 0.001
in Hindi, 0.921 / 0.927 / 0.058 in Chinese and 0.903 / 0.923 / 0.076 in
Arabic.

Known limits: it lowercases, so a run of all-capital acronyms can be flagged
(``NASA ESA JAXA ISRO CNSA`` scores 0.56); it is weaker than the neural
strategy on Chinese and Arabic (FPR 6 and 8 percent above) and on Hindi
recall (0.81); short single tokens are its weakest clean input (13 percent
of frequent standalone tokens are flagged, and the lone word ``a`` scores
0.69); one character or syllable repeated (``aaaaaaaaaaaa``,
``啊啊啊啊啊啊``) scores low, which the ``repetition`` strategy covers; on
real garbled PDF and OCR text held out of training, precision is 0.98 and
recall 0.62; a lone UUID or hash is treated as clean.

Subword classifier strategy
---------------------------

``Strategy.SUBWORD_CLASSIFIER`` (``"subword_classifier"``) is a linear
classifier over the pieces of a pretrained multilingual subword tokenizer.
It is experimental and not recommended over ``ngram_classifier`` today. Its
features are the distinct pieces,
hashed pairs of adjacent pieces, and two binned shape measures (pieces per
character and the share of one-character pieces). It needs only the
tokenizers package: ``python -m pip install 'pygarble[multilingual]'``;
without it, constructing the strategy raises
``ImportError`` naming the extra. It is in no profile, and
``voting="fisher"`` does not accept it.

No default model is bundled: the strategy works with a model directory you
supply, and the default ``model`` raises an error saying the model is not
bundled.

Only the first 2,000 characters are read; lone surrogates are replaced with
U+FFFD before tokenizing, because the tokenizer does not accept them. The
``model`` setting (or ``--model DIR``) loads a model from a directory
holding ``tokenizer.json``, ``subword_classifier.bin`` and
``subword_classifier.json``; it is read once per process, on first use.

A trained candidate exists and measured below ``ngram_classifier``, which is
why it is not bundled. It uses the XLM-R vocabulary pruned to 50,000 pieces,
all three feature blocks and ``pair_bits`` 18, and was fitted on a 7.5
percent sample of a 105-million-row corpus because the run was time-boxed.
Against ``ngram_classifier``:

.. list-table:: Trained subword candidate against ``ngram_classifier``
   :header-rows: 1

   * - Measure
     - ``subword_classifier``
     - ``ngram_classifier``
   * - Validation F1
     - 0.923
     - 0.969
   * - Hand-written expectations (of 297)
     - 271
     - 288
   * - Survey Junk capture
     - 0.907
     - 0.929
   * - English tweets precision / recall / FPR
     - 0.843 / 0.976 / 0.121
     - 0.983 / 0.978 / 0.011
   * - Arabic FPR
     - 0.176
     - 0.076
   * - Chinese FPR
     - 0.023
     - 0.058

Its one clear win is the Chinese false-positive rate. Cost: 0.07 ms per
text, 87 MB resident memory, 0.36 MB of weights plus a 3.6 MB tokenizer file
(0.9 MB compressed).

Optional neural strategy
------------------------

``Strategy.NEURAL`` (``"neural"``) scores text with a small multilingual
transformer classifier run by ONNX Runtime. It was trained with 24 core
languages (English, Spanish, French, German, Portuguese, Italian, Dutch,
Russian, Ukrainian, Polish, Turkish, Arabic, Persian, Hebrew, Hindi, Bengali,
Tamil, Urdu, Chinese, Japanese, Korean, Thai, Vietnamese and Indonesian),
plus romanised South Asian languages such as Hinglish and pinyin, and a long
tail of 90 more languages as clean text only. The statistical strategies and
the profiles remain English. It is in no profile. Use it on its own
(``GarbleDetector(Strategy.NEURAL)``), as a member of
``EnsembleDetector(strategies=[...])``, or with ``--strategy neural`` on the
command line. ``voting="fisher"`` does not accept it, because it has no
null-score table.

Install it with ``python -m pip install 'pygarble[neural]'``, which adds
onnxruntime, tokenizers, huggingface_hub and numpy. ``import pygarble`` and
the other strategies load none of them. Without
the extra, constructing the strategy raises ``ImportError`` naming it.

The default model, ``minilm`` (version 1.0.0, pinned to one Hub revision), is
downloaded from the Hugging Face Hub repository
``brightertiger/pygarble-minilm`` on the first scoring call, about 108 MB
(``model.onnx`` 93.8 MB, ``tokenizer.json`` 14.6 MB), and
kept in the Hugging Face cache (``HF_HOME``, or the ``cache_dir`` setting).
Later runs read the cache without network access. Settings: ``model`` (a
registered name or a bundle directory), ``cache_dir`` and ``threads`` (ONNX
Runtime threads, default 1).

For offline machines and container images, fetch the bundle once with
``pygarble.gibberish.neural.download(model="minilm", cache_dir=None)``, which
returns the bundle directory, copy that directory where it is needed, and
pass it as ``model``:

.. code-block:: console

   $ python -c "from pygarble.gibberish.neural import download; print(download())"
   $ cp -r <printed directory> /opt/models/pygarble-minilm
   $ python -c "from pygarble import GarbleDetector, Strategy; d = GarbleDetector(Strategy.NEURAL, model='/opt/models/pygarble-minilm'); print(d.predict('asdkjh qwpoeiru'))"
   $ pygarble check --strategy neural --model /opt/models/pygarble-minilm -t "asdkjh qwpoeiru"

A populated cache with ``HF_HUB_OFFLINE=1`` also works.

The score is the model's probability of the gibberish class. Text longer
than one model window (126 pieces) is scored as the mean of three windows at
its start, middle and end; only the first 20,000 characters are read. Lone
surrogates (from ``surrogateescape`` decoding) are replaced with U+FFFD
before tokenizing, because the tokenizer does not accept them.

Speed: about 1.6 ms per short text on one thread of an Apple M2, and a median
of 5.9 ms per text on the training validation rows on one thread of a server
CPU. For scale, the ``english`` profile takes about 0.07 ms per text. A text
that needs three windows takes about three times as long.

On the two public datasets of :doc:`benchmarks`, with the same default
decision, measured through the package and scored once. No row of either
dataset was read in training, model selection, calibration or thresholds,
and the 477 training rows from real sources whose text matched a benchmark
row were dropped. Generated gibberish was not filtered in the recorded
training run, and 182 of the 3,513 short Survey Junk rows (such as
``asfg``) coincide with generator output by chance; capture is 0.939 on all
rows and 0.942 without them.

.. list-table:: Survey Junk capture rate and Tweets vs. Random Strings (English rows)
   :header-rows: 1

   * - Method
     - Survey Junk capture
     - Precision
     - Recall
     - FPR
   * - ``english``
     - 0.849
     - 0.719
     - 0.972
     - 0.254
   * - ``english_fusion``
     - 0.860
     - 0.975
     - 0.985
     - 0.017
   * - ``ngram_classifier``
     - 0.929
     - 0.982
     - 0.978
     - 0.012
   * - ``neural``
     - 0.939
     - 0.992
     - 0.991
     - 0.006

The Tweets vs. Random Strings dataset has six more languages that the
preprint does not use. There ``neural`` reaches precision / recall / FPR of
0.996 / 0.994 / 0.003 in German, 0.998 / 0.993 / 0.001 in Spanish, 0.983 /
0.994 / 0.014 in French, 1.000 / 0.989 / 0.000 in Hindi, 0.990 / 1.000 /
0.008 in Chinese and 0.973 / 0.992 / 0.021 in Arabic. The English profiles
are not meant for these languages; ``english`` flags over 90 percent of the
clean Arabic, Hindi and Chinese rows.

Known limits: very short tokens can go either way (``idk``, ``nope`` and
``soooo`` score just above 0.5); a lone UUID, hex digest or base64 blob is
treated as clean; readable text with a few mojibake sequences is clean (the
``mojibake`` strategy covers that). Scores near the threshold can differ
slightly across CPU architectures because the model is int8-quantised, so
the strategy is not part of the golden corpus.
