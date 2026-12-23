# Changelog

All notable changes to pygarble are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Breaking

- Scores and verdicts change for most strategies and for every profile except
  `corruption` and `spoofing`. Tune your thresholds again. Names, signatures,
  options and old pickles keep working. The strategies that judge words now
  share one evidence layer, so an invisible character no longer moves
  a score, and an added digit or a flipped case no longer takes a word out of
  judgement.
- Unknown lowercase words count more than before, and more than capitalised
  ones, which are often names. The larger dictionary offsets this for names: in
  our tests lowercase names in a sentence went from 23% flagged to 7.5%, and
  rare lowercase words on their own from 1.1% to 3.3%. Use `allowlist` for
  known terms.
- The dictionary is new: about 180,000 words instead of 49,534, from the English
  Speller Database (size 70, American and British) and the 2024 GloVe
  vocabulary. It adds inflected forms, names and recent words. Some web slang,
  misspellings and abbreviations are no longer known. The letter tables and
  calibration now come from the Leipzig Corpora Collection. Starting up
  costs more: from import to the first verdict takes about 205 ms (was 30), of
  which the first check is 130 ms, and the process peaks at 70 MB (was 29).
- The default profile catches less short mash on its own: 61% to 51% of
  strings of 3 letters, 81% to 73% of 4 and 86% to 82% of 5. For 3 to 5 letters
  inside a sentence it is 62% to 48%. Longer mash is caught more often: 6 letters
  on their own 90% to 95%, and 6 to 14 inside a sentence 90% to 98%.
- The default profile flags more technical prose: 2.6% to 4.0% of sentences
  from manual pages.
- `llm_output` catches more junk than 0.12 (28% to 35% of our survey junk), but
  2 to 3 points less than it would with the old letter tables.
- Short lines of code made of abbreviations, such as
  `import numpy as np; arr = np.zeros((3,3))`, can now be flagged. Others no
  longer are: 5 of 80 code samples were flagged before and 7 of 80 are now.
- One stray damaged character (mojibake, a control character, U+FFFD) in a
  sentence no longer flags it in the `english` and `english_extended` profiles;
  several close together do, also inside a long text. In a text of two or three
  words one can still be enough. `Analysis.damage` lists every one, and `corruption` still flags the first.
- Identifiers are recognised by their shape (URLs, e-mail addresses, paths,
  UUIDs, JWTs, hex, base64) and are not evidence of gibberish. Their
  content is not judged, so mash dressed as one (`sdkfjhskdjfh.com`,
  `/sdkfj/hskdj`) passes, and so does a long random string of mixed case and
  digits, which looks like base64. Random strings that mix letters and digits without such a shape are now flagged.
- The English profiles flag other languages more often, most of all Polish,
  Turkish and Dutch, and short German sentences. Use `ngram_classifier` or
  `neural` for other languages. `english_fusion` flags 44% of the German tweets
  in our test set.
- `ngram_classifier` reads the canonical text without identifiers, so its
  scores change. An appended URL no longer hides gibberish.
- `english_fusion` flags far fewer tweets (6.8% to 2.3%) and catches less short
  mash: 83% to 54% of mash of 3 to 5 letters. On SMS messages it flags 1.8%
  (was 3.8%).
- A strategy or a custom ensemble pickled by an earlier release keeps the option
  values stored in it. Build it again to get the new defaults. A pickled
  profile gets them on loading.
- `skip_known_words` (`log_likelihood_ratio`) and `window_words`
  (`local_anomaly`) are accepted and have no effect: known words never carry
  evidence.
- Defaults: `local_anomaly` judges words from 4 letters (was 8), and
  `cross_parsing`, `primed_compression`, `ngram_rank` and `permutation_test`
  judge text from 4 letters (was 8).
- `Analysis.model_version` is now `english-v4` for the statistical strategies.

### Added

- `Analysis.damage`: the damaged characters found, whether or not they decided
  the verdict.
- `by_amount` option for `mojibake` and `control_characters`: the score grows
  with the amount of damage. The default is `False`; the `english` and
  `english_extended` profiles set it.
- `EnsembleDetector.combine(scores)` votes on one precomputed score per
  member, in member order; `None` abstains.

### Changed

- The package ships a `NOTICE` file with the licences of its bundled data.
- Unexpected CLI errors now exit with code 2. They used to exit with 1, the
  code that means "garbled", so a script that relied on 1 for them now sees 2.
- `bigram_probability`: the default `threshold` is now 0.25 (was 0.3), and a
  score of 0.5 lands exactly at it. Default decisions are unchanged; if you
  pass `threshold=0.3` explicitly, the strategy is now stricter than before.
- `letter_frequency`: `deviation_threshold` is chi-squared per letter, not
  standard deviations as documented before. The default is now 2.0 (was 1.0)
  and a score of 0.5 lands at it. Default decisions are unchanged; an explicit
  value such as `deviation_threshold=1.0` no longer behaves as it did.
- `repetition`: repeats are counted in words of every script, so a Latin term
  repeated inside Russian or Chinese text is no longer mistaken for the whole
  text, and a repeated non-Latin word is flagged the way a repeated English
  word is.
- `ngram_frequency`, `keyboard_pattern`, `letter_frequency` and
  `pronounceability` abstain on words with no Latin letters. They used to
  score such words as gibberish, so used alone they no longer flag Russian,
  Greek or Arabic text.
- CLI: `-t` with file inputs, and `--field` with `--format tsv` or
  `--format text`, are now usage errors.
- For contributors: `make stability`, part of `make check` and CI, fails when
  small edits flip too many verdicts or the default profile flags too many
  sentences in five other languages.
- For contributors: `make check` runs the checks CI runs, except the wheel
  build and the other Python versions and platforms. The golden check now
  also covers each strategy on its own, every voting mode and allowlists.
- Type checkers now see `predict`, `score`, `predict_proba` and `analyze`
  return one result for a string and a list for a list.
- For contributors: the superseded linear v1/v2 training pipeline is removed,
  and `run_linear_v3.sh` no longer needs its outputs. The training pipelines
  share one rule for keeping benchmark texts out of training.
- `control_characters`: `applicable()` raises `TypeError` for a value that is
  not a string. It used to return `True`.
- For contributors: the benchmark's tuning code calls
  `EnsembleDetector.combine` instead of its own copy of weighted voting.

### Fixed

- Combining and spacing marks continue a word, so Indic words are no longer
  split. Emoji variation selectors are dropped when folding.
- `function_word_density`, `word_collocation`, `vowel_pattern`,
  `consonant_sequence` and other strategies that split on ASCII letters fold
  diacritics first, so "wörld" is one word.
- Allowlist entries with hyphens, underscores, spaces, apostrophes or digits,
  and non-Latin entries, now match. Such an entry matches only where the text
  has it as written (ignoring case, repeated whitespace, apostrophe style and
  accents); plain single words behave as before.
- `calibrate()` ranks thresholds on the value the voting mode thresholds, so
  the reported metrics hold for the recommended threshold, including under
  `voting="majority"`. Abstentions count as never flagged, and a plain string
  is rejected as either corpus.
- `timeout_per_text` now returns on timeout without waiting, cancels queued
  texts and raises an error that `except TimeoutError` catches on every Python
  version (`concurrent.futures.TimeoutError` still catches it too). A text
  already being scored cannot be interrupted.
- `word_lookup` looks up English contractions and possessives by their base
  word, knows "a" and "i", and abstains when the text has no Latin word.
- Fewer false signals: `affix_detection` no longer raises the score for
  finding an affix, `hex_string` exempts UUIDs in prose, `vowel_ratio` keeps
  its acronym exemption next to punctuation and digits, and `symbol_ratio` no
  longer counts combining marks and collapses underscore runs.
- `local_anomaly` decides applicability from scoreable tokens and honours
  multi-word allowlist entries.
- `repetition`: `max_pattern_repeat=1` no longer matches every text.
- `pattern_matching` and `repetition` no longer take quadratic time on long
  non-letter runs, and `ngram_classifier` no longer caches words over 32
  characters, which used unbounded memory on unspaced text.
- Unknown strategy names give the same helpful error from `EnsembleDetector`
  and the CLI as from `GarbleDetector`.
- The CLI reports closed stdin and over-nested JSON clearly, and `--field`
  no longer overwrites your own `pygarble` key; that line is an error.
- An `ImportError` raised while loading a top-level name is no longer turned
  into `AttributeError`, and `subword_classifier` reports a missing model
  before a missing `tokenizers` package.
- The ensemble mean is summed exactly and stays within the members' scores.
- Training code (not shipped; the released models are unchanged): Latin-script
  mojibake generation draws from all languages, builds abort on a missing
  held-out source, resume caches follow the config, the subword fit excludes
  the n-gram validation texts, and sampling no longer depends on `THREADS`.
  Fixed-seed outputs change and old caches are recomputed.

## [0.12.2] - 2026-12-16

### Fixed

- The `neural` and `subword_classifier` strategies work with `tokenizers` 1.0,
  which removed `Tokenizer.no_truncation`, `no_padding` and `encode`. Scores
  are identical under `tokenizers` 0.x and 1.0.

## [0.12.1] - 2026-12-14

### Changed

- The `neural` strategy now also fetches `config.json` from the pinned model
  revision so the Hugging Face Hub can count downloads. The model weights and
  results are unchanged: `model.onnx` is byte-identical at the new revision.

### Added

- Documentation: a new page, "How to detect gibberish text in Python".
- A link to the browser demo,
  <https://huggingface.co/spaces/brightertiger/pygarble-demo>, in the README
  and the documentation home page.

## [0.12.0] - 2026-12-05

### Removed

Breaking change against 0.11.0: pygarble is a gibberish detector only again.
The screening features added in 0.11.0 (secrets, PII, profanity and
redaction) are removed. Users who need them should pin `pygarble<0.12`.

- APIs: `Scanner`, `scan`, `redact`, `Finding`, `ScanReport`, `Redaction`,
  `SecretsDetector`, `PIIDetector`, `ProfanityDetector`, the
  `pygarble.screening` package and the old `pygarble.pii`, `pygarble.secrets`
  and `pygarble.profanity` paths. Accessing a removed top-level name raises
  `AttributeError` with a message that says how to pin.
- Commands: `pygarble scan`, `pygarble redact` and the `pygarble-screen`
  console script. `pygarble` keeps `check`, `score`, `analyze` and
  `calibrate`.
- Extras and optional backends: `phones`, `stdnum`, `secrets` and `screening`
  (phonenumbers, python-stdnum, detect-secrets and Gitleaks). Of the 0.11.0
  extras, only `dev` and `docs` remain.
- Data and conformance: the secrets, PII and profanity rule tables and word
  lists with their JSON copies, `conformance/golden_scan.*`,
  `conformance/scan_vectors.json`, the screening clean corpus
  (`conformance/clean_corpus/`) and the `Scanner` throughput script
  (`conformance/throughput.py`). The gibberish golden corpus is unchanged.
- Documentation: the screening, standalone screening, secrets, PII and
  profanity pages. See the upgrade guide for the migration note.
- Python 3.8 and 3.9 are no longer supported: pygarble now requires Python
  3.10 or newer and is tested on 3.10 to 3.14. Users on Python 3.8 or 3.9
  pin `pygarble<0.12`.

### Added

- Optional `neural` strategy (`Strategy.NEURAL`): a small multilingual
  transformer classifier (24 core languages plus romanised South Asian
  languages and pinyin) run with ONNX Runtime, installed with
  `pip install 'pygarble[neural]'`. The default model,
  `minilm` (version 1.0.0, about 108 MB, pinned Hub revision), downloads from
  the Hugging Face Hub on first use and is cached;
  `model` also takes a local bundle directory, and
  `pygarble.gibberish.neural.download()` fetches a bundle for offline use.
  Settings `model`, `cache_dir` and `threads`; `--model` on the CLI.
  It is in no profile; the statistical strategies and profiles remain
  English. The base package still imports no third-party module.
- `ngram_classifier` strategy (`Strategy.NGRAM_CLASSIFIER`): a multilingual
  (the neural strategy's 24 core languages) linear classifier over hashed
  character 1- to 5-grams, pure standard library, about 0.06 ms per short
  text.
  Its 4.2 MB weight table (linear v3) ships in `pygarble/data/` and is listed
  by hash under `external` in the data manifest; the wheel grows by about
  2.4 MB. `model` (or `--model` on the CLI) loads another table from a
  directory. It is in no profile. Survey Junk capture 0.929; English Tweets
  vs. Random Strings precision 0.983, recall 0.978, FPR 0.011.
- `subword_classifier` strategy (`Strategy.SUBWORD_CLASSIFIER`),
  experimental: a multilingual linear classifier over the pieces of a
  pretrained multilingual subword tokenizer, their adjacent pairs and two
  shape measures. Needs only tokenizers, through the new `multilingual` extra
  (`pip install 'pygarble[multilingual]'`). No default
  model is bundled: `model` (or `--model`) takes a model directory you
  supply, and the default raises an error saying the model is not bundled.
  The trained candidate (XLM-R vocabulary pruned to 50,000 pieces, fitted on
  a 7.5 percent sample of the corpus in a time-boxed run) measured below
  `ngram_classifier` (validation F1 0.923 against 0.969; English tweets FPR
  0.121 against 0.011), so it is not recommended over `ngram_classifier`
  today. It is in no profile.
- `pygarble --help` describes the gibberish commands and ends with three
  copy-paste examples.
- The word table gains curated chat abbreviations and common tech tokens
  (for example `lgtm`, `yaml`, `npm`, `jwt`), set through `include_words` in
  `tools/data_curation.json`.
- `skip_known_words` setting on `log_likelihood_ratio`; the `english` and
  `english_extended` profiles turn it on.

### Changed

- Repository layout: the data and documentation scripts moved from
  `paper/scripts/` to `tools/`, and the golden vectors from `paper/regression/`
  to `conformance/`. `paper/` now holds only the preprint and its benchmark.
- Tests are grouped by subject under `tests/gibberish/` (one file per
  strategy in `strategies/`), `tests/cli/` and
  `tests/project/`; history-named test files were folded into them.
- Default-profile gibberish decisions change for texts that contain the newly
  known words and the transliterated letters. Compare old and new decisions
  on your own inputs.
- `Analysis.model_version` is now `english-v3`.
- Unknown profile and strategy names raise an error that lists the valid
  choices. `pygarble --profile` help lists them too.

### Fixed

- Windows: `pygarble` writes its rows (text, TSV, JSONL)
  with "\n" endings instead of "\r\n", so output is byte-identical across
  platforms.
- Windows: `pygarble` exits 0 quietly when the reader closes the pipe (for
  example `| head -1`). Windows reports this as `OSError` with errno
  `EINVAL`, which the stdout writer now treats as a closed pipe.
- `pygarble` reports any other output failure (disk full, stdout closed or
  missing) as one `cannot write output` line on stderr with exit code 2,
  instead of a traceback, and never closes the caller's `sys.stdout`.
- Text made only of known words is no longer flagged by `log_likelihood_ratio`
  on character statistics alone in the `english` and `english_extended`
  profiles (for example `fyi`).
- Everyday text such as `brb`, `lgtm`, `thx`, `yaml` and `npm` is no longer
  flagged as gibberish.
- The letters ø æ œ ß ẞ ł đ þ ı and their capitals are transliterated before
  English scoring, so `Bjørn` and `Straße` are no longer flagged.
  ð stays unfolded because it leads mojibake emoji.
- Keyboard-row runs that were in the word table (`asd`, `sdf`, `dfg`, `wer`,
  `ert`, `iop`, `bnm`) are excluded from it, so `dfg` is flagged again under
  the `english` profile now that known words are skipped.
- `keyboard_adjacency` no longer treats digit runs as mashing, so IDs such as
  `IMG20231204`, `INV20240115`, `txn1234567` and `DSC00012345.jpg` are clean
  under the default profile.
- `pygarble` drops a UTF-8 byte order mark at the start of a file, stdin or
  allowlist, so `--field` accepts the first JSON line and the first allowlist
  word matches.
- `repetition` ignores short repeats of units without a letter
  (`Scores: 1, 1, 1, 2`, `| 0 | 0 | 0 |`), MAC addresses, timecodes and
  IPv6-like groups (up to eight), and held letters in English words
  (`sooooo good`). A digit-only unit counts again from ten repeats with a
  separator (`0 0 0 ...`, `1, 1, 1, ...`) or twenty without (`1111...`); `pattern_matching` also skips laughter (`hahaha`)
  and held letters. The word table gains `mmhmm`, `mmhm` and `mhm`.
- `vowel_ratio` folds diacritics and scores only ASCII letters, so `déjà vu`
  scores 0.0 and `Привет мир` is not applicable.

## [0.11.0] - 2026-10-12

0.11.0 is the first release since 0.8.0 and breaks gibberish scores. Read
the [upgrade guide](https://brightertiger.github.io/pygarble/migration.html)
first; it explains how to find and handle each change below.

### Breaking changes since 0.8.0

Every 0.8.0 import, class, signature, enum member and strategy setting
still works, and every 0.8.0 README example runs unchanged. Three things
break: gibberish scores and the default ensemble's decisions change,
invalid argument values that 0.8.0 accepted silently now raise, and some
names moved (they still import, with a `DeprecationWarning`).

Gibberish scores are not reproducible across the 0.8.0 boundary. No setting
restores 0.8.0 output exactly; compare old and new decisions on your own
inputs before upgrading.

- **Scores changed in every 0.8.0 strategy.** Strategies share one
  tokeniser. A whitespace-separated chunk that contains a digit, `://`, `@`
  or a backslash, starts with `www.`, `data:` or a path prefix, or has a
  lowercase-to-uppercase step (camelCase) is treated as structured, and its
  letters are not scored as words. Most JWTs, base64 blobs, GitHub-style
  tokens, PEM private key blocks, URLs, email addresses, paths and code
  identifiers are therefore no longer flagged as gibberish; screen them with
  the new `secrets` and `pii` detectors instead. Affected strategies include
  `MARKOV_CHAIN`, `LOG_LIKELIHOOD_RATIO`, `NGRAM_FREQUENCY`, `WORD_ANOMALY`,
  `KEYBOARD_ADJACENCY`, `KEYBOARD_PATTERN` and `LETTER_FREQUENCY`. Some
  inputs move the other way: zero-width-joined letters and homoglyph domains
  such as `pаypal.com` (Cyrillic `а`) can now be flagged. The per-strategy
  fixes under Fixed change further scores. `LOG_LIKELIHOOD_RATIO`, and every
  ensemble containing it, also differs from 0.8.0 in the last one or two
  floating-point digits, which breaks exact-equality golden files. There is
  no escape hatch.
- **The default `EnsembleDetector()` has six members instead of three.**
  `MOJIBAKE`, `KEYBOARD_ADJACENCY` and `CONTROL_CHARACTERS` joined
  `MARKOV_CHAIN`, `LOG_LIKELIHOOD_RATIO` and `WORD_ANOMALY`, still with `any`
  voting. Keyboard runs such as `qwerty`, mojibake, control characters and
  some long URLs can now be flagged, and `.strategies` and `.weights` have
  six entries. Escape hatch: `EnsembleDetector(profile="legacy")` selects the
  0.8.0 members; its scores still follow the tokeniser change above.
- **Weighted voting with three weights on the default set raises
  `ValueError`.** `EnsembleDetector(voting="weighted", weights=[a, b, c])`
  worked in 0.8.0. The message gives both lengths and points to the legacy
  profile. Escape hatch:
  `EnsembleDetector(profile="legacy", voting="weighted", weights=[a, b, c])`.
- **Length alone no longer makes text garbled.** In 0.8.0 every strategy
  scored text with a single token over 1,000 characters as 1.0 and garbled.
  That rule is now opt-in. Escape hatch: pass `max_string_length=1000`,
  which classifies long non-URL tokens as garbled. To reject oversized input
  instead, set `max_input_length`.
- **`threshold=0.0` no longer flags every non-empty text,** and
  `applicable("")` and `applicable("!!!")` return `False`. Empty or wholly
  inapplicable input predicts `False`; `analyze()` reports
  `insufficient_evidence`.
- **Some invalid arguments raise different exceptions.** A wrongly typed
  `threshold`, `threads`, `threshold_per_char` or weight raises `ValueError`
  where 0.8.0 raised `TypeError`. A huge integer weight such as `10**400`
  raises `ValueError` where 0.8.0 raised `OverflowError`. An unknown
  strategy name raises
  `ValueError` instead of `AttributeError`, and `None` or a number as the
  strategy raises `TypeError` instead of `AttributeError`.
  `EnsembleDetector(strategies=[None])` raises `ValueError` naming the bad
  member. An invalid custom regex for `pattern_matching` raises `ValueError`
  naming the pattern, chained from `re.error`, instead of `re.error`.
- **Some values that 0.8.0 accepted now raise.** `threshold=True`,
  `threads=2.5`, NaN weights and a non-bool `override_defaults` raise
  `ValueError`. So does a huge integer such as `10**400` for any numeric
  option: in 0.8.0 `threads`, `timeout_per_text`, `max_string_length` and
  `min_length` accepted it, as did settings 0.8.0 ignored, such as `n`.
  `applicable(None)` and a batch with a non-string entry, such as
  `predict([None])`, raise `TypeError`; batches are validated before any
  work starts. These inputs gave silently wrong results in 0.8.0.
- **New `FutureWarning`s.** Unknown strategy settings, and `weights` passed
  with a voting mode other than `weighted`, warn at the call site. Test
  suites run with `-W error` or `filterwarnings = error` fail on them. Escape
  hatch: remove the setting, or filter `FutureWarning` from `pygarble`.
- **`Strategy` and `STRATEGY_MAP` have 32 entries instead of 26.** Code
  that iterates either to build "all strategies" also gets the six new ones.
  `STRATEGY_MAP` is still a plain `dict` and, as in 0.8.0, detectors use its
  entries.

0.8.0 import paths keep working with a `DeprecationWarning` (see
Deprecated), and detectors pickled by 0.8.0 load and predict. 0.11.0 is the
last release to support Python 3.8.

### Added

Gibberish detection:
- `EnsembleDetector` profiles: `english` (the default set), `english_extended`,
  `legacy`, `corruption`, `spoofing`, `llm_output` and the opt-in
  `english_fusion`. `llm_output` (repetition, control characters, mojibake,
  local anomaly) is a deterministic pre-check for degenerate model output
  that stays quiet on code and technical prose.
- `analyze()` with spans, status and per-strategy signals, and `score()` as
  an alias of `predict_proba`.
- `allowlist`, honoured by every strategy; `strategy_kwargs`;
  `max_input_length`, enforced by `analyze()`, `predict()` and
  `applicable()`. `timeout_per_text`, which 0.8.0 read from `**kwargs`, is a
  named, validated keyword.
- `GarbleDetector`, `EnsembleDetector` and `strategy_kwargs` accept strategy
  names as strings.
- Strategies `CONTROL_CHARACTERS` and `LOCAL_ANOMALY`. `CONTROL_CHARACTERS`
  also flags text made only of controls that `str.strip()` removes (VT, FF,
  U+001C-U+001F, NEL), scoring it 0.9. `LOCAL_ANOMALY` emits
  `corrupt_token_window` spans, including for a one-word window.
- Four English-reference strategies, `CROSS_PARSING`,
  `PRIMED_COMPRESSION`, `NGRAM_RANK` and `PERMUTATION_TEST`, which compare
  the lowercase ASCII words of a text with frequent English (cross parsing,
  preset-dictionary deflate, character n-gram ranks and a letter-shuffle
  permutation test). Each is standardised against a synthetic English null
  and scored as the median over 127-character windows; they need at least
  8 letters and are not members of any profile except `english_fusion`
  (`CROSS_PARSING`). `PRIMED_COMPRESSION` sizes come from the platform's
  zlib, so its scores can differ slightly between zlib builds.
- `EnsembleDetector(voting="fisher")` with keyword-only `fisher_alpha`
  (default 0.001). Each applicable member's score is read against that
  strategy's scores on a synthetic English null to give a tail p-value, and
  Fisher's method combines them; the score is 0.5 when the combined p-value
  equals `fisher_alpha`. It is opt-in and heuristic: members are correlated
  and the null is synthetic, so `fisher_alpha` is not a guaranteed
  false-positive rate. Passing `fisher_alpha` with another voting mode emits
  a `FutureWarning`; a strategy listed twice raises `ValueError` under
  `fisher` only.
- `SCORE_NULL_TAILS` in `pygarble.data`: per-strategy score thresholds on
  the synthetic English null, loaded only for Fisher voting.
- Opt-in `english_fusion` profile: `WORD_LOOKUP`, `LOG_LIKELIHOOD_RATIO` and
  `CROSS_PARSING` with `fisher` voting by default. Its members are
  English-reference methods, so meaningful text in other languages written
  in Latin letters can be flagged, and text in other scripts gets no signal
  (it reads as clean, which is not evidence that it is meaningful).
- The correctly spelled `PronounceabilityStrategy` alias.
- `pygarble.calibrate(detector, garbled, clean)` sweeps thresholds over
  labeled samples and recommends one by F1 or by a maximum false-positive
  rate, in O(N log N). `pygarble calibrate` does the same from files.

Screening:
- `Scanner`, `scan()` and `redact()`: one call that screens text for
  secrets, PII, profanity and gibberish and returns findings with kind,
  span, confidence and reason. Findings never carry the matched text.
  `scan()` and `redact()` validate their options on every call, and pass a
  dict-valued option to `Scanner` uncached.
- Secrets detector: known vendor prefixes (AWS, GitHub, GitLab, Slack,
  Stripe, Google, OpenAI, Anthropic, Hugging Face, npm, PyPI, SendGrid),
  JWTs, private key blocks, credentials in URLs, bearer tokens,
  keyword-plus-entropy generic secrets, and an opt-in
  `high_entropy_string` rule (`secrets_without_context=True`). A vendor
  token or JWT inside a bearer token or URL credentials is also reported as
  its own nested finding; selecting kinds only filters the default output.
- PII detector: email, phone, credit card (Luhn), IBAN (mod-97), IPv4/IPv6,
  plus locale packs for the US (SSN), UK (National Insurance and NHS
  numbers) and India (Aadhaar with Verhoeff, PAN), each with its national
  phone formats.
- Profanity detector: an attributed word list with leetspeak, elongation,
  embedded, masked and spaced obfuscation handling and an allowlist.
- Redaction in placeholder, mask and partial modes.
- `Scanner` raises `ValueError` when a selection leaves nothing to scan or
  redact.
- `pygarble.screening`: a dedicated secrets, PII and profanity API that does
  not load the gibberish engine, with per-instance custom detectors, kind
  filtering, source-free backend errors and shared span validation and
  redaction.
- Optional local screening backends, each enabled explicitly: phonenumberslite
  (`pygarble[phones]`), python-stdnum (`pygarble[stdnum]`), detect-secrets
  (`pygarble[secrets]`), all three (`pygarble[screening]`), and a separately
  installed Gitleaks executable. A backend whose package is installed but
  fails to import says why. On Python 3.8 the `stdnum` and `screening`
  extras also install setuptools, which python-stdnum needs.
- Throughput work on the rule detectors: literal prefilters, an ASCII fast
  path, a token cache and sorted-sweep overlap filtering, so dense PII
  documents do not cause quadratic work.

Command line:
- `pygarble check|score|analyze` (also `python -m pygarble`) reads files or
  stdin, supports `--profile`, `--strategy`, `--threshold` and
  `--allowlist`, text/TSV/JSONL output and JSON `--field` mode, and exits 1
  when any input is garbled. `pygarble calibrate`, `pygarble scan` and
  `pygarble redact` complete the line-oriented CLI; empty `--categories`,
  `--kinds` and `--locales` are rejected. Text and TSV rows print a tab or
  any character `str.splitlines()` breaks on inside the text as a Python
  escape (`\t`, `\n`, `\r`, `\x0b`, `\x0c`, `\x1c`, `\x1d`, `\x1e`,
  `\x85`, `\u2028`, `\u2029`), so one text is always one row. Backslashes
  are not escaped; JSONL is the lossless format.
- `pygarble-screen` (also `python -m pygarble.screening`): whole-document
  scanning and redaction, findings-only scan output and a configurable input
  limit, so multiline key bodies are redacted and source text is not echoed.
  It exits 0 when a reader such as `head` closes the pipe.

Data, regression checks and documentation:
- Language-neutral JSON copies of the word, bigram, trigram, secrets, PII
  and profanity tables under `pygarble/data/` (repository and sdist only),
  hashed in the manifest, as the shared source for ports.
- A golden corpus of frozen detector outputs for every profile and a golden
  scan corpus, both checked in CI, plus a clean-corpus false-positive gate
  and a throughput script (`paper/regression/`).
- Documentation for the command line, calibration, screening and
  redaction, secrets, PII, profanity, standalone screening, architecture and
  upgrading; discovery metadata, a generated sitemap and `llms.txt`, and
  optional Search Console verification; root contributor and security
  guides, issue templates and package metadata links.
- Optional-backend CI, offline Python integration tests, Unicode/CRLF offset
  checks and subprocess error and timeout tests.
- A `py.typed` marker (PEP 561), so type checkers read pygarble's inline
  annotations.

### Changed
- Gibberish implementations live under `pygarble.gibberish`; native PII,
  profanity and secret detectors and their rules live under
  `pygarble.screening`. `pygarble`, `pygarble.core`, `pygarble.strategies`
  and the other old module paths point to the same classes, enums and
  caches. New pickles use the canonical paths and may not load in 0.8.0.
- Ensemble-level `**kwargs` are forwarded only to member strategies that
  accept them, with one warning for a key that no selected member accepts.
- Calling a strategy's `predict`/`predict_proba` directly goes through
  `evaluate()`, so text the strategy deems not applicable scores 0.0.
- `WORD_LOOKUP`'s `unknown_threshold` now affects the score. The default
  0.5 keeps the 0.8.0 mapping; other values change results.
- At the 0.9.0 milestone the regression baseline was regenerated: ensemble
  holdout F1 0.943 (`english`) and 0.982 (`english_extended`); benchmark
  (1644-case legacy dataset) ensemble F1 0.919 -> 0.932 against 0.8.0.
- CI tests Python 3.8 to 3.13, pins every action to a commit SHA, and keeps
  jobs that need Python 3.8 or 3.9 on `ubuntu-24.04`, because
  `ubuntu-latest` moves to 26.04, which has no builds for those versions.
  The generated-data check caches the pinned word list. The data generator
  retries a failed download once and reports a network fault separately
  from a checksum mismatch.
- Releases are published from a `v*` tag by one workflow. It runs the
  tests on Python 3.8 and 3.12, lint and the golden checks, builds the sdist
  and wheel once, smoke-tests the wheel on Python 3.8 and attests the build
  provenance. It publishes with PyPI Trusted Publishing, so no API token is
  stored, and then creates the GitHub Release with the distributions
  attached and this changelog's section as its notes. A manual run
  publishes a `.devN` build to TestPyPI as a dry run. No container image is
  built.
- Development installs pin flake8 7.x and isort 9.x, which CI lints with;
  isort 5.13 is used on Python 3.8 and 3.9. `make lint` and `make format`
  cover `docs/_ext`, as CI does.
- Generated data tables cite `paper/scripts/generate_data.py` and
  `paper/scripts/data_curation.json` in their headers.
- Package metadata lists both authors, a new description and keywords,
  the Python 3.13 classifier, and links to the documentation site,
  changelog, contributing guide and security policy. The version is
  single-sourced from `pygarble.__version__`.
- **Docs: switched to the sphinx-immaterial theme.** The site now matches the
  Material for MkDocs look of the sister project: navigation tabs, a light
  and dark palette toggle, search suggestions, code copy buttons and a cookie
  consent banner. Optional Google Analytics now uses the theme's native
  integration and loads only after consent. The `docs` extra installs
  `sphinx-immaterial==0.13.9` on Python 3.10+ in place of `sphinx-rtd-theme`.
- **Docs: the sitemap has `lastmod` dates and the build writes a
  `robots.txt`.** Dates come from each source file's last commit. The robots
  file is served under `/pygarble/`, which Google does not read; it mirrors
  the sister project's site.
- **The golden regression corpus has new inputs.** They are a seeded
  600-row sample (seed 20261011) of the English rows of the Apache-2.0
  Hugging Face `Sowmya15/gibberish_multilingual` dataset, 300 random strings
  and 300 tweets, followed by the unchanged edge inputs. They replace the
  authored 132-case challenge set. `paper/regression/golden.jsonl` and
  `golden_scan.jsonl` were regenerated, and ports must reproduce the new
  files. `paper/regression/evaluate.py` and the challenge files
  (`english_challenge.json`, its checksum, `benchmark_data.json` and
  `label_overrides.json`) were removed.

### Deprecated
- 0.8.0 import paths work with a `DeprecationWarning` naming the current
  home, and will be removed in a future release: `BaseStrategy` and the 26
  0.8.0 strategy classes from `pygarble.core` (use
  `pygarble.gibberish.strategies`), `BIGRAM_LOG_PROBS` and
  `DEFAULT_LOG_PROB` from the `markov_chain`, `word_anomaly` and
  `log_likelihood_ratio` strategy modules (use `pygarble.data`), and
  `FunctionWordDensityStrategy` from `zipf_conformity` (use
  `pygarble.gibberish.strategies`).
- Names that 0.8.0 exposed only through its own imports remain as
  compatibility attributes with a `DeprecationWarning`: the `typing`
  helpers `Callable`, `Dict`, `Optional`, `Type` and `Union` and the
  `concurrent` module on `pygarble.core`, and the `unicodedata` module on
  `pygarble.strategies.base`. Import them from the standard library.
- Unknown strategy settings emit a `FutureWarning` at the call site and will
  become errors in a future release.
- `weights` passed with a voting mode other than `weighted` emit a
  `FutureWarning` (they were silently ignored); this will become an error
  in a future release.
- **Python 3.8 support ends in 0.12.0.** 0.11.0 is the last release that
  installs on Python 3.8, which reached end of life in October 2024.

### Removed
- The `requirements.txt` and `requirements-dev.txt` files, which were in
  the 0.8.0 sdist. Install the `dev` and `docs` extras instead.

### Fixed
- `GarbleDetector` and `EnsembleDetector` objects pickled by 0.8.0 load and
  predict. A 0.8.0 default ensemble reports profile `legacy`.
- A bare string passed where a list of names belongs (`EnsembleDetector`
  strategies, allowlists, PII and secret kinds, locales, and `Scanner`
  `categories`, `backends`, `kinds` and `exclude_kinds`) raises an error
  that is both a `TypeError` and a `ValueError`, with a message saying to
  pass a list. `EnsembleDetector("markov_chain")` no longer reports `'m' is
  not a valid Strategy`.
- `WORD_ANOMALY` no longer flags dictionary acronyms such as DHCP, KPMG and
  HGTV; ALL-CAPS tokens of six letters or fewer are treated as acronyms and
  never flagged by this strategy.
- `MOJIBAKE` detects U+FFFD in inputs shorter than three characters.
- `PATTERN_MATCHING` no longer flags real words with five-consonant runs or
  round numbers like 10000; repeated-character and alternating patterns are
  letters-only.
- `REPETITION` ignores digit runs and 3-4 word emphasis ("very very very
  good"). A text that is one repeated word ("No, no, no!") is still flagged
  by design.
- `KEYBOARD_PATTERN` judges repeated bigrams per novel word, so "go go go"
  is clean.
- `LETTER_POSITION` scores only novel words and rejects `threshold=0`
  (previously `ZeroDivisionError`); Title-Case and ALL-CAPS tokens are
  exempt as likely proper nouns and acronyms.
- `PRONOUNCEABILITY` accepts sq-, sph-, chl-, scl-, phl-, schl- and gh-
  onsets and honours `min_word_length` (default 4, the previous effective
  value). It is linear in the length of a long consonant run; it was
  quadratic, about 10 s for one 1M-character token.
- `FUNCTION_WORD_DENSITY` counts "a" and "I"; its Title Case exemption no
  longer covers ALL-CAPS, so lists of ALL-CAPS acronyms are not exempt.
  `WORD_COLLOCATION` needs 20+ words with no collocation to cross 0.5 and
  handles curly apostrophes.
- `HEX_STRING` no longer classifies file paths or camelCase identifiers as
  base64.
- `VOWEL_RATIO` validates its parameters, abstains below 4 letters (new
  `min_length` option), and ignores 1-2 letter abbreviations.
- `UNICODE_SCRIPT` no longer flags CJK text with embedded Latin words,
  hyphen/digit-separated symbols such as "α-helix" or "μm", or any word
  shorter than three letters; only Latin/Cyrillic/Greek mixing inside one
  word of three or more letters counts. Greek letters attached to three or
  more Latin letters (e.g. "μmol") are still flagged.

Versions 0.9.0 and 0.10.0 were development milestones that were never
published to PyPI; their notes are merged into this entry. Earlier drafts of
this file listed `WORD_ANOMALY`, `LOG_LIKELIHOOD_RATIO` and
`KEYBOARD_ADJACENCY` as 0.9.0 additions and the removal of five legacy
strategies as a 0.9.0 change; all of that shipped in 0.8.0.

## [0.8.0] - 2026-07-04
- Previous release; see git history.

[Unreleased]: https://github.com/brightertiger/pygarble/compare/v0.12.2...HEAD
[0.12.2]: https://github.com/brightertiger/pygarble/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/brightertiger/pygarble/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/brightertiger/pygarble/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/brightertiger/pygarble/compare/v0.8.0...v0.11.0
[0.8.0]: https://github.com/brightertiger/pygarble/compare/v0.7.0...v0.8.0
