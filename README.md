# pygarble

**Detect gibberish (keyboard mashing, random strings, mojibake) in Python, locally, with no API calls. The base install has no dependencies.**

[![PyPI](https://img.shields.io/pypi/v/pygarble.svg)](https://pypi.org/project/pygarble/)
[![Python](https://img.shields.io/pypi/pyversions/pygarble.svg)](https://pypi.org/project/pygarble/)
[![Tests](https://github.com/brightertiger/pygarble/actions/workflows/test.yml/badge.svg)](https://github.com/brightertiger/pygarble/actions/workflows/test.yml)
[![License](https://img.shields.io/pypi/l/pygarble.svg)](https://github.com/brightertiger/pygarble/blob/main/LICENSE)

[Documentation](https://brightertiger.github.io/pygarble/) · [Demo](https://huggingface.co/spaces/brightertiger/pygarble-demo) · [Changelog](https://github.com/brightertiger/pygarble/blob/main/CHANGELOG.md) · [Issues](https://github.com/brightertiger/pygarble/issues)

## Install and first check

```bash
pip install pygarble
```

```python
from pygarble import EnsembleDetector

detector = EnsembleDetector()
print(detector.predict("asdkjh qwpoeiru zmxncb"))  # True
print(detector.score("asdkjh qwpoeiru zmxncb"))  # 0.97 (rounded)
print(detector.predict("Thanks, lgtm. See you at 10."))  # False
```

`predict` returns `True` when the text is flagged as gibberish. `score` is a
number from 0 to 1; it is not a probability.

## Which detector should I use?

| Your text | Use | Needs |
| --- | --- | --- |
| English | `EnsembleDetector()` (default profile `english`) | nothing |
| Many languages (24), no dependencies | `GarbleDetector(Strategy.NGRAM_CLASSIFIER)` | nothing (a 4.2 MB table is in the package) |
| Many languages, most accurate | `GarbleDetector(Strategy.NEURAL)` | `pip install "pygarble[neural]"`; about 108 MB model downloaded on first use |

```python
from pygarble import GarbleDetector, Strategy

detector = GarbleDetector(Strategy.NGRAM_CLASSIFIER)
print(detector.predict("नमस्ते दुनिया"))  # False
print(detector.predict("asdkjh qwpoeiru"))  # True
```

```py
from pygarble import GarbleDetector, Strategy

detector = GarbleDetector(Strategy.NEURAL)  # needs pygarble[neural]
print(detector.predict("Guten Morgen, wie geht es dir?"))  # False
print(detector.predict("asdkjh qwpoeiru"))  # True
```

Measured on two public English datasets, each method at its default decision
(Survey Junk: share of junk rows flagged; Tweets vs. Random Strings: precision,
recall and false-positive rate on the English rows):

| Method | Survey Junk capture | Precision | Recall | False-positive rate |
| --- | --- | --- | --- | --- |
| `english` (default profile) | 0.848 | 0.720 | 0.968 | 0.252 |
| `english_fusion` profile | 0.865 | 0.966 | 0.981 | 0.023 |
| `ngram_classifier` | 0.929 | 0.982 | 0.978 | 0.012 |
| `neural` | 0.939 | 0.992 | 0.991 | 0.006 |

The default English profile is tuned for junk in form fields and flags
informal text such as tweets more often. See the
[benchmark guide](https://brightertiger.github.io/pygarble/benchmarks.html) and
[strategy guide](https://brightertiger.github.io/pygarble/strategy-guide.html)
for the datasets and limits. The preprint measured pygarble 0.12, before word
evidence was reworked and the word list replaced, so its figures differ from this table. A `subword_classifier` strategy is
experimental and not recommended over `ngram_classifier`.

## Command line

```console
$ printf 'hello world\nasdfghjkl\n' | pygarble check
clean	hello world
garbled	asdfghjkl
```

`check` exits 1 when any line is flagged. `pygarble score -t "some text"` prints
scores, and `--profile NAME` or `--strategy NAME` picks the detector. See the
[CLI guide](https://brightertiger.github.io/pygarble/cli.html).

## Common tasks

### Score a batch

```python
from pygarble import EnsembleDetector

detector = EnsembleDetector()
print(detector.predict(["Hello world", "qxzjkwpv"]))  # [False, True]
print(detector.score(["Hello world", "qxzjkwpv"]))  # [0.0, 0.93] (rounded)
```

A list in gives a list out, in the same order.

### Allow your own words

```python
from pygarble import EnsembleDetector

detector = EnsembleDetector(allowlist=["syzygy", "myproductname"])
print(detector.predict("syzygy"))  # False
```

The allowlist applies to every strategy.

### See why something was flagged

```python
from pygarble import EnsembleDetector

text = "order asdkjfhq arrived\x00"
result = EnsembleDetector().analyze(text)
print(result.garbled, result.status)  # True garbled
for span in result.spans:
    print(text[span.start:span.end], span.reason)  # asdkjfhq ...
print(result.damage)  # the stray control character
```

`analyze()` returns the decision, the score, per-strategy signals and the
flagged spans. `result.damage` lists damaged characters (mojibake, control
characters, U+FFFD) even when there are too few to flag the text. Empty input
returns `False` with status `insufficient_evidence`.

### Pick a profile

```python
from pygarble import EnsembleDetector

detector = EnsembleDetector(profile="corruption")
print(detector.predict("CafÃ© au lait"))  # True
```

| Profile | Use it for |
| --- | --- |
| `english` (default) | General English text and junk in form fields |
| `english_fusion` | Informal text and longer answers: 1.7% of tweets flagged against 25.4%, but 54% of mash of 3 to 5 letters caught against 64% |
| `english_extended` | More aggressive English checks; more false positives |
| `corruption` | Encoding damage and control characters in any language |
| `llm_output` | Repetitive or degenerate model output |
| `spoofing` | Mixed-script and look-alike characters |
| `legacy` | The 0.8.0 members, for comparison |

### Tune the threshold on your data

```python
from pygarble import EnsembleDetector, calibrate

garbled = ["qxzjkwpv bnmqwer", "asdfghjkl"]
clean = ["hello world", "please send the invoice"]
report = calibrate(EnsembleDetector(), garbled, clean)
detector = EnsembleDetector(threshold=report.recommended.threshold)
```

`calibrate` reports precision, recall and false-positive rate at every observed
score and recommends a threshold. See the
[calibration guide](https://brightertiger.github.io/pygarble/calibration.html).

## Tutorials

- [Remove gibberish rows from a pandas DataFrame](https://brightertiger.github.io/pygarble/remove-gibberish-rows-pandas.html) ([notebook](https://github.com/brightertiger/pygarble/blob/main/examples/notebooks/remove-gibberish-rows-pandas.ipynb))
- [Reject gibberish user input before it reaches an LLM](https://brightertiger.github.io/pygarble/validate-user-input-before-llm-gibberish.html) ([notebook](https://github.com/brightertiger/pygarble/blob/main/examples/notebooks/validate-user-input-before-llm-gibberish.ipynb))
- [Find mojibake and encoding errors in scraped or exported data](https://brightertiger.github.io/pygarble/find-mojibake-encoding-errors-python.html) ([notebook](https://github.com/brightertiger/pygarble/blob/main/examples/notebooks/find-mojibake-encoding-errors-python.ipynb))

## Limits

- The default checks are for English. They can flag other languages and
  personal names. Use `ngram_classifier` or `neural` for other languages, or
  pass `allowlist=` for known terms.
- Names and rare words written in lower case are flagged more often than
  capitalised ones.
- URLs, e-mail addresses, paths and hashes are recognised by their shape and not
  judged, so mash such as `sdkfjhskdjfh.com` passes.
- A clean result does not prove the text is meaningful or correctly written.
- Scores from the rule-based strategies are heuristics, not probabilities.
- To find encoding damage in any language, use the `corruption` profile.

## Upgrading

0.12.0 removes screening (secrets, PII, profanity and redaction); pin
`pygarble<0.12` to keep it. It requires Python 3.10 or newer (tested on 3.10
to 3.14) and adds the
`ngram_classifier`, `neural` and experimental `subword_classifier` strategies.
Gibberish scores and the default ensemble changed after 0.8.0. See the
[upgrade guide](https://brightertiger.github.io/pygarble/migration.html).

## Citation

Cite the preprint for the benchmark results and the software entry for the library. The preprint is archived on Zenodo under DOI [10.5281/zenodo.23312785](https://doi.org/10.5281/zenodo.23312785), which always resolves to the latest version.

```bibtex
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
  version      = {0.12.2},
  url          = {https://github.com/brightertiger/pygarble/releases/tag/v0.12.2},
  note         = {Version 0.12.2}
}
```

## Contributing

```bash
git clone https://github.com/brightertiger/pygarble.git
cd pygarble
python -m pip install -e ".[dev]"
python -m pytest -q
```

See the [contributing guide](https://brightertiger.github.io/pygarble/contributing.html) and the [architecture guide](https://brightertiger.github.io/pygarble/architecture.html). When reporting a problem, include your Python and package versions, the profile and a minimal input. Participation is governed by the [Code of Conduct](https://github.com/brightertiger/pygarble/blob/main/CODE_OF_CONDUCT.md).

## License

MIT. The bundled word list and letter tables come from the English Speller Database, the 2024 GloVe vocabulary and the Leipzig Corpora Collection, plus a few hundred words picked by hand; the notices are in [`NOTICE`](https://github.com/brightertiger/pygarble/blob/main/NOTICE), and [`tools/sources`](https://github.com/brightertiger/pygarble/blob/main/tools/sources/README.md) says how each was used.
