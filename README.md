# pygarble

**Detect garbled text (gibberish) locally with fixed rules and statistics. No LLM calls or model downloads; the base install has no runtime dependencies.**

[![PyPI](https://img.shields.io/pypi/v/pygarble.svg)](https://pypi.org/project/pygarble/)
[![Python](https://img.shields.io/pypi/pyversions/pygarble.svg)](https://pypi.org/project/pygarble/)
[![Tests](https://github.com/brightertiger/pygarble/actions/workflows/test.yml/badge.svg)](https://github.com/brightertiger/pygarble/actions/workflows/test.yml)
[![License](https://img.shields.io/pypi/l/pygarble.svg)](https://github.com/brightertiger/pygarble/blob/main/LICENSE)

[Documentation](https://brightertiger.github.io/pygarble/) · [Changelog](https://github.com/brightertiger/pygarble/blob/main/CHANGELOG.md) · [Issues](https://github.com/brightertiger/pygarble/issues)

## Install

```bash
pip install pygarble
```

```python
from pygarble import EnsembleDetector

detector = EnsembleDetector()
print(detector.predict("asdkjh qwpoeiru zmxncb"))  # True
print(detector.score("asdkjh qwpoeiru zmxncb"))  # 1.0
print(detector.predict("Thanks, lgtm. See you at 10."))  # False
```

The check is English-specific, so personal names and words from other languages can be flagged. Pass `allowlist=` for known terms.

The statistical strategies and profiles are English. An optional multilingual
`neural` strategy (24 core languages plus romanised South Asian languages and
pinyin), a small transformer run locally with ONNX Runtime, installs with
`pip install 'pygarble[neural]'` and downloads its model (about
108 MB) on first use; it is in no profile. The `ngram_classifier` strategy
covers the same core languages with no dependencies (a 4.2 MB table shipped
in the package, about 0.06 ms per short text); it is less accurate than `neural`
and also in no profile. See
[Choosing strategies](https://brightertiger.github.io/pygarble/strategy-guide.html).

Upgrading from 0.8.0? See [Upgrading and evaluation](#upgrading-and-evaluation) and the [upgrade guide](https://brightertiger.github.io/pygarble/migration.html).

## Gibberish detection

pygarble is an English gibberish detector. It flags keyboard mashing, mojibake, control artifacts and degenerate model output.

```python
from pygarble.gibberish import EnsembleDetector

detector = EnsembleDetector()
assert detector.predict("Hello world") is False
assert detector.predict("asdfghjkl") is True
assert detector.predict(["Hello world", "qxzjkwpv"]) == [False, True]
```

`True` means the selected checks flagged the text. `score()` returns the same heuristic value as a float in `[0, 1]`; it is not a calibrated probability.

### Profiles and use cases

| Profile | Checks and intended use |
| --- | --- |
| `english` (default) | Markov, likelihood ratio, word anomaly, mojibake, keyboard adjacency, and control characters; general English text, junk in form fields |
| `english_extended` | Adds pattern matching, localized anomalies, and repetition; more aggressive, more potential false positives |
| `legacy` | Former three-member set: Markov, likelihood ratio, and word anomaly |
| `corruption` | Mojibake and control artifacts, independent of English plausibility; scraped or OCR'd corpora |
| `spoofing` | Unicode script/confusable heuristic; not a complete phishing detector |
| `llm_output` | Repetition, control characters, mojibake, local anomaly; degenerate model output, quiet on code and technical prose |
| `english_fusion` | Opt-in. Word lookup, likelihood ratio, and cross parsing combined with `fisher` voting; English plausibility only |

Named profiles default to `any` voting, except `english_fusion`, which defaults to `fisher`. With `voting="fisher"` each applicable member's score is read against that strategy's scores on a synthetic English null built from word frequencies, giving a coarse tail p-value; Fisher's method combines them and `fisher_alpha` (default 0.001) sets where the score crosses 0.5. Members are correlated and the null is synthetic, so `fisher_alpha` is not a guaranteed false-positive rate. Like every English-reference check, `english_fusion` can flag meaningful text in other languages written in Latin letters, and it gives no signal on other scripts: Russian or Chinese text reads as clean, which is not evidence that it is meaningful. `pygarble check`, `score` and `analyze` read one text per line (`--field NAME` for JSON lines); `check` exits 1 when any line is garbled. See the [CLI guide](https://brightertiger.github.io/pygarble/cli.html) and [API guide](https://brightertiger.github.io/pygarble/api.html).

```console
$ printf 'hello world\nasdfghjkl\n' | pygarble check
clean	hello world
garbled	asdfghjkl
$ pygarble check --profile llm_output -t "the the the the the the the the"
garbled	the the the the the the the the
```

### Calibrate, explain, configure

```python
from pygarble.gibberish import EnsembleDetector, calibrate

garbled = ["qxzjkwpv bnmqwer", "asdfghjkl"]
clean = ["hello world", "please send the invoice"]
report = calibrate(EnsembleDetector(), garbled, clean)
detector = EnsembleDetector(threshold=report.recommended.threshold)
assert detector.predict(garbled) == [True, True]
assert detector.predict(clean) == [False, False]
```

`calibrate()` reports precision, recall, F1 and false-positive rate at every observed score and recommends a threshold; `pygarble calibrate --garbled bad.txt --clean good.txt` does the same from files. See the [calibration guide](https://brightertiger.github.io/pygarble/calibration.html).

```python
import json
from dataclasses import asdict
from pygarble.gibberish import GarbleDetector, Strategy

controls = GarbleDetector(Strategy.CONTROL_CHARACTERS)
assert controls.predict("hello\x00world") is True
assert controls.predict("hello\nworld") is False

text = "Please review qxzjkwpvm before delivery."
result = GarbleDetector(Strategy.LOCAL_ANOMALY).analyze(text)
assert result.garbled is True
assert result.status == "garbled"
for span in result.spans:
    print(text[span.start:span.end], span.reason)
payload = json.dumps(asdict(result))
```

All 32 built-in strategies and the optional `neural` strategy are available through `GarbleDetector` and the `Strategy` enum; see the [strategy guide](https://brightertiger.github.io/pygarble/strategy-guide.html). `analyze()` records the decision, score, status, per-strategy signals and spans (Python string offsets, exclusive end). Empty or wholly inapplicable input returns `False` with status `insufficient_evidence`.

```python
from pygarble.gibberish import EnsembleDetector

detector = EnsembleDetector(
    allowlist=["syzygy", "myproductname"],
    max_input_length=100_000,
)
assert detector.predict("syzygy") is False
```

Allowlists apply to every strategy. Oversized input raises `ValueError`; invalid batch entries raise `TypeError` before processing begins.

### English-specific behavior

Meaningful Hindi and other non-English text may score as gibberish. **This is expected for English-specific checks.** A `False` result does not prove the text is meaningful English; pygarble is not a language identifier or semantic nonsense detector. The `corruption` profile checks encoding and control artifacts without English plausibility scoring:

```python
from pygarble.gibberish import EnsembleDetector

assert EnsembleDetector().predict("नमस्ते दुनिया") is True

corruption = EnsembleDetector(profile="corruption")
assert corruption.predict("नमस्ते दुनिया") is False
assert corruption.predict("CafÃ© au lait") is True
assert corruption.predict("hello\x00world") is True
```

### Upgrading and evaluation

0.12.0 is a breaking release against 0.11.0. Screening (secrets, PII, profanity
and redaction) was removed, so pygarble is a gibberish detector only; pin
`pygarble<0.12` to keep using it. Python 3.8 and 3.9 are no longer supported;
pygarble requires Python 3.10 or newer and is tested on 3.10 to 3.14. The
gibberish APIs are unchanged. 0.12.0 adds the `ngram_classifier`, `neural` and
experimental `subword_classifier` strategies.

0.11.0 was the first release since 0.8.0 and was itself a breaking release:
gibberish scores and the default ensemble's decisions change, and no setting
restores 0.8.0 output exactly. 0.8.0 imports keep working, with a
`DeprecationWarning` where a name moved. Upgrade with
`pip install --upgrade pygarble`.

Relative to 0.8.0, the current release changes gibberish scores and the default ensemble;
`profile="legacy"` selects the 0.8.0 members but does not reproduce their
scores. Review the [upgrade guide](https://brightertiger.github.io/pygarble/migration.html) before changing
versions.

The [preprint](https://doi.org/10.5281/zenodo.23312785) (PDF also in `paper/preprint/`)
measures the gibberish detector on two public English datasets, Survey Junk and
Tweets vs. Random Strings, against two CPU baselines, with every method at its
default decision. The `english_fusion` profile captures 89.5% of the survey junk
and recalls 99.1% of the random strings at a precision of 0.906, from a 1.05 MB
install. A Markov-chain baseline flags fewer tweets, a language identifier
captures more survey junk, and the default `english` profile flags 33.2% of
tweets. See the [benchmark guide](https://brightertiger.github.io/pygarble/benchmarks.html)
for every result, interval and limitation.

Run `make benchmark-verify` to recompute every metric from the committed
per-row predictions; the raw data is never committed. A seeded 600-row sample
of the Apache-2.0 dataset is committed as the input of the golden corpus that
CI checks.

- [Changelog](https://github.com/brightertiger/pygarble/blob/main/CHANGELOG.md)
- [Preprint, benchmark and reproduction](https://github.com/brightertiger/pygarble/blob/main/paper/README.md)
- [Engineering regression checks](https://github.com/brightertiger/pygarble/blob/main/conformance/README.md)
- [Golden corpus](https://github.com/brightertiger/pygarble/blob/main/conformance/golden.jsonl) of frozen detector outputs for every profile on that sample and hand-written edge inputs, checked in CI
- [Data provenance and curation](https://github.com/brightertiger/pygarble/blob/main/tools/data_curation.json)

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
  version      = {0.12.0},
  url          = {https://github.com/brightertiger/pygarble/releases/tag/v0.12.0},
  note         = {Version 0.12.0}
}
```

## Repository layout and compatibility

Library code is in `pygarble/`, tests in `tests/`, and the website in `docs/`.
`tools/` holds the scripts that maintain package data and documentation,
`conformance/` the golden vectors that other-language ports must reproduce, and
`paper/` only the preprint (`preprint/`), its protocol and results
(`benchmark/`) and the benchmark code (`scripts/benchmark/`).

```text
pygarble/
  gibberish/
    strategies/    # individual heuristic strategies
    detector.py    # single-strategy API
    ensemble.py    # profiles and voting
    calibration.py # threshold selection
  data/            # shared tables and portable JSON copies
  cli/             # pygarble command: input, parser and gibberish commands
```

Old paths such as `pygarble.core`, `pygarble.detector` and `pygarble.strategies` are compatibility pointers; 0.8.0 names that moved emit a
`DeprecationWarning` naming their new home. Old and new imports share
classes, enums, rule tables and caches. See the [architecture guide](https://brightertiger.github.io/pygarble/architecture.html)
for the full layout, import mappings and lazy-loading behavior.

## Contributing

```bash
git clone https://github.com/brightertiger/pygarble.git
cd pygarble
python -m pip install -e ".[dev]"
python -m pytest -q
```

See the [contributing guide](https://brightertiger.github.io/pygarble/contributing.html) for quality checks, documentation builds, and data regeneration. Please include your Python version, package version, selected profile, and a minimal input when reporting a problem. Participation is governed by the [Code of Conduct](https://github.com/brightertiger/pygarble/blob/main/CODE_OF_CONDUCT.md).

## Open source and publishing

The repository is public, and releases are distributed on
[PyPI](https://pypi.org/project/pygarble/). Contributions and synthetic bug
reports are welcome; see [CONTRIBUTING.md](https://github.com/brightertiger/pygarble/blob/main/CONTRIBUTING.md)
and [SECURITY.md](https://github.com/brightertiger/pygarble/blob/main/SECURITY.md).
The [maintainer guide](https://brightertiger.github.io/pygarble/publishing.html)
covers releases, Google Search Console and documentation discovery.

## License

Library code is MIT licensed. Data provenance for the gibberish tables is recorded in the curation manifest linked above.
