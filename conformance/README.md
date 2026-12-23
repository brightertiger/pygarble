# Conformance vectors and regression checks

This directory is the cross-language contract: a port of pygarble must
reproduce these vectors (golden detector outputs) to claim compatibility.
The same files double as fast regression checks for the Python library.

The research benchmark is [the preprint benchmark](../paper/benchmark/protocol.md).
This directory keeps fast behavior checks for the library; they catch
regressions and keep ports comparable, and do not measure accuracy.

- `golden_inputs.json`: 600 rows sampled with seed 20261011 from the English
  rows of the preprint benchmark's open dataset, Hugging Face
  Sowmya15/gibberish_multilingual (Apache-2.0): 300 random strings (label 1)
  and 300 tweets (label 0), each with the benchmark's row id. Its
  `provenance` block names the source files, their sha256 and the sampling
  rule. `sample_golden_inputs.py` drew it and needs the raw dataset; nothing
  else does. No text from the Kaggle dataset is committed.
- `golden.py`, `golden.jsonl` and checksum: expected gibberish API outputs
  (garbled, score, status and spans) under every profile, for the golden
  inputs followed by the hand-written edge inputs in `golden.py`.
- `golden_strategies.jsonl` and checksum: scores the profiles do not reach,
  as `[configuration, input number, garbled, score]` rows. It is a
  regression check for this package, not part of the port contract.
  `golden.py` lists the configurations and what is left out.
- `stability.py`, `stability_limits.json` and `stability_sentences.json`: how
  often verdicts and scores change under edits a person would call trivial,
  and how many ordinary sentences in five other languages the default profile
  flags. `make stability` prints the report and fails on a missed limit, and
  it runs in `make check` and CI. It also bounds how much unedited text is
  flagged, because a detector that flags nothing is perfectly stable. It is
  not part of the port contract.

```bash
python conformance/golden.py --check
```

Regenerate golden outputs only for intended behavior changes and review the
diff. Store optional local reports outside tracked files.

On 2026-12-23 the port contract moved: word evidence now goes through one
shared layer (`pygarble/gibberish/pieces.py`), so scores, verdicts, spans
and the model version (`english-v4`) changed under every profile except `corruption` and `spoofing`. A port must
reproduce the canonical text, the word weights and the sum in that file. The
inputs are unchanged.

On 2026-10-11 the golden inputs changed. They were the 132 hand-written cases
of the old authored challenge set (`english_challenge.json`, with
`benchmark_data.json`, `label_overrides.json` and `evaluate.py`). That set was
replaced by the preprint benchmark, so the golden corpus now samples the
benchmark's open dataset instead; the edge inputs and the row format are
unchanged, and the old corpus of 1,071 rows became 4,375 rows (625 texts under
7 profiles). The old challenge set, superseded benchmark reports and runners
remain recoverable from Git history.
