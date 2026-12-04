# Training the neural gibberish model

This directory builds the optional neural detector of pygarble: a 6-layer
MiniLM classifier (`microsoft/Multilingual-MiniLM-L12-H384`, MIT, first 6
layers, the XLM-R SentencePiece tokenizer with its vocabulary pruned),
exported to ONNX and quantised to int8. The output is a bundle directory as
defined in the shared contract (`model.onnx`, `tokenizer.json`,
`pygarble_neural.json`), which is also the layout of the Hugging Face repo
`brightertiger/pygarble-minilm`.

Nothing here is part of the pygarble package. Plain PyTorch and
transformers; the pins are in `requirements.txt`.

## Running

Smoke run on a laptop (CPU or Apple MPS, tiny data caps, 2 layers, 300
steps; every stage and gate runs, quality does not matter):

```
cd training
PYTHON=python3 bash scripts/run_all.sh configs/smoke.yaml
```

The smoke config points `benchmark_dir` at `tests/fixtures/benchmark`, a
three-row fake with the layout of the real benchmark directory, so it never
touches the real test sets.

Full run on a rented single-GPU Ubuntu box with CUDA (RTX 3090 or 4090),
over ssh, no credentials needed:

```
git clone -b feature/neural-training https://github.com/brightertiger/pygarble.git
bash pygarble/training/scripts/bootstrap.sh
# copy the benchmark files to pygarble/training/data/benchmark/ (see below)
cd pygarble/training && tmux new -d -s train 'bash scripts/run_all.sh configs/minilm6.yaml'
tail -f runs/minilm6/run.log
```

`bootstrap.sh` installs python3-venv, tmux and git if missing, creates
`training/.venv` from `requirements.txt`, runs the tests and prints the GPU.
`run_all.sh` runs, in order: build data, train, calibrate, prune, export,
bundle, evaluate. It logs to `runs/<name>/run.log` and writes
`runs/<name>/DONE` or `runs/<name>/FAILED` as its last act. Rerunning it
skips finished stages, does not stream a finished data source again and
resumes training from `runs/<name>/state.pt` (saved at every evaluation).
Downloads are anonymous (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, any `HF_TOKEN`
unset) and every cache lives under the clone (`training/.hf`,
`training/data`, `training/runs`; all ignored by git).

Outputs in `runs/<name>/`: `best/` (best checkpoint by validation F1, with
`temperature.json`), `pruned/` (with `prune.json`), `onnx/` (`model.onnx`
f32 and `model.int8.onnx`), `bundle/` (the deliverable), `bundle_gate.json`,
`report.json`, `train_log.jsonl`.

Single stages: `python -m pygarble_training.<stage> CONFIG` with stage one
of `build_data` (needs `--exclude-texts FILE...`), `train` (`--resume`,
`--calibrate`), `prune`, `export`, `bundle`, `evaluate`
(`--benchmark-dir DIR`). `python -m pygarble_training.reference BUNDLE TEXT`
scores texts with the reference scorer of the contract.

## Label policy

Clean (0): text a person or program wrote to mean something. Prose in any
language or script. Informal text with typos, slang, abbreviations,
elongation (`soooo`), laughter (`hahaha`, `hehehe`), all caps, no
punctuation, no spaces between a few words. Names, handles, hashtags, product
names and codes (`Galaxy A55`, `IMG20231204`, `ORD-2024-00123`), URLs, email
addresses, numbers, dates, phone numbers, postal addresses. Code. Short
answers (`ok`, `n/a`, `idk`, `yes`). Emoji. Readable text in which a small
share (under about 20 percent of tokens) is junk, an identifier or a
mojibake fragment.

Gibberish (1): text with no recoverable meaning for most of its length.
Random letters, keyboard mashing (`asdfgh`, `sdfsdf jkljkl`), random
alphanumerics and symbols, with or without spaces. Words whose letters are
heavily scrambled. Character noise past readability. Text where most
characters are mojibake (non-Latin text decoded with the wrong codec). Junk
repetition (`asdasdasdasd`, `jjjjjjjjjjjj`, `!!!@@@###`). Mixed text where at
least 60 percent of tokens are junk.

Neither (never emitted): mixtures between 20 and 60 percent junk; noise
between "typos" and "unreadable".

Bare machine tokens with nothing else. Ruling by majority of
`EnsembleDetector()` (default `english` profile, this repository at the
branch point) on 30 generated tokens of each kind:

| kind | flagged gibberish | clean | label |
|---|---|---|---|
| UUID (v4) | 0 | 30 | clean |
| hex digest (SHA-256) | 0 | 30 | clean |
| base64 blob (24 to 60 bytes) | 0 | 30 | clean |

So bare tokens are clean hard negatives (`generators.bare_token`), and the
random-alphanumeric positive generator never emits a single long run of
letters and digits (it always breaks one with a symbol outside the base64
and URL alphabets).

## Data

Clean text comes from public corpora streamed on the box (never committed);
positives are generated on the fly from a seed. Every source, its licence,
role and row counts go to `data/<dir>/manifest.json`, with the final mix by
role, the English share and the languages. Each source was checked by
streaming a sample on 2026-12-04.

| source | licence | role | rows (full config cap) |
|---|---|---|---|
| google/civil_comments | CC0-1.0 | informal | 1,750,000 |
| fancyzhx/amazon_polarity (titles and reviews) | Apache-2.0 | informal | 1,300,000 |
| google-research-datasets/go_emotions (Reddit) | Apache-2.0 | informal | 60,000 (about 58k exist) |
| ucberkeley-dlab/measuring-hate-speech | CC-BY-4.0 | informal | 50,000 (about 40k unique) |
| Hate-speech-CNERG/hatexplain (parquet conversion) | CC-BY-4.0 | informal | 20,000 (about 20k) |
| TimKoornstra/financial-tweets-sentiment | MIT | informal | 40,000 |
| ucsbnlp/tweet_qa (tweets; questions, answers) | CC-BY-SA-4.0 | informal, short | 15,000 + 30,000 |
| HuggingFaceFW/fineweb-edu sample-10BT (paragraphs) | ODC-By-1.0 | prose | 1,300,000 |
| wikimedia/wikipedia 20231101.en (paragraphs; titles) | CC-BY-SA-3.0 / GFDL | prose, hardneg | 500,000 + 100,000 |
| sentence-transformers/gooaq (questions) | Apache-2.0 (upstream allenai/gooaq) | short | 900,000 |
| rajpurkar/squad (questions, answers) | CC-BY-SA-4.0 | short | 200,000 (about 175k) |
| sentence-transformers/natural-questions (queries) | CC-BY-SA-3.0 (upstream) | short | 100,000 |
| clinc/clinc_oos plus | CC-BY-3.0 | short | 25,000 |
| PolyAI/banking77 | CC-BY-4.0 | short | 15,000 |
| databricks/databricks-dolly-15k | CC-BY-SA-3.0 | short | 30,000 |
| OpenAssistant/oasst1 | Apache-2.0 | short, prose, multilingual | 30,000 + 20,000 + 40,000 |
| mteb/amazon_massive_intent (MASSIVE, 51 locales) | CC-BY-4.0 (upstream) | multilingual, short | 320,000 + 17,000, at most 6,500 per locale |
| wikimedia/wikipedia 20231101, 28 languages (paragraphs; titles) | CC-BY-SA-3.0 / GFDL | multilingual, hardneg | 35,000 + 8,000 each |
| GeoNames cities500 (names, ASCII and alternate names) | CC-BY-4.0 | hardneg | 300,000 |
| sahil2801/CodeAlpaca-20k (code lines) | CC-BY-4.0 | hardneg | 60,000 |
| bigcode/self-oss-instruct-sc2-exec-filter-50k (code lines) | ODC-By-1.0 | hardneg | 150,000 |
| generated hard negatives (`generators.hard_negative`) | this repository | hardneg | 500,000 |

Wikipedia languages besides English: ar bn de el es fa fi fr he hi hu id it
ja ko nl pl pt ru sv sw ta th tr uk ur vi zh (Arabic, Bengali, Greek, Hebrew,
Hindi, Japanese, Korean, Persian, Russian, Tamil, Thai, Ukrainian, Urdu and
Chinese are non-Latin scripts).

Planned mix, by share of about 9 million unique clean rows: informal English
33 %, English prose 20 %, short answers, queries and utterances 15 %, other
languages 15 %, hard negatives 16 %; English is about three quarters. Tweets
with a clear licence are scarce (tweet_eval, sentiment140 and the tweet NER
sets have no or a non-commercial licence and are not used), so tweet form
comes from the tweet sets above plus the tweet-dressing augmentation applied
to informal text. The manifest records the real mix after deduplication.

Skipped on licence grounds: cardiffnlp/tweet_eval and super_tweeteval
(unknown), stanfordnlp/sentiment140 (none), dair-ai/emotion (other),
tner/tweetner7 (other), mandarjoshi/trivia_qa (unknown), daily_dialog
(non-commercial), MS MARCO (non-commercial). webis/tldr-17 (Reddit,
CC-BY-4.0) is a loading script without a parquet conversion and is not used.

Clean augmentations (label stays 0, applied to half the clean rows): light
typos, case changes, dropped punctuation, tweet dressing (RT, mentions,
hashtags, links, emoji), elongation and laughter, a few words run together,
an embedded identifier or link (only when it stays under 20 percent of the
tokens), word-span crops of 1 to 30 words, light mojibake of mostly-ASCII
text, emoji.

Positive generators (`generators.GIBBERISH`): random letters, random letters
of other scripts, keyboard mashing, random alphanumerics and symbols,
heavily scrambled words of clean rows, character noise past readability,
mojibake of non-Latin clean rows, junk repetition (never laughter or other
runs people type on purpose), mixed rows with 60 to 95 percent junk tokens,
and pseudo-words from a character Markov model of clean rows (real words of
the sample are rejected). Lengths 1 to 60 tokens; casing and spacing vary.

### Benchmark hygiene

Two public datasets are the preprint's test sets and are never used for
training, generator design, checkpoint selection, calibration or thresholds:
A, Kaggle `johnwdata/gibberish-text-classification`; B, Hugging Face
`Sowmya15/gibberish_multilingual` (all splits, all languages). `run_all.sh`
requires them under `benchmark_dir` (`data/benchmark/` in the real config,
laid out as `paper/scripts/benchmark/data.py` expects:
`kaggle-gibberish/Gibberish.xls`, `hf-sowmya15/{train,validation,test}.csv`)
and stops if the directory is missing or empty. Every file there is passed to
`build_data --exclude-texts`: a clean row whose normalised text (NFKC,
casefold, whitespace collapsed) equals a benchmark text is dropped, a source
with more than 5 such rows is dropped whole, and the counts go to the
manifest. The texts under `tests/` and `conformance/` of this repository are
not training data either. `evaluate --benchmark-dir` is for the lead, once,
on the final bundle.

## Training, gates and evaluation

Batches of 256 are half clean, half gibberish, padded to the longest row and
bucketed by length; texts are cropped to the first 126 pieces. AdamW, lr
1e-4, 1,000 warmup steps, linear decay, 40,000 steps, bf16 autocast, gradient
clip 1.0, evaluation every 2,000 steps on a fixed validation set (20,000
rows: held-out clean rows with at least 60 per language where available, and
gibberish generated from held-out rows with a fixed seed); the checkpoint
with the best validation F1 is kept. One temperature is then fitted on the
validation logits (NLL).

Gates (each stops the run with `FAILED`):

- prune: the pruned model makes the same decision as the unpruned one on at
  least 99.9 % of the validation rows. Kept pieces: every piece seen in 2M
  training rows and 500k rows of the training stream, the 20,000 most likely
  pieces, every single-character piece, byte-fallback pieces and specials.
- bundle: `reference.py` on the int8 bundle and the pruned PyTorch model
  agree on at least 99 % of 5,000 validation decisions; otherwise no bundle
  is written and both ONNX files stay in `runs/<name>/onnx/`.

`evaluate` scores through `reference.py`, one thread, one text per call, and
writes `runs/<name>/report.json`: validation precision, recall, FPR and F1
overall, per role, per generator and per augmentation, FPR per language,
the `expectations.jsonl` pass rate with the failing rows, ms per text, file
sizes, and the pruning and int8 agreement. `expectations.jsonl` holds
hand-written behaviour rows for every bullet of the label policy; it is never
training data.

## Tests

`python -m pytest tests` (torch-free): generators are deterministic for a
seed and respect the policy shapes; the window and scoring logic of
`reference.py`; benchmark exclusion and the `--benchmark-dir` report on the
fake directory.
