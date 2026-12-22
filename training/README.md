# Training the neural gibberish model

This directory builds the optional neural detector of pygarble: a
multilingual 6-layer MiniLM classifier (`microsoft/Multilingual-MiniLM-L12-H384`,
MIT; the XLM-R SentencePiece tokenizer with its vocabulary pruned), exported
to ONNX and quantised to int8. The output is a bundle directory as defined
in the shared contract (`model.onnx`, `tokenizer.json`,
`pygarble_neural.json`), which is also the layout of the Hugging Face repo
`brightertiger/pygarble-minilm`.

Nothing here is part of the pygarble package and nothing in `pygarble/`
imports it: `training/pyproject.toml` is marked `Private :: Do Not Upload`.
Training follows repostal's recipe: the Lightning Trainer driven by a YAML
config, bf16-mixed, ModelCheckpoint on the validation F1, two stages.

## The two stages

1. `configs/minilm12.yaml`: the full 12-layer MiniLM on the training data.
2. `configs/minilm6_distil.yaml`: its first 6 layers, initialised from stage
   1's `hf_best`, distilled from stage 1's `hf_best` (frozen teacher on the
   same input ids; loss `0.5 * KL(T=2) * T^2 + 0.5 * cross-entropy`). This is
   the model that is pruned, exported and bundled.

`configs/smoke12.yaml` and `configs/smoke6_distil.yaml` are the same two
stages on tiny data (`data.cap_scale`, a few hundred steps): every stage and
gate runs, quality does not matter, and the log gives steps per second.

## Running

On a single-GPU Ubuntu box with CUDA (an RTX 3090 here), over ssh, no
credentials needed:

```
git clone -b feature/neural-training https://github.com/brightertiger/pygarble.git
bash pygarble/training/scripts/bootstrap.sh
# copy the benchmark files to pygarble/training/data/benchmark/ (see below)
cd pygarble/training
tmux new -d -s train 'bash scripts/run_all.sh configs/minilm6_distil.yaml'
tail -f runs/minilm6_distil/run.log
```

`bootstrap.sh` reuses `/workspace/venv` when the box has one (else it
creates `training/.venv` from the pinned `requirements.txt`), runs the tests
and prints the GPU. `run_all.sh CONFIG` takes the stage 2 config (its
`stage1` key names stage 1) and runs, in order: build data, train stage 1,
train stage 2, calibrate, prune, export, bundle, evaluate. It logs to
`runs/<name>/run.log` and writes `runs/<name>/DONE` or `runs/<name>/FAILED`
as its last act. Rerunning it skips finished stages, does not stream a
finished data source again and resumes training from
`runs/<stage>/ckpt/last.ckpt`. Downloads are anonymous
(`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, any `HF_TOKEN` unset). The smoke run is
the same command with `configs/smoke6_distil.yaml`; it reads the fake
benchmark directory `tests/fixtures/benchmark`, never the real sets.

Outputs of a stage in `runs/<name>/`: `ckpt/` (`last.ckpt` and the best on
`val_f1`), `logs/` (CSV metrics), `hf/` (final model), `hf_best/` (best
model, `tokenizer.json`, `val.json` with its validation numbers),
`shares.json` (real and generated shares of the positives seen),
`train.done`. The pipeline run adds `hf_best/temperature.json`, `pruned/`
(with `prune.json`), `onnx/` (`model.onnx` f32, `model.int8.onnx`),
`bundle/` (the deliverable), `bundle_gate.json` and `report.json`.

Single stages: `python -m pygarble_training.<module> CONFIG` with module
`build_data` (needs `--exclude-texts FILE...`), `train` (`--resume last`,
`--init-from HF_DIR`, `--set key=value`), `calibrate`, `prune`, `export`,
`bundle`, `evaluate` (`--benchmark-dir DIR`).
`python -m pygarble_training.reference BUNDLE TEXT` scores texts with the
reference scorer of the contract. Configs may `inherit:` another config and
override parts of it.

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

Clean text comes from public corpora streamed on the box (never committed).
Positives are real gibberish from public corpora (below) mixed with
generated gibberish (on the fly, from a seed). Every source, its licence,
roles, languages and row counts go to `data/<dir>/manifest.json`, with the
mix by role, the share of each core language and the long tail. Each source
streams under a wall-clock limit (`data.source_limit_s`); at the limit its
rows so far are kept and it is marked `timed_out`. A source that fails is
left out and listed under `failed`.

Core languages (first-class in training and evaluation): en es fr de pt it
nl ru uk pl tr ar fa he hi bn ta ur zh ja ko th vi id. The caps in
`configs/minilm12.yaml` aim at English about 35 percent of clean rows, the
other core languages about 55 percent and a long tail about 10 percent.
Romanised text of non-Latin languages (Hinglish, Roman Urdu, Banglish,
Tanglish, Arabizi, pinyin, transliterated Russian) is clean, tagged
`<lang>-Latn` and reported as its own group.

### Clean sources

| source | licence | languages | roles |
|---|---|---|---|
| google/civil_comments | CC0-1.0 | en | informal |
| fancyzhx/amazon_polarity | Apache-2.0 | en | informal |
| go_emotions, measuring-hate-speech, hatexplain, financial tweets | Apache-2.0 / CC-BY-4.0 / MIT | en | informal |
| ucsbnlp/tweet_qa | CC-BY-SA-4.0 | en | informal, short |
| HuggingFaceFW/fineweb-edu | ODC-By-1.0 | en | prose |
| gooaq, squad, natural-questions, clinc_oos, banking77, dolly | Apache-2.0 / CC-BY(-SA) | en | short |
| OpenAssistant/oasst1 | Apache-2.0 | many | short, prose, multilingual |
| MASSIVE (mteb/amazon_massive_intent) | CC-BY-4.0 | 51 locales | multilingual, short |
| wikimedia/wikipedia 20231101 (paragraphs; titles) | CC-BY-SA-3.0 / GFDL | en + 28 | prose / multilingual, hardneg |
| CohereForAI aya (`aya`) | Apache-2.0 | 65 | multilingual, short, prose |
| MKQA (`mkqa`) | CC-BY-3.0 | 26 | multilingual, short |
| multilingual tweets (`tweets_ml`) | CC-BY-3.0 | 8 | informal, multilingual |
| Tatoeba (`tatoeba`, `tatoeba_pinyin`, `translit_ru`) | CC-BY-2.0-FR | 31; zh-Latn; ru-Latn (rule romanisation) | short, multilingual |
| Hinglish (`hinglish_dog`), Tanglish (`tanglish`) | CC-BY-SA-3.0 / CC-BY-4.0 | hi-Latn, ta-Latn | multilingual, informal |
| Dakshina (`dakshina_*`, 12 languages) | CC-BY-SA-4.0 | native and romanised | multilingual |
| FineWeb-2 romanised (`fineweb2_*_latn`) | ODC-By-1.0 | hi ur bn ar ta te mr -Latn | multilingual |
| GeoNames cities500 | CC-BY-4.0 | many | hardneg |
| CodeAlpaca-20k, self-oss-instruct (code lines) | CC-BY-4.0 / ODC-By-1.0 | code | hardneg |
| generated hard negatives (`generators.hard_negative`) | this repository | en | hardneg |

The FineWeb-2 romanised sets are real web text and include some adult
content; for a gibberish label it is clean text like any other. The ids,
caps and measured sizes of the multilingual and romanised sources are in
`sources.py`. Skipped on licence grounds: tweet_eval, sentiment140,
dair-ai/emotion, tweetner7, trivia_qa, daily_dialog, MS MARCO, and the
non-commercial or unlicensed Arabizi, Banglish and Hinglish sets.

### Real gibberish (`real_sources.py`)

| id | licence | languages | use |
|---|---|---|---|
| `icdar2019` ICDAR 2019 post-OCR, CC BY / CC BY-SA / CC0 subcorpora | as listed | de fr la nl pl | train: pairs |
| `pleias_ocr` PleIAs/Post-OCR-Correction | CC0-1.0 | en fr de it | train: pairs |
| `dga` harpomaxx/dga-detection (random-character families; benign domains as clean) | CC-BY-2.0 | - | train: positives, clean |
| `pan_wvc11` PAN-WVC-11 vandalism (typed junk only; regular edits as clean) | CC-BY-4.0 | en de es | train: positives, clean |
| `pan_wvc10` PAN-WVC-10, processed like WVC-11 | CC-BY-4.0 | en | held out |
| `pdfbench` tssandor/pdf-text-quality-bench | MIT / per row | 12 | held out |
| `ftfy_wild` ftfy in-the-wild mojibake | Apache-2.0 | - | held out (scores only) |

Aligned OCR pairs are labelled by character error rate against the
reference: under 10 percent clean, over 40 percent gibberish, in between
never used. PAN-WVC insertions are positives only when no token of three or
more letters is in that language's vocabulary (every word seen twice in
the clean en, de and es Wikipedia rows of the build) and they are not a URL,
markup or a number. Held-out sources go to `data/<dir>/realcheck/` and their
texts join the exclusion filter of every training row, so no WVC-10 text
enters training through WVC-11. PAN-WVC-10 is the held-out source closest to
user-typed junk.

Real positives go to their own store (`data/<dir>/positives`, 10 percent
held out for validation) and are mixed into the positive half of the
batches. The target is 30 percent of positives seen, with no source
upsampled more than 20 times and DGA at most 5 percent of positives seen
(`train.real`). The real sources are far smaller than that: the true shares,
computed from `max_steps` and the batch size at the start of training, are
written to `runs/<name>/shares.json` and into the bundle metadata. The real
share is never padded by more upsampling.

### Clean augmentations and generated positives

Clean augmentations (label stays 0, applied to half the clean rows): light
typos, case changes, dropped punctuation, tweet dressing, elongation and
laughter, a few words run together, an embedded identifier or link (under
20 percent of the tokens), word-span crops, light mojibake, emoji.

Generated positives (`generators.GIBBERISH`), per script and language:
keyboard mashing on native layouts, random characters with each language's
own frequencies, random CJK characters, random letters, random
alphanumerics and symbols, scrambled words, character noise, character
Markov text, mojibake of each script, junk repetition (never laughter) and
mixed rows with at least 60 percent junk tokens. Text typed on the wrong
keyboard layout is "neither" and never emitted.

### Benchmark hygiene

Two public datasets are the preprint's test sets and are never used for
training, generator design, checkpoint selection, calibration or thresholds:
A, Kaggle `johnwdata/gibberish-text-classification`; B, Hugging Face
`Sowmya15/gibberish_multilingual` (all splits, all languages). `run_all.sh`
requires them under `benchmark_dir` (`data/benchmark/` in the real config,
laid out as `paper/scripts/benchmark/data.py` expects:
`kaggle-gibberish/Gibberish.xls`, `hf-sowmya15/{train,validation,test}.csv`)
and stops if the directory is missing or empty. Every file there is passed to
`build_data --exclude-texts`: a row (clean or real, of any source) whose
normalised text (NFKC, casefold, whitespace collapsed) equals a benchmark
text is dropped, and a source with more than 5 distinctive matches (a
normalised text of at least 25 characters and 4 words;
`data.match_min_chars`, `data.match_min_words`) is dropped whole; the
counts go to the manifest. Counting every match instead (both settings 0)
dropped 25 of 56 sources on the first full build, almost all for matches
like a one-word Wikipedia title, a short answer or a domain name, which
say nothing about a source containing the benchmark (the lead accepted the
distinctive-match rule on 2026-12-04). Full run `minilm6_distil`: 67,435
benchmark texts excluded, 477 matching rows dropped, no source dropped
(thresholds 25 characters and 4 words); the held-out real checks added
3,523 texts to the filter, which dropped 35 more rows. The filter now also
covers generated and augmented rows: one whose normalised text is a
benchmark text is drawn again (counted as `benchmark_redraws` in
`run_info.json`, `train.done` and the valid manifest). The recorded minilm
1.0.0 run predates this: in 3 million generator draws, 182 of A's 3,513
rows (short strings such as `asfg`) and 2 of B's coincide with generated
text; capture on A is 0.939 on all rows and 0.942 without those 182. The texts under
`tests/` and `conformance/` of this repository are not training data
either. `evaluate --benchmark-dir` is for the lead, once,
on the final bundle.

## Training, gates and evaluation

Batches of 256 are half clean, half positives, padded to the longest row
and bucketed by length; texts are cropped to the first 126 pieces. The
batch stream is an IterableDataset that yields whole batches (DataLoader
`batch_size=None`) and resumes from the step. AdamW (no decay on biases and
norms), lr 1e-4, linear warm-up and decay, bf16-mixed, gradient clip 1.0,
validation every 2,000 steps on a fixed set of 20,000 rows: held-out clean
rows with at least 120 per core language and romanised group, held-out real
positives and positives generated from held-out rows with a fixed seed.
ModelCheckpoint keeps the best `val_f1` (val loss, precision, recall and
FPR are logged too). Step counts come from the smoke run's measured speed
on an RTX 3090 (about 4.8 steps per second for both stages): stage 1 14,000
steps (about 50 minutes), stage 2 8,500 steps (about 30 minutes). After
stage 2 one temperature is fitted on the validation logits (NLL).

Gates (each stops the run with `FAILED`):

- prune: the pruned model makes the same decision as the unpruned one on at
  least 99.9 % of the validation rows and on at least 99.5 % of the rows of
  every core language; otherwise the next, larger `prune.tops` is tried
  (20k, 40k, 80k, then the whole vocabulary). Kept pieces: every piece seen
  in 2M training rows, 500k rows of the training stream and every real
  positive, the `top` most likely pieces, single characters, byte fallback
  and specials.
- bundle: `reference.py` on the int8 bundle and the pruned PyTorch model
  agree on at least 99 % of 5,000 validation decisions.

`evaluate` scores through `reference.py`, one thread, one text per call, and
writes `runs/<name>/report.json`: validation precision, recall, FPR and F1
overall, per core language and romanised group, per role, per generator and
real source, per augmentation; both models' validation numbers; the
held-out real checks (PAN-WVC-10 recall on junk and FPR on regular edits,
pdf-text-quality-bench precision, recall and FPR, the ftfy score
distribution); the `expectations.jsonl` pass rate (overall and per
language) with the failing rows; ms per text; file sizes; pruning and int8
agreement; the shares of real positives. `evaluate --benchmark-dir DIR`
adds benchmark A's capture rate and B's precision, recall and FPR overall
and per language (loaders mirror `paper/scripts/benchmark/data.py`, keeping
every language of B).

## The linear n-gram model

`pygarble_training/linear.py` trains the linear character n-gram classifier
of the package's `ngram_classifier` strategy on the CPU, from the same data
build and validation set:

```
PYTHON=.venv/bin/python bash scripts/run_linear.sh configs/linear.yaml
```

It materialises `linear.rows` rows with a fixed seed exactly as the batch
stream draws them (clean rows, half augmented; generated and real
positives at the shares and caps of `train.real`), hashes them with
`linear.buckets` (the pure-Python reference of the scoring definition:
NFKC, lower case, digits to 0, whitespace collapsed, binary crc32 buckets
of character 1- to 5-grams, rows scaled by 1 / sqrt(|S|)) in
`linear.workers` processes, and fits plain logistic regression and NB-SVM
(features scaled by the log-count ratio, folded into the weights after
the fit) with scikit-learn at 18, 20 and 22 bits. The method with the
better validation F1 is kept, and the smallest width within 0.3 F1 points
of its best is shipped. One Platt fit on the validation logits goes into
`scale` and `bias`; the weights are quantised to int8 (one scale, the clip
percentile with the best agreement) and the run fails unless 99.5 % of
validation decisions match the float model. Outputs in `runs/<name>/`:
`ngram_classifier.bin` (`2**bits` signed bytes), `ngram_classifier.json`
(the fits, Platt and quantisation in `training` and `metrics`),
`shares.json`, `report.json` (evaluate.py through `linear.Scorer`, the same
tables as the transformer), `run.log` and `DONE` or `FAILED`. Features are
cached under `linear.cache_dir`, in directories named by a hash of the
settings they depend on (`cache_key`): a changed setting builds new ones.

### Linear v3: a large clean corpus, fitted out of core

```
PYTHON=/workspace/venv-linear/bin/python bash scripts/run_linear_v3.sh configs/linear_v3.yaml
```

The same model (NB-SVM over the contract's features, Platt, int8) on a
much larger clean side. `corpus.py` builds the corpus of `corpus` in the
config: Leipzig Corpora Collection sentence files (CC BY, read from the
2024 Wayback copy of its terms page; not verified against the live page,
which blocks automated fetches), Wikipedia
20231101 (CC BY-SA 3.0 / GFDL), FineWeb sample-10BT and FineWeb-2
(ODC-By 1.0), split into sentences, under the benchmark and validation
exclusion of `build_data` (a source with more than five distinctive
benchmark matches is dropped whole). OpenSubtitles was not used: its
licence is not permissive. For the generalisation check one genre per
core language is held out of training entirely: Leipzig news (Thai, which
has no Leipzig corpus: Wikipedia); `CORPUS/eval/heldout.jsonl` holds its
rows and `CORPUS/eval/indist.jsonl` hash-held-out rows of the training
sources. `CORPUS/manifest.json` lists every source with licence, language,
genre and rows.

`linear_v3.py` cuts the corpus into chunks (a slice of every source each),
adds rows of the v1/v2 store, the v2 standalone frequent-token rows and
augmentations, and one positive per clean row of the same language
(generated from a per-language context of the chunk, or real). Every drawn
row (augmented, standalone, generated, real) equal to a benchmark text is
redrawn and counted (`benchmark_redrawn` in the metadata and report);
validation rows equal to a benchmark text are left out of selection and
calibration. Pass 1 writes the chunks and counts the per-bucket class
statistics exactly at 20, 22 and 24 bits (`ngram_fast.bucket_matrix`, a
vectorised implementation of `linear.buckets`, tested equal); pass 2 fits
`SGDClassifier` (log loss, averaged) with `partial_fit` over the chunks in
shuffled order, one process per width, alpha = c / rows with c from a
short pilot. The smallest width within 0.3 F1 points of the best is
shipped.

Rebuilding the corpus: `run_linear_v3.sh` runs `corpus.py` first (or
`python -m pygarble_training.corpus configs/linear_v3.yaml --exclude-texts
BENCHMARK_FILES...`); it needs the finished data build (`data/full`:
validation set, held-out store, real checks) and the benchmark files as
paths. Leipzig files are downloaded to `corpus.raw_dir` and deleted once
read; Hub sources are read anonymously by row group. A rerun skips every
source whose shard has `stats.json`, so an interrupted build resumes;
chunk files, counts, pilot and fits of the model are kept and reused as
long as the settings they depend on are unchanged.

The fitted v3 (2026-12-04, shared box, 6 to 8 processes): corpus 83.2M
training rows (English 15.8M, every other core language 2.5M to 3.4M;
Leipzig 34.2M, Wikipedia 16.9M, FineWeb 10.4M, FineWeb-2 21.8M; held-out
news 6.9M; no source dropped, 115 benchmark-equal rows and 12,623
validation-equal rows removed), built in about 29 minutes. The fit used a
stratified subsample (`linear.max_rows_per_lang`: 660k rows per core
language, 4.75M English: 19.9M corpus rows, 24.9M clean rows with the
store and standalone rows, 49.8M rows with positives, 499 chunks): pass 1
1,950 s, pilot 61 s (c = 0.03, alpha 6.0e-10), SGD 1,641 s at 22 bits
only (`linear.fit_bits: [22]`; the 20 and 24 bit fits were not run).
Redrawn because they equalled a benchmark text: 82,544 generated
positives, 6,087 augmentations, 5,822 standalone rows; 32 validation rows
equal to a benchmark text were left out of the Platt fit. Real positives
are 2.1 percent of positives (every source at the 20x upsample cap). `--compare` scores v1, v2 and v3 on the validation set, the
short-token slice and the held-out genre per language (`compare.json`).

## The subword model (large clean corpus)

`pygarble_training/bigfit.py` fits the subword classifier of
PIECE-CONTRACT.md (`subword.py`: the feature function, a batch encoder
checked against it, the scorer) out of core on the large clean corpus
(`bigcorpus.py`, `/workspace/bigcorpus` on the box):

```
PYTHON=/workspace/venv-linear/bin/python THREADS=12 \
  bash scripts/run_bigfit.sh configs/subword.yaml
```

One streaming pass over every training shard (held-out source of each
language and every 1000th line left out) plus the clean store, with
standalone rows, augmentation and one positive per clean row (real or
generated from the chunk's own language), counts the exact per-feature
class statistics for the log-count ratio and keeps a uniform sample, for
every tokenizer at once (XLM-R, mmBERT-small and XLM-R pruned to 100k,
50k and 25k pieces). NB-SVM fits: LogisticRegression on the sample, and
SGDClassifier (log loss, partial_fit over shuffled chunks of a second
pass) on one variant for comparison. The shipped variant is calibrated
(Platt), quantised to int8 (99.5 % agreement gate) and written to
`runs/subword/` with `bigfit.json` (every fit), `report.json`
(evaluate.py: validation, short-token slice, held-out-source FPR per core
language next to in-distribution FPR, also for linear v1 and v2,
expectations, held-out real sets, speed, sizes, resident memory).

## Tests

`make test-training` from the repository root (torch-free, run by CI): generators are deterministic for a
seed and respect the policy; the window and scoring logic of
`reference.py`; the CER rule of the real sources; the real-positive share
caps; benchmark exclusion and the `--benchmark-dir` report on the fake
directory.
