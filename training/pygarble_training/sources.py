"""The clean-text sources: where each comes from, its licence, its role and
how rows are cut from its records.

Roles: informal (informal English, tweets included), prose (English prose),
short (short answers, queries and utterances), multilingual (other languages
and scripts), hardneg (names, titles, places, products, code, identifiers).

Every source was checked by streaming a sample on 2026-12-04 (ids and field
names below are the ones seen then). Downloads are anonymous: build_data sets
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 and passes token=False.
"""

import csv
import io
import os
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

from . import generators

WIKI_LANGS = (
    "ar bn de el es fa fi fr he hi hu id it ja ko nl pl pt ru sv sw ta th tr "
    "uk ur vi zh"
).split()
GEONAMES = "https://download.geonames.org/export/dump/cities500.zip"
WS = re.compile(r"\s+")
SENT = re.compile(r"(?<=[.!?。！？])\s+")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f�]")
MAX_CHARS = 1000


@dataclass
class Source:
    id: str
    licence: str
    url: str
    role: str
    extract: Callable
    repo: Optional[str] = None
    config: Optional[str] = None
    splits: Tuple[str, ...] = ("train",)
    lang: str = "en"
    data_files: Optional[str] = None  # parquet files instead of a repo
    kind: str = "hf"  # hf, geonames, synthetic
    note: str = ""
    extra: dict = field(default_factory=dict)


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = CONTROL.sub(" ", text)
    return WS.sub(" ", text).strip()


def paragraphs(text, lo=20, hi=600):
    """Paragraphs of a document; long ones split into sentence groups."""
    for para in (text or "").split("\n"):
        para = clean_text(para)
        if len(para) < lo:
            continue
        if len(para) <= hi:
            yield para
            continue
        chunk = ""
        for sent in SENT.split(para):
            if chunk and len(chunk) + len(sent) > 400:
                yield chunk
                chunk = ""
            chunk = f"{chunk} {sent}".strip()
        if len(chunk) >= lo:
            yield chunk[:hi]


# Each extractor maps one record to (text, role, lang) tuples; role None
# means the source's role, lang None the source's language.


def field_(*names):
    def extract(rec, src):
        for n in names:
            yield rec.get(n), None, None

    return extract


def prose(name="text"):
    def extract(rec, src):
        for p in paragraphs(rec.get(name)):
            yield p, None, None

    return extract


def wiki(rec, src):
    role = "prose" if src.lang == "en" else "multilingual"
    yield rec.get("title"), "hardneg", None
    for p in paragraphs(rec.get("text")):
        yield p, role, None


def amazon(rec, src):
    yield rec.get("title"), None, None
    yield rec.get("content"), None, None


NAMES = ("Alex", "Sam", "Maria", "Jordan", "Priya", "Chen", "Omar", "Kate")


def go_emotions(rec, src):
    text = rec.get("text") or ""
    name = NAMES[sum(map(ord, text)) % len(NAMES)]
    yield text.replace("[NAME]", name).replace(
        "[RELIGION]", "faith"
    ), None, None


def hatexplain(rec, src):
    tokens = rec.get("post_tokens") or []
    yield " ".join(t if t != "<user>" else "@user" for t in tokens), None, None


def tweet_qa(rec, src):
    yield rec.get("Tweet"), "informal", None
    yield rec.get("Question"), "short", None
    for a in rec.get("Answer") or []:
        yield a, "short", None


def squad(rec, src):
    yield rec.get("question"), None, None
    for a in (rec.get("answers") or {}).get("text", [])[:1]:
        yield a, None, None


def dolly(rec, src):
    yield rec.get("instruction"), None, None
    resp = rec.get("response") or ""
    if len(resp) <= 200:
        yield resp, None, None


def oasst(rec, src):
    lang = (rec.get("lang") or "").split("-")[0] or "und"
    text = rec.get("text")
    if lang != "en":
        yield text, "multilingual", lang
    elif rec.get("role") == "prompter":
        yield text, "short", "en"
    else:
        yield text, "prose", "en"


def massive(rec, src):
    lang = rec.get("lang") or "und"
    if lang.split("-")[0] == "en":
        yield rec.get("text"), "short", "en"
    else:
        yield rec.get("text"), "multilingual", lang


def code_lines(*names):
    def extract(rec, src):
        for n in names:
            text = rec.get(n) or ""
            text = text.replace("```python", "").replace("```", "")
            for line in text.split("\n"):
                line = line.strip()
                if 4 <= len(line) <= 200 and not line.startswith(('"""',)):
                    yield line, None, "code"

    return extract


S = [
    # informal English
    Source(
        "civil_comments",
        "CC0-1.0",
        "https://huggingface.co/datasets/google/civil_comments",
        "informal",
        field_("text"),
        "google/civil_comments",
        splits=("train", "validation", "test"),
    ),
    Source(
        "amazon_polarity",
        "Apache-2.0",
        "https://huggingface.co/datasets/fancyzhx/amazon_polarity",
        "informal",
        amazon,
        "fancyzhx/amazon_polarity",
    ),
    Source(
        "go_emotions",
        "Apache-2.0",
        "https://huggingface.co/datasets/google-research-datasets/go_emotions",
        "informal",
        go_emotions,
        "google-research-datasets/go_emotions",
        "simplified",
        splits=("train", "validation", "test"),
        note="Reddit comments",
    ),
    Source(
        "measuring_hate_speech",
        "CC-BY-4.0",
        "https://huggingface.co/datasets/ucberkeley-dlab/"
        "measuring-hate-speech",
        "informal",
        field_("text"),
        "ucberkeley-dlab/measuring-hate-speech",
        note="YouTube, Reddit and Twitter comments; one row per annotation, "
        "deduplicated",
    ),
    Source(
        "hatexplain",
        "CC-BY-4.0",
        "https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain",
        "informal",
        hatexplain,
        data_files="hf://datasets/Hate-speech-CNERG/hatexplain@"
        "refs%2Fconvert%2Fparquet/plain_text/*/*.parquet",
        note="tweets and Gab posts (the parquet conversion; the repo is a "
        "loading script)",
    ),
    Source(
        "financial_tweets",
        "MIT",
        "https://huggingface.co/datasets/TimKoornstra/"
        "financial-tweets-sentiment",
        "informal",
        field_("tweet"),
        "TimKoornstra/financial-tweets-sentiment",
    ),
    Source(
        "tweet_qa",
        "CC-BY-SA-4.0",
        "https://huggingface.co/datasets/ucsbnlp/tweet_qa",
        "informal",
        tweet_qa,
        "ucsbnlp/tweet_qa",
        splits=("train", "validation", "test"),
    ),
    # English prose
    Source(
        "fineweb_edu",
        "ODC-By-1.0",
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "prose",
        prose(),
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
    ),
    # short answers, queries, utterances
    Source(
        "gooaq",
        "Apache-2.0 (upstream allenai/gooaq; the mirror's card has "
        "no licence field)",
        "https://huggingface.co/datasets/sentence-transformers/gooaq",
        "short",
        field_("question"),
        "sentence-transformers/gooaq",
    ),
    Source(
        "squad",
        "CC-BY-SA-4.0",
        "https://huggingface.co/datasets/rajpurkar/squad",
        "short",
        squad,
        "rajpurkar/squad",
        splits=("train", "validation"),
    ),
    Source(
        "natural_questions",
        "CC-BY-SA-3.0 (upstream Natural Questions)",
        "https://huggingface.co/datasets/sentence-transformers/"
        "natural-questions",
        "short",
        field_("query"),
        "sentence-transformers/natural-questions",
    ),
    Source(
        "clinc_oos",
        "CC-BY-3.0",
        "https://huggingface.co/datasets/clinc/clinc_oos",
        "short",
        field_("text"),
        "clinc/clinc_oos",
        "plus",
        splits=("train", "validation", "test"),
    ),
    Source(
        "banking77",
        "CC-BY-4.0",
        "https://huggingface.co/datasets/PolyAI/banking77",
        "short",
        field_("text"),
        "PolyAI/banking77",
        splits=("train", "test"),
    ),
    Source(
        "dolly",
        "CC-BY-SA-3.0",
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        "short",
        dolly,
        "databricks/databricks-dolly-15k",
    ),
    Source(
        "oasst1",
        "Apache-2.0",
        "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "short",
        oasst,
        "OpenAssistant/oasst1",
        splits=("train", "validation"),
        lang="mul",
    ),
    Source(
        "massive",
        "CC-BY-4.0 (upstream AmazonScience/massive; this mirror is "
        "tagged Apache-2.0)",
        "https://huggingface.co/datasets/mteb/amazon_massive_intent",
        "multilingual",
        massive,
        "mteb/amazon_massive_intent",
        splits=("train", "validation", "test"),
        lang="mul",
        note="51 locales; capped per language",
    ),
    # hard negatives
    Source(
        "geonames",
        "CC-BY-4.0",
        GEONAMES,
        "hardneg",
        None,
        kind="geonames",
        lang="mul",
        note="place names, ASCII names and alternate names of "
        "places with 500+ people",
    ),
    Source(
        "code_alpaca",
        "CC-BY-4.0",
        "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k",
        "hardneg",
        code_lines("output"),
        "sahil2801/CodeAlpaca-20k",
        lang="code",
    ),
    Source(
        "self_oss_instruct",
        "ODC-By-1.0",
        "https://huggingface.co/datasets/bigcode/"
        "self-oss-instruct-sc2-exec-filter-50k",
        "hardneg",
        code_lines("seed", "response"),
        "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        lang="code",
    ),
    Source(
        "synthetic",
        "generated (this repository)",
        "",
        "hardneg",
        None,
        kind="synthetic",
        note="generators.hard_negative: products, codes, "
        "handles, URLs, emails, phones, dates, addresses, numbers, acronyms, "
        "names, bare machine tokens, short answers, laughter, emoji",
    ),
]
for _lang in ["en"] + WIKI_LANGS:
    S.append(
        Source(
            f"wiki_{_lang}",
            "CC-BY-SA-3.0 / GFDL",
            "https://huggingface.co/datasets/wikimedia/wikipedia",
            "prose" if _lang == "en" else "multilingual",
            wiki,
            "wikimedia/wikipedia",
            f"20231101.{_lang}",
            lang=_lang,
            note="paragraphs, and article titles as hard negatives",
        )
    )
SOURCES = {s.id: s for s in S}


def records(src):
    """Records of an hf source, streamed (no local dataset cache)."""
    from datasets import load_dataset

    if src.data_files:
        yield from load_dataset(
            "parquet",
            data_files=src.data_files,
            split="train",
            streaming=True,
            token=False,
        )
        return
    for split in src.splits:
        yield from load_dataset(
            src.repo, src.config, split=split, streaming=True, token=False
        )


def geonames_rows(src, raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, os.path.basename(src.url))
    if not os.path.exists(path):
        urllib.request.urlretrieve(src.url, path + ".part")
        os.replace(path + ".part", path)
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        data = io.TextIOWrapper(z.open(name), encoding="utf-8")
        for row in csv.reader(data, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 4:
                continue
            yield row[1], None, None
            yield row[2], None, None
            for alt in row[3].split(","):
                yield alt, None, None


def synthetic_rows(seed):
    rng = random.Random(f"{seed}:synthetic")
    while True:
        text, _kind = generators.hard_negative(rng)
        yield text, None, None


def rows(src, raw_dir, seed):
    """(text, role, lang) of a source, cleaned, in source order."""
    if src.kind == "geonames":
        it = geonames_rows(src, raw_dir)
    elif src.kind == "synthetic":
        it = synthetic_rows(seed)
    else:
        it = (t for rec in records(src) for t in src.extract(rec, src))
    for text, role, lang in it:
        text = clean_text(text)
        if 1 <= len(text) <= MAX_CHARS:
            yield text, role or src.role, lang or src.lang
