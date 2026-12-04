"""The clean-text sources: where each comes from, its licence, its role and
how rows are cut from its records.

Roles: informal (informal English, tweets included), prose (English prose),
short (short answers, queries and utterances), multilingual (other languages
and scripts), hardneg (names, titles, places, products, code, identifiers).
The language of each row is its third field (ISO 639-1 where one exists;
`<lang>-Latn` for romanised text of a non-Latin language).

Every source was checked by streaming a sample on 2026-12-04 (ids and field
names below are the ones seen then). Downloads are anonymous: build_data sets
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 and passes token=False.
"""

import bz2
import csv
import io
import os
import random
import re
import tarfile
import urllib.error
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
# --- multilingual and romanised sources (added 2026-12-04) -----------------
# Language tags are ISO 639-1 where one exists; romanised text of a
# language with another native script is tagged `<lang>-Latn` (hi-Latn,
# ar-Latn, zh-Latn, ...). Rows not in English keep the role multilingual,
# as the wiki and MASSIVE rows do; English rows keep their own role.

ISO3 = {
    "eng": "en",
    "spa": "es",
    "fra": "fr",
    "deu": "de",
    "por": "pt",
    "ita": "it",
    "nld": "nl",
    "rus": "ru",
    "ukr": "uk",
    "pol": "pl",
    "tur": "tr",
    "ara": "ar",
    "arb": "ar",
    "ary": "ar",
    "ars": "ar",
    "acq": "ar",
    "arz": "ar",
    "apc": "ar",
    "ajp": "ar",
    "acm": "ar",
    "aeb": "ar",
    "pes": "fa",
    "fas": "fa",
    "prs": "fa",
    "heb": "he",
    "hin": "hi",
    "ben": "bn",
    "tam": "ta",
    "urd": "ur",
    "cmn": "zh",
    "zho": "zh",
    "yue": "yue",
    "jpn": "ja",
    "kor": "ko",
    "tha": "th",
    "vie": "vi",
    "ind": "id",
    "ell": "el",
    "swe": "sv",
    "fin": "fi",
    "hun": "hu",
    "ces": "cs",
    "ron": "ro",
    "dan": "da",
    "nor": "no",
    "nob": "no",
    "bul": "bg",
    "srp": "sr",
    "hrv": "hr",
    "tel": "te",
    "mar": "mr",
    "guj": "gu",
    "pan": "pa",
    "kan": "kn",
    "mal": "ml",
    "npi": "ne",
    "nep": "ne",
    "zsm": "ms",
    "msa": "ms",
    "swh": "sw",
    "swa": "sw",
    "tgl": "tl",
    "fil": "tl",
    "kat": "ka",
    "hye": "hy",
    "cat": "ca",
    "eus": "eu",
    "glg": "gl",
    "lit": "lt",
    "lav": "lv",
    "est": "et",
    "slk": "sk",
    "slv": "sl",
    "bel": "be",
    "kaz": "kk",
    "uzb": "uz",
    "aze": "az",
    "amh": "am",
    "som": "so",
    "hau": "ha",
    "yor": "yo",
    "ibo": "ig",
    "zul": "zu",
    "afr": "af",
    "isl": "is",
    "gle": "ga",
    "cym": "cy",
    "epo": "eo",
    "sin": "si",
    "kir": "ky",
    "sna": "sn",
    "wol": "wo",
    "pbt": "ps",
    "plt": "mg",
}
TWEET_LANGS = {
    "arabic": "ar",
    "english": "en",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "italian": "it",
    "portuguese": "pt",
    "spanish": "es",
}
NON_LATIN = set(
    "ru uk bg sr el ar fa ur he hi mr ne bn ta te gu pa kn ml si sd zh yue "
    "ja ko th ka hy am kk be".split()
)


def lang2(code):
    code = (code or "").strip().lower().replace("-", "_")
    base = code.split("_")[0]
    return ISO3.get(base, base) or "und"


def tag(text, lang):
    """`lang`, or `lang-Latn` for romanised text of a non-Latin language."""
    if lang in NON_LATIN and text and generators.is_latin(text):
        return f"{lang}-Latn"
    return lang


def role_of(lang, english_role):
    return english_role if lang == "en" else "multilingual"


def aya(rec, src):
    lang = lang2(rec.get("language_code"))
    text = rec.get("inputs") or ""
    yield text, role_of(lang, "short"), tag(text, lang)
    for p in list(paragraphs(rec.get("targets")))[:3]:
        yield p, role_of(lang, "prose"), tag(p, lang)


def mkqa(rec, src):
    queries = rec.get("queries") or {}
    for code in sorted(queries):
        lang = lang2(code)
        text = queries[code]
        # non-Latin queries often keep English names: code-switched, so
        # the language stays as given rather than tagged romanised
        yield text, role_of(lang, "short"), lang


def tweets_ml(rec, src):
    lang = TWEET_LANGS.get((rec.get("lang") or "").lower(), "und")
    text = rec.get("text") or ""
    yield text, role_of(lang, "informal"), tag(text, lang)


def dakshina(rec, src):
    lang = src.lang
    yield rec.get("native"), None, lang
    yield rec.get("romanized"), None, f"{lang}-Latn"


def hinglish_dog(rec, src):
    tr = rec.get("translation") or {}
    yield tr.get("hi_en"), "multilingual", "hi-Latn"
    yield tr.get("en"), "informal", "en"


def tanglish(rec, src):
    yield rec.get("text"), None, "ta-Latn"


def fineweb2(rec, src):
    base = src.lang.split("-")[0]
    for p in paragraphs(rec.get("text")):
        yield p, None, tag(p, base)


# Tatoeba: per-language sentence exports (CC BY 2.0 FR), downloaded whole
# (one bz2 file per language) and read round-robin so a per-language cap
# fills every language.
TATOEBA = "https://downloads.tatoeba.org/exports/"
TATOEBA_LANGS = (
    "eng spa fra deu por ita nld rus ukr pol tur ara pes heb hin ben tam urd "
    "cmn jpn kor tha vie ind ell swe fin hun ces ron bul ukr"
).split()
TATOEBA_LANGS = tuple(dict.fromkeys(TATOEBA_LANGS))

S += [
    Source(
        "aya",
        "Apache-2.0",
        "https://huggingface.co/datasets/CohereLabs/aya_dataset",
        "multilingual",
        aya,
        data_files="hf://datasets/CohereLabs/aya_dataset/data/"
        "train-*.parquet",
        lang="mul",
        note="human-written prompts and answers, 65 languages",
    ),
    Source(
        "mkqa",
        "CC-BY-3.0",
        "https://huggingface.co/datasets/apple/mkqa",
        "multilingual",
        mkqa,
        data_files="hf://datasets/apple/mkqa@refs%2Fconvert%2Fparquet/"
        "mkqa/train/0000.parquet",
        lang="mul",
        note="10k open-domain questions in 26 languages (the parquet "
        "conversion; the repo is a loading script)",
    ),
    Source(
        "tweets_ml",
        "CC-BY-3.0 (as tagged on the mteb mirror of "
        "cardiffnlp/tweet_sentiment_multilingual)",
        "https://huggingface.co/datasets/mteb/tweet_sentiment_multilingual",
        "multilingual",
        tweets_ml,
        data_files="hf://datasets/mteb/tweet_sentiment_multilingual/data/"
        "*.parquet",
        lang="mul",
        note="tweets in ar, de, en, es, fr, hi, it, pt",
    ),
    Source(
        "hinglish_dog",
        "CC-BY-SA-3.0 / GFDL",
        "https://huggingface.co/datasets/festvox/cmu_hinglish_dog",
        "multilingual",
        hinglish_dog,
        data_files="hf://datasets/festvox/cmu_hinglish_dog/data/*.parquet",
        lang="hi-Latn",
        note="Hinglish (romanised, code-switched) chat turns with their "
        "English originals",
    ),
    Source(
        "tanglish",
        "CC-BY-4.0",
        "https://huggingface.co/datasets/vishnu-n/Tanglish-Corpus-185k",
        "multilingual",
        tanglish,
        data_files="hf://datasets/vishnu-n/Tanglish-Corpus-185k/"
        "tanglish_corpus.jsonl",
        lang="ta-Latn",
        note="romanised, code-switched Tamil Reddit comments",
        extra={"format": "json"},
    ),
    Source(
        "tatoeba",
        "CC-BY-2.0-FR",
        "https://tatoeba.org/en/downloads",
        "multilingual",
        None,
        kind="tatoeba",
        lang="mul",
        note="short sentences, round-robin over "
        f"{len(TATOEBA_LANGS)} languages; English rows are role short",
    ),
]
for _lang in "bn gu hi kn ml mr pa sd si ta te ur".split():
    S.append(
        Source(
            f"dakshina_{_lang}",
            "CC-BY-SA-4.0 (upstream google-research-datasets/dakshina)",
            "https://huggingface.co/datasets/Anvesh-Lankala/"
            "Copy_Dakshina_Google_research_dataset",
            "multilingual",
            dakshina,
            data_files="hf://datasets/Anvesh-Lankala/"
            f"Copy_Dakshina_Google_research_dataset/data/{_lang}-*.parquet",
            lang=_lang,
            note="Wikipedia sentences and their manual romanisation "
            f"({_lang} and {_lang}-Latn)",
        )
    )
# FineWeb-2 web text (ODC-By-1.0): the romanised configs are real
# romanised writing (Hinglish, Arabizi, Roman Urdu, ...).
FINEWEB2 = {
    "hi-Latn": "hin_Latn",
    "ur-Latn": "urd_Latn",
    "bn-Latn": "ben_Latn",
    "ta-Latn": "tam_Latn",
    "ar-Latn": "arb_Latn",
    "te-Latn": "tel_Latn",
    "mr-Latn": "mar_Latn",
}
for _lang, _cfg in FINEWEB2.items():
    S.append(
        Source(
            f"fineweb2_{_cfg.lower()}",
            "ODC-By-1.0",
            "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
            "multilingual",
            fineweb2,
            data_files="hf://datasets/HuggingFaceFW/fineweb-2/data/"
            f"{_cfg}/train/*.parquet",
            lang=_lang,
            note=f"web paragraphs, config {_cfg}",
        )
    )


def _fetch(url, raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, url.rstrip("/").split("/")[-1])
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def _tatoeba_texts(path):
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                yield parts[2]


def _tatoeba_file(raw_dir, l3):
    try:
        return _fetch(
            f"{TATOEBA}per_language/{l3}/{l3}_sentences.tsv.bz2",
            os.path.join(raw_dir, "tatoeba"),
        )
    except urllib.error.HTTPError as e:  # no export for this language
        print(f"[tatoeba] {l3}: {e}", flush=True)
        return None


def tatoeba_rows(src, raw_dir):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:  # one file per language
        paths = list(
            pool.map(lambda l3: _tatoeba_file(raw_dir, l3), TATOEBA_LANGS)
        )
    its = [
        (lang2(l3), _tatoeba_texts(path))
        for l3, path in zip(TATOEBA_LANGS, paths)
        if path
    ]
    while its:
        for item in list(its):
            text = next(item[1], None)
            if text is None:
                its.remove(item)
                continue
            lang = item[0]
            yield text, role_of(lang, "short"), tag(text, lang)


TONE = re.compile("(?<=[a-z\u00fc])[1-6\u00b9\u00b2\u00b3\u2074-\u2076]")


def pinyin_rows(src, raw_dir):
    """Tatoeba's pinyin (cmn) and jyutping (yue) transcriptions; tone
    numbers dropped from most rows, the way people type pinyin."""
    path = _fetch(
        TATOEBA + "transcriptions.tar.bz2", os.path.join(raw_dir, "tatoeba")
    )
    with tarfile.open(path) as tar:
        member = [m for m in tar.getmembers() if m.name.endswith(".csv")][0]
        data = io.TextIOWrapper(tar.extractfile(member), encoding="utf-8")
        for line in data:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5 or parts[2] != "Latn":
                continue
            if parts[1] not in ("cmn", "yue"):
                continue
            text = parts[4].replace(" .", ".").replace(" ?", "?")
            text = text.replace(" ,", ",").replace(" !", "!")
            if int(parts[0]) % 10 < 7:
                text = TONE.sub("", text)
            yield text, None, lang2(parts[1]) + "-Latn"


TRANSLIT = {
    "а": ("a",),
    "б": ("b",),
    "в": ("v",),
    "г": ("g",),
    "д": ("d",),
    "е": ("e",),
    "ё": ("yo", "e", "jo"),
    "ж": ("zh", "j"),
    "з": ("z",),
    "и": ("i",),
    "й": ("y", "i", "j"),
    "к": ("k",),
    "л": ("l",),
    "м": ("m",),
    "н": ("n",),
    "о": ("o",),
    "п": ("p",),
    "р": ("r",),
    "с": ("s",),
    "т": ("t",),
    "у": ("u",),
    "ф": ("f",),
    "х": ("h", "kh", "x"),
    "ц": ("ts", "c"),
    "ч": ("ch",),
    "ш": ("sh",),
    "щ": ("sch", "shch"),
    "ъ": ("",),
    "ы": ("y",),
    "ь": ("", "'"),
    "э": ("e",),
    "ю": ("yu", "ju"),
    "я": ("ya", "ja"),
}


def translit(text, variant):
    """Russian in Latin letters the informal way ("translit"); `variant`
    picks one spelling for each letter that has several."""
    out = []
    for c in text:
        opts = TRANSLIT.get(c.lower())
        if opts is None:
            out.append(c)
            continue
        t = opts[variant % len(opts)]
        out.append(t.capitalize() if c.isupper() else t)
    return "".join(out)


def translit_rows(src, raw_dir):
    """Russian Tatoeba sentences written in translit (rule-romanised real
    sentences, word boundaries kept)."""
    for i, text in enumerate(_tatoeba_texts(_tatoeba_file(raw_dir, "rus"))):
        yield translit(text, i % 6), None, "ru-Latn"


S += [
    Source(
        "tatoeba_pinyin",
        "CC-BY-2.0-FR",
        "https://tatoeba.org/en/downloads",
        "multilingual",
        None,
        kind="pinyin",
        lang="zh-Latn",
        note="Tatoeba's pinyin (zh-Latn) and jyutping (yue-Latn) "
        "transcriptions",
    ),
    Source(
        "translit_ru",
        "CC-BY-2.0-FR",
        "https://tatoeba.org/en/downloads",
        "multilingual",
        None,
        kind="translit",
        lang="ru-Latn",
        note="Russian Tatoeba sentences rule-romanised (translit); derived, "
        "not typed that way by the authors",
    ),
]
KINDS = {
    "tatoeba": tatoeba_rows,
    "pinyin": pinyin_rows,
    "translit": translit_rows,
}

SOURCES = {s.id: s for s in S}


def records(src):
    """Records of an hf source, streamed (no local dataset cache)."""
    from datasets import load_dataset

    if src.data_files:
        yield from load_dataset(
            src.extra.get("format", "parquet"),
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
    elif src.kind in KINDS:
        it = KINDS[src.kind](src, raw_dir)
    else:
        it = (t for rec in records(src) for t in src.extract(rec, src))
    for text, role, lang in it:
        text = clean_text(text)
        if 1 <= len(text) <= MAX_CHARS:
            yield text, role or src.role, lang or src.lang
