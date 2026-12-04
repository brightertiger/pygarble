"""Standalone frequent tokens: a clean augmentation built from the clean store.

Ordinary short texts ('ok', 'idk', 'FYI ASAP', 'pleeeease', 'ありがとう')
are clean, but frequent tokens rarely make a row on their own in the
corpus, so a model learns them only inside sentences. These rows put them
alone and in short runs.

Tables (`build_tables`, once per clean store, deterministic, JSON):
- every core language and romanised group (<lang>-Latn): its `top` most
  frequent tokens. Spaced scripts: whitespace-split tokens with edge
  punctuation stripped, 2 to 24 characters of letters and marks (inner
  ' - . allowed), counted case-insensitively, shown in their most frequent
  surface form. Unspaced scripts (zh, ja, th): runs of Han, kana or Thai
  characters (split at anything else: punctuation, spaces, Latin, digits);
  half the table is the most frequent whole runs of 1 to 8 characters
  (short utterances such as 谢谢, ありがとう, สวัสดี), the other half the
  most frequent character 2- to 4-grams inside runs, never starting on or
  cut before a combining mark (Thai: nor starting on a following vowel or
  ending on a leading vowel).
  A table with fewer than `min_table` tokens is left out (romanised groups
  with a handful of rows).
- caps: all-caps tokens of 2 to 6 letters seen at least `caps_min` times in
  the whole store.
- held out for validation, never drawn in training: tokens ranked top + 1
  to top + `valid` (a table smaller than that gives its last tenth
  instead) and caps tokens seen `caps_valid_min` to caps_min - 1 times.

Rows (`Standalone.draw`): one frequent token, 2 to 4 of one language, one
caps token, 2 to 5 caps tokens, or an elongated frequent token (one letter
repeated 3 to 6 times; alone or among 2 to 4 tokens). Language: a core
language 70 percent of the time, a romanised group 30 percent, uniform
within each.
"""

import collections
import json
import os
import random
import unicodedata

import numpy as np

from . import CORE_LANGS, data_dir, resolve
from .generators import char_script

UNSPACED = ("zh", "ja", "th")
UNSPACED_SCRIPTS = ("han", "kana", "thai")
INNER = "'’-."
KINDS = (
    ("single", 0.35),
    ("sequence", 0.3),
    ("caps", 0.1),
    ("caps_sequence", 0.1),
    ("elongated", 0.15),
)
MAX_CHARS = 1000  # of each row, when counting


def _edge(c):
    return unicodedata.category(c)[0] in "PSZC"


def strip_token(tok):
    a, b = 0, len(tok)
    while a < b and _edge(tok[a]):
        a += 1
    while b > a and _edge(tok[b - 1]):
        b -= 1
    return tok[a:b]


def _wordlike(tok):
    letter = False
    for c in tok:
        cat = unicodedata.category(c)[0]
        if cat == "L":
            letter = True
        elif cat != "M" and c not in INNER:
            return False
    return letter


def is_caps(tok):
    return 2 <= len(tok) <= 6 and tok.isalpha() and tok.isupper()


def runs(text):
    """Maximal runs of Han, kana and Thai characters."""
    out, cur = [], []
    for c in text:
        if char_script(c) in UNSPACED_SCRIPTS:
            cur.append(c)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _mark(c):
    return unicodedata.category(c)[0] == "M"


THAI_FOLLOWING = "ะาำๅ"
THAI_LEADING = "เแโใไ"


def _ngrams(run, lo=2, hi=4):
    for n in range(lo, hi + 1):
        for i in range(len(run) - n + 1):
            if _mark(run[i]) or (i + n < len(run) and _mark(run[i + n])):
                continue
            if run[i] in THAI_FOLLOWING or run[i + n - 1] in THAI_LEADING:
                continue
            yield run[i : i + n]


def _count_chunk(job):
    from .dataset import Store

    path, a, b, langs = job
    store = Store(path)
    want = {i: x for i, x in enumerate(store.vocab["lang"]) if x in langs}
    lang_ids = np.asarray(store.lang[a:b])
    counts, caps = {}, collections.Counter()
    for j in range(b - a):
        text = store.text(a + j)[:MAX_CHARS]
        lang = want.get(int(lang_ids[j]))
        c = counts.setdefault(lang, collections.Counter()) if lang else None
        for raw in text.split():
            t = strip_token(raw)
            if is_caps(t):
                caps[t] += 1
            if c is not None and lang not in UNSPACED:
                if 2 <= len(t) <= 24 and _wordlike(t):
                    c[t] += 1
        if c is not None and lang in UNSPACED:
            for r in runs(text):
                if len(r) <= 8 and (lang != "th" or len(r) >= 2):
                    c[("s", r)] += 1
                c.update(("g", g) for g in _ngrams(r))
    return counts, caps


def _ranked(pairs, min_count):
    """[(count, token)] -> tokens by count (desc), then token."""
    keep = [(n, t) for n, t in pairs if n >= min_count]
    return [t for n, t in sorted(keep, key=lambda x: (-x[0], x[1]))]


def _split(toks, top, valid):
    if len(toks) >= top + valid:
        return toks[:top], toks[top : top + valid]
    k = len(toks) // 10
    return toks[: len(toks) - k], toks[len(toks) - k :]


def _spaced_table(counter, min_count):
    """Case-insensitive counts; the most frequent surface form shown."""
    total, best = collections.Counter(), {}
    for t, n in counter.items():
        k = t.lower()
        total[k] += n
        if k not in best or (n, t) > best[k]:
            best[k] = (n, t)
    return _ranked(((n, best[k][1]) for k, n in total.items()), min_count)


def build_tables(
    store_path,
    out_path,
    workers=4,
    top=3000,
    valid=300,
    caps_min=20,
    caps_valid_min=10,
    min_count=2,
    min_table=100,
    chunk=100_000,
):
    """Count the clean store once and write the token tables (JSON)."""
    from .dataset import Store

    store = Store(store_path)
    langs = [x for x in store.vocab["lang"] if x in CORE_LANGS]
    langs += sorted(x for x in store.vocab["lang"] if x.endswith("-Latn"))
    jobs = [
        (store_path, a, min(a + chunk, len(store)), tuple(langs))
        for a in range(0, len(store), chunk)
    ]
    counts = collections.defaultdict(collections.Counter)
    caps = collections.Counter()
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.imap(_count_chunk, jobs)
            for c, k in parts:
                for lang, ctr in c.items():
                    counts[lang].update(ctr)
                caps.update(k)
    else:
        for job in jobs:
            c, k = _count_chunk(job)
            for lang, ctr in c.items():
                counts[lang].update(ctr)
            caps.update(k)
    tables = {}
    for lang in langs:
        ctr = counts.get(lang)
        if not ctr:
            continue
        if lang in UNSPACED:
            segs = _ranked(
                ((n, t[1]) for t, n in ctr.items() if t[0] == "s"), min_count
            )
            grams = _ranked(
                ((n, t[1]) for t, n in ctr.items() if t[0] == "g"), min_count
            )
            s_tr, s_va = _split(segs, top // 2, valid // 2)
            taken = set(segs)
            grams = [g for g in grams if g not in taken]
            g_tr, g_va = _split(grams, top - len(s_tr), valid - len(s_va))
            train, held = s_tr + g_tr, s_va + g_va
        else:
            train, held = _split(_spaced_table(ctr, min_count), top, valid)
        if len(train) + len(held) >= min_table:
            tables[lang] = {"train": train, "valid": held}
    caps_items = [(n, t) for t, n in caps.items()]
    out = {
        "format": 1,
        "params": {
            "top": top,
            "valid": valid,
            "caps_min": caps_min,
            "caps_valid_min": caps_valid_min,
            "min_count": min_count,
            "min_table": min_table,
            "rows": len(store),
        },
        "langs": tables,
        "caps": {
            "train": _ranked(caps_items, caps_min),
            "valid": _ranked(
                ((n, t) for n, t in caps_items if n < caps_min),
                caps_valid_min,
            )[:valid],
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path + ".part", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(out_path + ".part", out_path)
    return out


def tables_path(cfg):
    sa = cfg["train"].get("standalone") or {}
    if sa.get("tokens"):
        return resolve(sa["tokens"])
    return data_dir(cfg, "standalone_tokens.json")


def ensure_tables(cfg, workers=4):
    """The token tables of the config's store: built once, then reused.
    -> {"path", "p"} for Standalone, or None when train.standalone.share
    is 0."""
    sa = cfg["train"].get("standalone") or {}
    if not sa.get("share"):
        return None
    path = tables_path(cfg)
    if not os.path.exists(path):
        print(
            f"standalone: counting tokens of the store -> {path}", flush=True
        )
        build_tables(data_dir(cfg, "store"), path, workers=workers)
    return {"path": path, "p": float(sa["share"])}


def _recase(rng, text):
    r = rng.random()
    if r < 0.7:
        return text
    if r < 0.8:
        return text.lower()
    if r < 0.9:
        return text.title()
    return text.upper()


def elongate(rng, tok):
    """One letter repeated 3 to 6 times (the last letter half the time);
    never a letter that a combining mark follows."""
    ok = [
        i
        for i, c in enumerate(tok)
        if unicodedata.category(c)[0] == "L"
        and (i + 1 == len(tok) or not _mark(tok[i + 1]))
    ]
    if not ok:
        return tok
    i = ok[-1] if rng.random() < 0.5 else rng.choice(ok)
    return tok[:i] + tok[i] * rng.randint(3, 6) + tok[i + 1 :]


class Standalone:
    """Rows from the tables; `part` "train" or "valid" (held-out tokens).
    `p`: the share of clean rows replaced by these rows in training."""

    def __init__(self, path, p=0.0, part="train"):
        if isinstance(path, dict):
            tables = path
        else:
            with open(path, encoding="utf-8") as f:
                tables = json.load(f)
        self.p = p
        self.tok = {
            lang: t[part] for lang, t in tables["langs"].items() if t[part]
        }
        self.core = [x for x in CORE_LANGS if x in self.tok]
        self.roman = sorted(x for x in self.tok if x.endswith("-Latn"))
        self.caps = tables["caps"][part]
        self.kinds = [k for k, _ in KINDS]
        self.w = [w if "caps" not in k or self.caps else 0 for k, w in KINDS]

    def _lang(self, rng):
        if self.roman and (not self.core or rng.random() < 0.3):
            return rng.choice(self.roman)
        return rng.choice(self.core)

    @staticmethod
    def _join(rng, lang, toks):
        if lang in ("zh", "ja"):
            return ("" if rng.random() < 0.7 else " ").join(toks)
        if lang == "th" or rng.random() < 0.85:
            return " ".join(toks)
        return ", ".join(toks)

    def draw(self, rng):
        """-> (text, "standalone:<kind>", lang)."""
        kind = rng.choices(self.kinds, weights=self.w)[0]
        if kind == "caps":
            return rng.choice(self.caps), "standalone:caps", "und"
        if kind == "caps_sequence":
            toks = [rng.choice(self.caps) for _ in range(rng.randint(2, 5))]
            sep = rng.choices((" ", ", ", " / "), weights=(8, 1, 1))[0]
            return sep.join(toks), "standalone:caps_sequence", "und"
        lang = self._lang(rng)
        table = self.tok[lang]
        if kind == "single":
            return _recase(rng, rng.choice(table)), "standalone:single", lang
        toks = [rng.choice(table) for _ in range(rng.randint(2, 4))]
        if kind == "elongated":
            if rng.random() < 0.6:
                toks = toks[:1]
            k = rng.randrange(len(toks))
            toks[k] = elongate(rng, toks[k])
        return (
            _recase(rng, self._join(rng, lang, toks)),
            ("standalone:" + kind),
            lang,
        )


def valid_rows(path, n, seed):
    """n clean validation rows from the held-out tokens, own seed."""
    sa = Standalone(path, part="valid")
    rng = random.Random(f"{seed}:standalone:valid")
    out = []
    for _ in range(n):
        text, tag, lang = sa.draw(rng)
        out.append(
            {
                "text": text,
                "label": 0,
                "role": "standalone",
                "lang": lang,
                "source": "standalone",
                "tag": tag,
            }
        )
    return out
