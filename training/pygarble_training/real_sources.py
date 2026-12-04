"""Real-world gibberish and corrupted-text sources (SPEC-TRAIN-ADDENDUM 2, 4).

Each source yields rows {"text", "label", "lang", "kind", "cer"}: label 0
clean, 1 gibberish, None unlabelled. Sources with aligned pairs are labelled
by character error rate against the reference: under 0.10 clean, over 0.40
gibberish, in between dropped.

Every source was opened on the training box on 2026-12-04 (licence text,
field names and a sample checked then). Downloads are anonymous and cached
under raw_dir; nothing is downloaded twice.
"""

import csv
import difflib
import gzip
import io
import json
import os
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field

WS = re.compile(r"\s+")
WORD3 = re.compile(r"[^\W\d_]{3,}")
LETTER = re.compile(r"[^\W\d_]")
URLISH = re.compile(r"https?:|www\.|\.(com|org|net|html?)\b", re.I)
MARKUP = re.compile(r"\[\[|\]\]|\{\{|\}\}|\{\||\|\}|</?\w+[^>]*>|==|''|&\w+;")
CLEAN_CER = 0.10
GIB_CER = 0.40


@dataclass
class RealSource:
    id: str
    licence: str
    url: str
    langs: tuple
    use: str  # "train" or "holdout"
    note: str = ""
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- helpers


def cer_label(cer):
    """The addendum's rule: 0 under 0.10, 1 over 0.40, None in between."""
    if cer < CLEAN_CER:
        return 0
    if cer > GIB_CER:
        return 1
    return None


def levenshtein(a, b):
    """Edit distance by Hyyro's bit-parallel algorithm (Python big ints)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    m = len(a)
    full = (1 << m) - 1
    last = 1 << (m - 1)
    peq = {}
    for i, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    vp, vn, score = full, 0, m
    for ch in b:
        eq = peq.get(ch, 0)
        x = eq | vn
        d0 = ((((x & vp) + vp) & full) ^ vp) | x
        hn = vp & d0
        hp = (vn | ~(d0 | vp)) & full
        if hp & last:
            score += 1
        elif hn & last:
            score -= 1
        x = ((hp << 1) | 1) & full
        vn = x & d0
        vp = ((hn << 1) | ~(x | d0)) & full
    return score


def cer(hyp, ref):
    return levenshtein(hyp, ref) / max(1, len(ref))


def _ws(text):
    return WS.sub(" ", text or "").strip()


def _row(text, label, lang, kind, cer_=None):
    return {
        "text": text,
        "label": label,
        "lang": lang,
        "kind": kind,
        "cer": None if cer_ is None else round(float(cer_), 4),
    }


def _fetch(url, path):
    """Download url to path once (atomic rename); returns path."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "pygarble"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    return path


def _hf_file(repo, filename, raw_dir):
    """One file of a public HF dataset repo, anonymous, cached."""
    local = os.path.join(raw_dir, repo.replace("/", "__"))
    path = os.path.join(local, filename)
    if os.path.exists(path):
        return path
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo, filename, repo_type="dataset", token=False, local_dir=local
    )


def _caps(sid, max_rows):
    ex = REAL_SOURCES[sid].extra
    total = max_rows or ex.get("max_rows", 10**9)
    clean = min(total, ex.get("max_clean", total))
    return total, clean


# ------------------------------------------------------------ ICDAR 2019

ICDAR_URL = (
    "https://zenodo.org/api/records/3515403/files/"
    "ICDAR2019-POCR-ground-truth.zip/content"
)
# Only the CC BY / CC BY-SA / CC0 subcorpora (record description,
# "Licenses"). BG1, CZ1, DE2, EN1, ES1, FR2, SL1 are NC; FI1 not shared.
ICDAR_SUBS = {
    "DE1": "de",  # NZZ front pages, CC BY 4.0
    "DE3": "de",  # GT4Hist dta19, CC BY-SA 4.0
    "DE4": "la",  # GT4Hist Early Modern Latin, CC BY-SA 4.0
    "DE5": "de",  # GT4Hist Kallimachos, CC BY-SA 4.0
    "DE6": "de",  # GT4Hist RefCorpus-ENHG, CC BY-SA 4.0
    "DE7": "de",  # GT4Hist RIDGES-Fraktur, CC BY-SA 4.0
    "FR1": "fr",  # HIMANIS, CC0
    "FR3": "fr",  # RECEIPT, CC0
    "NL1": "nl",  # IMPACT KB, CC BY
    "PL1": "pl",  # IMPACT Polish National Library, CC BY
}
ICDAR_NORM = str.maketrans({"ſ": "s", "‐": "-", "⸗": "-"})


def known_share(text, known):
    """Share of a segment's tokens found in the document's reference."""
    toks = [_norm_tok(t) for t in text.split()]
    toks = [t for t in toks if t]
    return sum(t in known for t in toks) / max(1, len(toks))


def _icdar_segments(ocr, gs, rng, lo=5, hi=60):
    """Cut a char-aligned OCR/GS pair into token windows with their CER."""
    ocr = ocr.translate(ICDAR_NORM)
    gs = gs.translate(ICDAR_NORM)
    n = min(len(ocr), len(gs))
    bounds = [i for i in range(n) if gs[i] == " "] + [n]
    start, k = 0, 0
    while k < len(bounds):
        want = rng.randint(lo, hi)
        end_k = min(k + want - 1, len(bounds) - 1)
        if end_k - k + 1 < lo:
            break
        end = bounds[end_k]
        o, g = ocr[start:end], gs[start:end]
        start, k = end + 1, end_k + 1
        if "#" in g:
            continue
        ref_len = sum(1 for c in g if c != "@")
        if ref_len < 15:
            continue
        errs = sum(1 for a, b in zip(o, g) if a != b)
        text = _ws(o.replace("@", ""))
        if len(text) >= 10:
            yield text, errs / ref_len


def icdar2019(sid, raw_dir, vocab, seed, max_rows):
    total, clean_cap = _caps(sid, max_rows)
    path = _fetch(ICDAR_URL, os.path.join(raw_dir, "icdar2019", "gt.zip"))
    rng = random.Random(seed)
    z = zipfile.ZipFile(path)
    names = [
        n
        for n in z.namelist()
        if n.startswith("full_22M_without_Finnish/")
        and n.endswith(".txt")
        and n.split("/")[2] in ICDAR_SUBS
    ]
    rng.shuffle(names)
    n_pos = n_clean = 0
    for name in names:
        lang = ICDAR_SUBS[name.split("/")[2]]
        lines = z.read(name).decode("utf-8", "replace").split("\n")
        ocr = gs = None
        for line in lines:
            if line.startswith("[OCR_aligned]"):
                ocr = line[len("[OCR_aligned] ") :]
            elif line.startswith("[ GS_aligned]"):
                gs = line[len("[ GS_aligned] ") :]
        if not ocr or not gs:
            continue
        # A whole document this far off is misaligned (seen in PL1),
        # not just bad OCR: skip it.
        doc_ref = sum(1 for c in gs if c not in "@#")
        doc_err = sum(1 for a, b in zip(ocr, gs) if a != b and b != "#")
        if doc_err / max(1, doc_ref) > 0.7:
            continue
        known = {_norm_tok(t) for t in gs.replace("@", "").split()}
        for text, c in _icdar_segments(ocr, gs, rng):
            label = cer_label(c)
            # Local alignment drift gives a high CER on readable OCR: a
            # positive must be mostly tokens absent from the reference.
            if label == 1 and known_share(text, known) >= 0.6:
                continue
            if label is None or (label == 0 and n_clean >= clean_cap):
                continue
            n_pos += label
            n_clean += 1 - label
            yield _row(text, label, lang, "ocr", c)
            if n_pos + n_clean >= total:
                return


# ------------------------------------------------- PleIAs post-OCR (CC0)

PLEIAS_REPO = "PleIAs/Post-OCR-Correction"
PLEIAS_MAX_DOCS = 1500
PLEIAS_FILES = {
    "en": "ny_dlc_laceflower_ver01_1.parquet",
    "fr": "gallica_presse_1_1.parquet",
    "de": "german_pd_1_1.parquet",
    "it": "italian_pd_1_1.parquet",
}


def _norm_tok(t):
    return "".join(ch for ch in t.casefold() if ch.isalnum())


def _pleias_segments(ocr, cor, rng, lo=5, hi=60, win=3000, per_doc=3):
    """Segments of an OCR text with the matching corrected span.

    The corrected text is an LLM rewrite, not char-aligned: sample a few
    windows, align them word by word and cut segments between matched
    words, so both ends of a segment are anchored.
    """
    if not ocr or not cor or len(ocr) < 200:
        return
    ratio = len(cor) / len(ocr)
    for _ in range(per_doc):
        s = rng.randrange(0, max(1, len(ocr) - win))
        o_toks = ocr[s : s + win].split()[1:-1]
        cs = max(0, int(s * ratio) - 500)
        c_toks = cor[cs : int((s + win) * ratio) + 500].split()[1:-1]
        if len(o_toks) < 20 or len(c_toks) < 20:
            continue
        sm = difflib.SequenceMatcher(
            None,
            [_norm_tok(t) for t in o_toks],
            [_norm_tok(t) for t in c_toks],
            autojunk=False,
        )
        anchors = []
        for a, b, n in sm.get_matching_blocks():
            if n:
                anchors.append((a, b))
                anchors.append((a + n, b + n))
        if len(anchors) < 2:
            continue
        cur, want = anchors[0], rng.randint(lo, hi)
        for nxt in anchors[1:]:
            span = nxt[0] - cur[0]
            if span < want:
                continue
            if span <= hi:
                o = " ".join(o_toks[cur[0] : nxt[0]])
                c = " ".join(c_toks[cur[1] : nxt[1]])
                # An LLM that dropped or invented a passage is not an OCR
                # error rate: keep only spans of similar length.
                if 0.5 <= len(c) / max(1, len(o)) <= 2.0 and len(o) >= 20:
                    yield o, cer(o.casefold(), c.casefold())
            cur, want = nxt, rng.randint(lo, hi)


def pleias(sid, raw_dir, vocab, seed, max_rows):
    import pyarrow.parquet as pq

    total, clean_cap = _caps(sid, max_rows)
    per_lang, per_clean = total // len(PLEIAS_FILES), clean_cap // 4
    rng = random.Random(seed)
    for lang, fname in PLEIAS_FILES.items():
        path = _hf_file(PLEIAS_REPO, fname, raw_dir)
        pf = pq.ParquetFile(path)
        n_pos = n_clean = docs = 0
        done = False
        for batch in pf.iter_batches(
            batch_size=32, columns=["text", "corrected_text"]
        ):
            for rec in batch.to_pylist():
                docs += 1
                if docs > PLEIAS_MAX_DOCS:  # bounds the time per language
                    done = True
                    break
                ref = rec["corrected_text"] or ""
                known = None
                for o, c in _pleias_segments(rec["text"], ref, rng):
                    label = cer_label(c)
                    if label == 1:
                        if known is None:
                            known = {_norm_tok(t) for t in ref.split()}
                        if known_share(o, known) >= 0.6:
                            continue
                    if label is None or (label == 0 and n_clean >= per_clean):
                        continue
                    n_pos += label
                    n_clean += 1 - label
                    yield _row(o, label, lang, "ocr", c)
                    if n_pos + n_clean >= per_lang:
                        done = True
                        break
                if done:
                    break
            if done:
                break


# ---------------------------------------------------- DGA (CC-BY-2.0)

DGA_REPO = "harpomaxx/dga-detection"
SLD = {"co", "com", "net", "org", "ac", "gov", "edu", "ne", "or", "go"}
# Families whose labels are mostly dictionary words (mean word coverage
# >= 0.4 with a Wikipedia vocabulary on 2026-12-04); the fallback when
# vocab has no "en". banjori is one fixed word string with 4 random chars.
DGA_WORD_FAMILIES = {
    "dga.banjori",
    "dga.beebone",
    "dga.cryptowall",
    "dga.matsnu",
    "dga.suppobox",
    "dga.volatile",
}


def domain_label(domain):
    """The registrable label of a domain without its TLD (a.b.co.uk -> b)."""
    parts = [p for p in (domain or "").lower().strip(".").split(".") if p]
    if len(parts) < 2:
        return parts[0] if parts else ""
    if len(parts) >= 3 and parts[-2] in SLD:
        return parts[-3]
    return parts[-2]


def word_coverage(label, words, min_len=4, max_len=20):
    """Share of label characters covered by dictionary words (DP)."""
    n = len(label)
    best = [0] * (n + 1)
    for i in range(1, n + 1):
        best[i] = best[i - 1]
        for j in range(max(0, i - max_len), i - min_len + 1):
            if label[j:i] in words:
                best[i] = max(best[i], best[j] + i - j)
    return best[n] / max(1, n)


def _dga_ok(label):
    if len(label) < 6:
        return False
    if re.fullmatch(r"[0-9a-f]+", label):  # hex: an identifier, not junk
        return False
    return len(LETTER.findall(label)) >= 0.7 * len(label)


def dga(sid, raw_dir, vocab, seed, max_rows):
    total, clean_cap = _caps(sid, max_rows)
    path = _hf_file(DGA_REPO, "argencon.csv.gz", raw_dir)
    rng = random.Random(seed)
    fams, benign, seen = {}, [], {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for rec in csv.DictReader(f):
            fam = rec.get("label") or ""
            lab = domain_label(rec.get("domain"))
            if not lab:
                continue
            if fam.startswith("normal"):
                pool, key = benign, "normal"
            else:
                pool, key = fams.setdefault(fam, []), fam
            # Reservoir sample per family, capped at total.
            k = seen[key] = seen.get(key, 0) + 1
            if len(pool) < total:
                pool.append(lab)
            else:
                r = rng.randrange(k)
                if r < total:
                    pool[r] = lab
    en = (vocab or {}).get("en")
    words = {w for w in en if 4 <= len(w) <= 20} if en else None
    keep = []
    stats = REAL_SOURCES[sid].extra.setdefault("stats", {})
    for fam in sorted(fams):
        labs = fams[fam]
        if words is not None:
            sample = labs[:300]
            cov = sum(word_coverage(x, words) for x in sample) / len(sample)
            word_based = cov >= 0.4
        else:
            cov, word_based = None, fam in DGA_WORD_FAMILIES
        good = [x for x in dict.fromkeys(labs) if _dga_ok(x)]
        used = not word_based and len(good) >= 0.5 * len(labs)
        stats[fam] = (seen[fam], cov and round(cov, 2), used)
        if used:
            rng.shuffle(good)
            keep.append(good)
    # Round-robin over the random-character families.
    n = 0
    clean = [x for x in dict.fromkeys(benign) if len(x) >= 3]
    rng.shuffle(clean)
    clean = clean[:clean_cap]
    for i in range(max(map(len, keep), default=0)):
        for labs in keep:
            if i < len(labs):
                yield _row(labs[i], 1, "und", "dga")
                n += 1
                if i < len(clean):
                    yield _row(clean.pop(), 0, "und", "domain")
                    n += 1
                if n >= total:
                    return
    for x in clean:
        if n >= total:
            return
        yield _row(x, 0, "und", "domain")
        n += 1


# ------------------------------------------------- PAN-WVC-10 / 11

WVC_URLS = {
    "pan_wvc11": (
        "https://zenodo.org/api/records/3342157/files/"
        "pan-wikipedia-vandalism-corpus-2011.zip/content"
    ),
    "pan_wvc10": (
        "https://zenodo.org/api/records/3341488/files/"
        "pan-wikipedia-vandalism-corpus-2010.zip/content"
    ),
}
WIKI_REF = re.compile(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", re.S | re.I)
WIKI_TPL = re.compile(r"\{\{[^{}]*\}\}")
WIKI_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
WIKI_EXT = re.compile(r"\[https?://\S+\s*([^\]]*)\]")
WIKI_JUNK = re.compile(
    r"<[^>]+>|'{2,}|={2,}|^[*#:;]+|\[\[|\]\]|\{\{|\}\}|\S*\|\S*", re.M
)


def inserted_text(old, new):
    """Text an edit inserted: word-level diff of old and new revisions."""
    a, b = old.split("\n"), new.split("\n")
    out = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "insert":
            out.append(" ".join(b[j1:j2]))
        elif op == "replace":
            wa = " ".join(a[i1:i2]).split()
            wb = " ".join(b[j1:j2]).split()
            if len(wa) * len(wb) > 4_000_000:
                continue
            sw = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
            for op2, _, _, k1, k2 in sw.get_opcodes():
                if op2 in ("insert", "replace"):
                    out.append(" ".join(wb[k1:k2]))
    return _ws(" ".join(out))


def dewiki(text):
    text = WIKI_REF.sub(" ", text)
    for _ in range(3):
        text = WIKI_TPL.sub(" ", text)
    text = WIKI_LINK.sub(r"\1", text)
    text = WIKI_EXT.sub(r"\1", text)
    return _ws(WIKI_JUNK.sub(" ", text))


def is_typed_junk(text, words):
    """Vandal insertion kept as gibberish: no 3+ letter token is a word of
    the language, and it is not a URL, markup or a number."""
    if not text or URLISH.search(text) or MARKUP.search(text):
        return False
    toks = WORD3.findall(text)
    if not toks:  # numbers, punctuation, 1-2 letter tokens only
        return False
    return not any(t.lower() in words for t in toks)


def _wvc_tables(z):
    """Edit tables and revision paths of a PAN-WVC zip.

    WVC-11 has edits-{en,de,es}.csv with a "class" column and
    article-revisions-{lang}/partN/<revid>.txt; WVC-10 has edits.csv plus
    gold-annotations.csv and article-revisions/partN/<revid>.txt.
    """
    names = z.namelist()
    edits = [n for n in names if re.search(r"/edits[^/]*\.csv$", n)]
    gold = [n for n in names if re.search(r"/gold[^/]*\.csv$", n)]
    revs = {}
    for n in names:
        m = re.search(r"article-revisions(?:-(\w\w))?/.*?(\d+)\.txt$", n)
        if m:
            revs[(m.group(1) or "en", m.group(2))] = n
    return edits, gold, revs


def _csv(z, name):
    text = z.read(name).decode("utf-8", "replace")
    return list(csv.DictReader(io.StringIO(text)))


def _lang_of(name):
    m = re.search(r"-(en|de|es)\.csv$", name)
    return m.group(1) if m else "en"


def pan_wvc(sid, raw_dir, vocab, seed, max_rows):
    total, clean_cap = _caps(sid, max_rows)
    path = _fetch(WVC_URLS[sid], os.path.join(raw_dir, sid, "corpus.zip"))
    rng = random.Random(seed)
    z = zipfile.ZipFile(path)
    edit_files, gold_files, revs = _wvc_tables(z)
    gold = {}
    for g in gold_files:
        for r in _csv(z, g):
            gold[r["editid"]] = r["class"]
    stats = REAL_SOURCES[sid].extra.setdefault("stats", {})
    per_lang_clean = clean_cap // max(1, len(edit_files))
    for ef in sorted(edit_files):
        lang = _lang_of(ef)
        edits = _csv(z, ef)
        for e in edits:
            e["class"] = e.get("class") or gold.get(e["editid"])
        words = (vocab or {}).get(lang)
        vand = [e for e in edits if e["class"] == "vandalism"]
        reg = [e for e in edits if e["class"] == "regular"]
        rng.shuffle(reg)
        st = stats.setdefault(
            lang, {"vandal": len(vand), "junk": 0, "clean": 0}
        )

        def ins(e):
            o = revs.get((lang, e["oldrevisionid"]))
            n = revs.get((lang, e["newrevisionid"]))
            if not o or not n:
                return ""
            old = z.read(o).decode("utf-8", "replace")
            new = z.read(n).decode("utf-8", "replace")
            return inserted_text(old, new)

        if not words:
            st["junk"] = "skipped: no vocab"
        for e in vand if words else ():
            text = ins(e)
            if 0 < len(text) <= 1000 and is_typed_junk(text, words):
                st["junk"] += 1
                yield _row(text, 1, lang, "vandal")
        for e in reg:
            if st["clean"] >= per_lang_clean:
                break
            text = dewiki(ins(e))
            if 3 <= len(text.split()) <= 60 and len(
                LETTER.findall(text)
            ) >= 0.6 * len(text):
                st["clean"] += 1
                yield _row(text, 0, lang, "wiki_edit")


# ------------------------------------------------------------ holdouts

PDFBENCH_REPO = "tssandor/pdf-text-quality-bench"
FTFY_URL = (
    "https://raw.githubusercontent.com/rspeer/python-ftfy/main/"
    "tests/test-cases/in-the-wild.json"
)


ISO3 = {
    "eng": "en", "fra": "fr", "ita": "it", "deu": "de", "arb": "ar",
    "jpn": "ja", "cmn": "zh", "pol": "pl", "tur": "tr", "heb": "he",
    "lat": "la", "ces": "cs",
}  # fmt: skip


def pdfbench(sid, raw_dir, vocab, seed, max_rows):
    import pyarrow.parquet as pq

    for split in ("dev", "test"):
        fname = f"data/{split}-00000-of-00001.parquet"
        path = _hf_file(PDFBENCH_REPO, fname, raw_dir)
        for rec in pq.read_table(path).to_pylist():
            lang = ISO3.get((rec.get("lang") or "").split("_")[0], "und")
            kind = (rec.get("category") or "pdf").replace("real_", "")
            yield _row(
                rec["text"], int(rec["label"]), lang, kind, rec.get("cer")
            )


def ftfy_wild(sid, raw_dir, vocab, seed, max_rows):
    path = _fetch(FTFY_URL, os.path.join(raw_dir, "ftfy", "in-the-wild.json"))
    with open(path, encoding="utf-8") as f:
        for rec in json.load(f):
            yield _row(rec["original"], None, "und", "mojibake")


# ------------------------------------------------------------- registry

REAL_SOURCES = {
    s.id: s
    for s in [
        RealSource(
            "icdar2019",
            "CC BY 4.0 / CC BY-SA 4.0 / CC0 per subcorpus (NC ones dropped)",
            "https://zenodo.org/records/3515403",
            ("de", "fr", "la", "nl", "pl"),
            "train",
            "Subcorpora DE1 DE3-7 FR1 FR3 NL1 PL1 only; full_22M folder; "
            "docs with document CER > 0.7 skipped as misaligned; positives "
            "need < 60% of tokens found in the doc's GS (drift guard). "
            "Seen: ~2.5k pos / ~23k clean (all docs), 15 s.",
            {"fn": icdar2019, "max_rows": 60000, "max_clean": 30000},
        ),
        RealSource(
            "pleias_ocr",
            "CC0-1.0",
            "https://huggingface.co/datasets/PleIAs/Post-OCR-Correction",
            ("en", "fr", "de", "it"),
            "train",
            "Reference is an LLM correction, not human ground truth. One "
            "parquet per language (~450 MB each); 3 windows per document. "
            "tssandor/pdf-text-quality-bench drew its historical rows from "
            "this set, so pdfbench texts must be excluded from it. Seen "
            "(1500 docs per language): ~4.9k pos (3.6k en) / ~21.7k "
            "clean, 165 s cached, about 3 min more for the 1.8 GB download.",
            {"fn": pleias, "max_rows": 60000, "max_clean": 30000},
        ),
        RealSource(
            "dga",
            "CC-BY-2.0",
            "https://huggingface.co/datasets/harpomaxx/dga-detection",
            ("und",),
            "train",
            "Domain label without TLD. Word-based families skipped by word "
            "coverage with vocab['en'] (else DGA_WORD_FAMILIES). Hex-only "
            "labels dropped. Cap at 5% of positives seen (caller). Seen: "
            "~20.7k pos / ~19.3k clean (capped), 12 s; 2.9M rows scanned.",
            {"fn": dga, "max_rows": 40000, "max_clean": 20000},
        ),
        RealSource(
            "pan_wvc11",
            "CC-BY-4.0",
            "https://zenodo.org/records/3342157",
            ("en", "de", "es"),
            "train",
            "Vandal insertions kept only as typed junk (needs vocab per "
            "language; without it that language's positives are skipped). "
            "Regular-edit insertions (3-60 tokens, de-wikified) as clean. "
            "Seen with a 6k-article Wikipedia vocab: junk 80 en / 65 de / "
            "102 es of 2813 vandal edits; 6k clean; 38 s. Survivors still "
            "hold slang and profanity a small vocab misses.",
            {"fn": pan_wvc, "max_rows": 10**6, "max_clean": 6000},
        ),
        RealSource(
            "pan_wvc10",
            "CC-BY-4.0",
            "https://zenodo.org/records/3341488",
            ("en",),
            "holdout",
            "Processed exactly like pan_wvc11. Closest to user-typed junk. "
            "Seen: 146 junk of 2394 vandal edits / 3k clean; 93 s.",
            {"fn": pan_wvc, "max_rows": 10**6, "max_clean": 3000},
        ),
        RealSource(
            "pdfbench",
            "MIT labels; per-row CC0 / PD / CC-BY / CC-BY-SA / Apache / MIT",
            "https://huggingface.co/datasets/tssandor/pdf-text-quality-bench",
            ("en", "de", "fr", "it", "ar", "zh", "ja", "pl", "he", "tr"),
            "holdout",
            "dev + test splits: 141 garbled / 146 clean; kind = category. "
            "Its historical rows come from PleIAs (CC0).",
            {"fn": pdfbench},
        ),
        RealSource(
            "ftfy_wild",
            "Apache-2.0",
            FTFY_URL,
            ("und",),
            "holdout",
            "70 real mojibake strings; label None (score distribution only).",
            {"fn": ftfy_wild},
        ),
    ]
}

# Texts of these must enter the caller's exclusion filter for training.
HOLDOUT_EXCLUDE = ("pan_wvc10", "pdfbench", "ftfy_wild")


def real_rows(sid, raw_dir, vocab=None, seed=0, max_rows=None):
    """Yield dicts {"text", "label" (0 clean / 1 gibberish / None
    unlabelled), "lang", "kind", "cer" (float or None)} of one source.
    Downloads go under raw_dir (created; cached, never downloaded twice).
    """
    os.makedirs(raw_dir, exist_ok=True)
    src = REAL_SOURCES[sid]
    for row in src.extra["fn"](sid, raw_dir, vocab, seed, max_rows):
        if row["text"]:
            yield row


__all__ = [
    "REAL_SOURCES",
    "HOLDOUT_EXCLUDE",
    "RealSource",
    "real_rows",
    "cer",
    "cer_label",
]
