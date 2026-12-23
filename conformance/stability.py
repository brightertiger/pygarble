"""Do verdicts survive edits a person would call trivial?

Applies small edits, one at a time and each at a seeded position, to a fixed
corpus and reports:

- how often the default profile's verdict flips, per edit group, separately
  for clean and gibberish text;
- for each strategy alone, how often an invariant edit moves its score at
  all, and how often a small edit makes the score jump by more than 0.3;
- the share of ordinary Spanish, French, German, Portuguese and Italian
  sentences the default profile flags, because a detector can buy stability
  by flagging every unfamiliar word.

    python conformance/stability.py            print the report
    python conformance/stability.py --check    also exit 1 on a missed limit

Limits are in stability_limits.json. The corpus is golden_inputs.json without
the tweets that carry encoding damage, the sentences in
stability_sentences.json, and keyboard mash generated here from a fixed seed.
"""

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pygarble import EnsembleDetector, GarbleDetector, Strategy  # noqa: E402

ROOT = Path(__file__).resolve().parent
SEED = 20261223
JUMP = 0.3
LANGUAGES = ("spanish", "french", "german", "portuguese", "italian")
# Left out of the per-strategy part: these need files that are not shipped.
UNSHIPPED = {Strategy.NEURAL, Strategy.SUBWORD_CLASSIFIER}


# Corpus

KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
# C1 controls are what UTF-8 read as Latin-1 leaves behind.
DAMAGED = re.compile("[\x80-\x9f\ufffd]")


def mash_word(rng, low=4, high=12):
    """Keys hit at random: along one row, or anywhere with one hand."""
    length = rng.randint(low, high)
    if rng.random() < 0.5:
        keys = rng.choice(KEY_ROWS)
    else:
        start = rng.choice((0, 5))
        keys = "".join(row[start : start + 5] for row in KEY_ROWS)
    return "".join(rng.choice(keys) for _ in range(length))


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def corpus(english, short, sample=None):
    """Texts by label; sample keeps that many from each source."""
    rng = random.Random(SEED)
    golden = load("golden_inputs.json")["rows"]
    tweets = [r["text"] for r in golden if r["label"] == 0]
    strings = [r["text"] for r in golden if r["label"] == 1]
    mash = [
        " ".join(mash_word(rng) for _ in range(rng.choice((1, 1, 2, 3, 6))))
        for _ in range(200)
    ]
    hidden = []
    for i in range(100):
        words = english[i % len(english)].split()
        words.insert(rng.randrange(len(words) + 1), mash_word(rng, 7, 14))
        hidden.append(" ".join(words))
    whole = [t for t in tweets if not DAMAGED.search(t)]
    return {
        "clean": [
            t for source in (whole, english, short) for t in source[:sample]
        ],
        "gibberish": [
            t for source in (strings, mash, hidden) for t in source[:sample]
        ],
    }


# Edits: f(rng, text) -> text, or None where the edit does not apply.


def at_letter(change):
    """Replace one letter, chosen at random, by change(rng, letter)."""

    def edit(rng, text):
        places = [i for i, c in enumerate(text) if c.isalpha()]
        if not places:
            return None
        i = rng.choice(places)
        return text[:i] + change(rng, text[i]) + text[i + 1 :]

    return edit


def at_space(new):
    def edit(rng, text):
        places = [i for i, c in enumerate(text) if c == " "]
        if not places:
            return None
        i = rng.choice(places)
        return text[:i] + new + text[i + 1 :]

    return edit


def into_word(characters, after=False):
    """Insert one of characters inside a word, or right after it."""

    def edit(rng, text):
        words = list(re.finditer(r"[^\W\d_]{2,}", text))
        if not words:
            return None
        word = rng.choice(words)
        i = word.end()
        if not after:
            i = rng.randrange(word.start() + 1, word.end())
        return text[:i] + rng.choice(characters) + text[i:]

    return edit


def anywhere(character):
    def edit(rng, text):
        i = rng.randrange(len(text) + 1)
        return text[:i] + character + text[i:]

    return edit


def normalized(form):
    return lambda rng, text: unicodedata.normalize(form, text)


def toggle_final(mark):
    """Drop the final mark if it is there, else add it."""
    return lambda rng, text: (
        text[:-1] if text.endswith(mark) else text + mark
    )


def append(*tokens):
    return lambda rng, text: f"{text} {rng.choice(tokens)}"


def swap_quotes(rng, text):
    """Curly quotes to straight, or straight apostrophes to curly."""
    straight = re.sub(
        "[\u201c\u201d]", '"', re.sub("[\u2018\u2019]", "'", text)
    )
    return text.replace("'", "\u2019") if straight == text else straight


def title(rng, text):
    return " ".join(w[:1].upper() + w[1:].lower() for w in text.split(" "))


def substitute(rng, letter):
    new = rng.choice([c for c in ALPHABET if c != letter.lower()])
    return new.upper() if letter.isupper() else new


def swap_letters(rng, text):
    places = [
        i
        for i, (a, b) in enumerate(zip(text, text[1:]))
        if a.isalpha() and b.isalpha() and a != b
    ]
    if not places:
        return None
    i = rng.choice(places)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def drop_last_word(rng, text):
    return text.rsplit(None, 1)[0] if len(text.split()) > 1 else None


EDITS = {
    "invariant": {
        "leading space": lambda rng, text: " " + text,
        "trailing space": lambda rng, text: text + " ",
        "doubled space": at_space("  "),
        "newline for space": at_space("\n"),
        "NFC": normalized("NFC"),
        "NFD": normalized("NFD"),
        "NFKC": normalized("NFKC"),
        "quotes": swap_quotes,
        "zero-width space": into_word("\u200b"),
        "soft hyphen": into_word("\u00ad"),
    },
    "case and punctuation": {
        "lower": lambda rng, text: text.lower(),
        "upper": lambda rng, text: text.upper(),
        "title": title,
        "one case": at_letter(lambda rng, letter: letter.swapcase()),
        "final .": toggle_final("."),
        "final !": toggle_final("!"),
        "final ?": toggle_final("?"),
    },
    "one letter": {
        "substitute": at_letter(substitute),
        "swap": swap_letters,
        "delete": at_letter(lambda rng, letter: ""),
        "double": at_letter(lambda rng, letter: letter * 2),
    },
    "one digit": {
        "digit after word": into_word("0123456789", after=True),
        "digit in word": into_word("0123456789"),
    },
    "control character": {
        "NUL": anywhere("\0"),
        "U+FFFD": anywhere("\ufffd"),
    },
    "appended token": {
        "word": append("the", "good", "thanks", "really", "people"),
        "number": append("42", "2024", "100", "7"),
        "URL": append("https://t.co/abc", "https://example.com/a/b?id=42"),
        "email": append("bob@example.com", "jane.doe@mail.example.org"),
        "emoji": append("\U0001f600", "\u2764\ufe0f", "\U0001f44d"),
        "hashtag": append("#love", "#monday", "#travel"),
    },
    "truncation": {
        "last word dropped": drop_last_word,
        "first half": lambda rng, text: text[: len(text) // 2],
    },
}
SMALL = ("invariant", "case and punctuation", "one letter", "one digit")


def edited(text):
    """(group, edited text) for each edit that changes the text."""
    for group, edits in EDITS.items():
        for name, edit in edits.items():
            new = edit(random.Random(f"{SEED}|{name}|{text}"), text)
            if new is not None and new != text and new.strip():
                yield group, new


# Measures: each yields (row, column, value in %, bounds). Bounds hold "max"
# or "min"; without either the row is only reported.


def at_most(limit):
    return {} if limit is None else {"max": limit}


def percent(flags):
    return 100 * sum(flags) / len(flags) if flags else 0.0


def profile_rows(pairs, limits):
    predict = EnsembleDetector().predict
    for label, texts in pairs.items():
        # A detector that never flags anything is perfectly stable, so how
        # much it flags has bounds too.
        verdicts = [predict(text) for text, _ in texts]
        bounds = limits["unedited_flagged"][label]
        yield "(flagged unedited)", label, percent(verdicts), bounds
        flips = {group: [] for group in EDITS}
        for (_, edits), before in zip(texts, verdicts):
            for group, new in edits:
                flips[group].append(predict(new) != before)
        for group, flipped in flips.items():
            limit = limits["profile_flips"][group][label]
            yield group, label, percent(flipped), at_most(limit)


def strategy_limit(rule, name):
    applies = name in rule.get("only", [name])
    if applies and name not in rule.get("except", []):
        return rule["limit"]
    return None


def strategy_rows(pairs, limits):
    for strategy in Strategy:
        if strategy in UNSHIPPED:
            continue
        score = GarbleDetector(strategy).score  # 0.0 where it abstains
        moves = {group: [] for group in EDITS}
        for texts in pairs.values():
            for text, edits in texts:
                before = score(text)
                for group, new in edits:
                    if group in SMALL or group == "control character":
                        moves[group].append(abs(score(new) - before))
        small = [move for group in SMALL for move in moves[group]]
        control = moves["control character"]
        measures = {
            "invariant moved": [m > 1e-9 for m in moves["invariant"]],
            "small-edit jumps": [m > JUMP for m in small],
            "control jumps": [m > JUMP for m in control],
        }
        for measure, flags in measures.items():
            limit = strategy_limit(
                limits["strategies"][measure], strategy.value
            )
            yield strategy.value, measure, percent(flags), at_most(limit)


def language_rows(sentences, limits, sample=None):
    predict = EnsembleDetector().predict
    for language in LANGUAGES:
        flagged = [predict(text) for text in sentences[language][:sample]]
        bounds = at_most(limits["language_flagged"][language])
        yield language, "flagged", percent(flagged), bounds


def show(heading, rows):
    """Print the rows as a table and return a line for each missed limit."""
    lines = {}
    misses = []
    for row, column, value, bounds in rows:
        cell = f"{value:.2f}"
        for bound, limit in bounds.items():
            cell += f" ({bound} {limit})"
            if value > limit if bound == "max" else value < limit:
                cell += " MISSED"
                misses.append(
                    f"{row}, {column}: {value:.2f}%, {bound} {limit}%"
                )
        lines.setdefault(row, {})[column] = cell
    columns = list(next(iter(lines.values())))
    print(f"\n{heading}")
    for row, cells in [("", {c: c for c in columns}), *lines.items()]:
        print(f"{row:22}{''.join(f'{cells[c]:22}' for c in columns)}".rstrip())
    return misses


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if a limit is missed"
    )
    parser.add_argument(
        "--sample", type=int, help="use only this many texts of each source"
    )
    parser.add_argument(
        "--limits", type=Path, default=ROOT / "stability_limits.json"
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    limits = json.loads(args.limits.read_text(encoding="utf-8"))
    sentences = load("stability_sentences.json")
    texts_by_label = corpus(
        sentences["english"], sentences["english_short"], args.sample
    )
    pairs = {
        label: [(text, list(edited(text))) for text in texts]
        for label, texts in texts_by_label.items()
    }
    sizes = ", ".join(f"{len(t)} {label}" for label, t in pairs.items())
    count = sum(len(edits) for texts in pairs.values() for _, edits in texts)
    print(f"{sizes} texts, {count} edited copies")
    misses = [
        *show(
            "Default profile: verdicts flipped, %", profile_rows(pairs, limits)
        ),
        *show(
            "Other languages: ordinary sentences flagged, %",
            language_rows(sentences, limits, args.sample),
        ),
        *show(
            "Each strategy alone: edited copies whose score moved, %",
            strategy_rows(pairs, limits),
        ),
    ]
    print(f"\n{time.perf_counter() - started:.0f} s")
    if not args.check:
        return 0
    for miss in misses:
        print(f"missed limit: {miss}", file=sys.stderr)
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
