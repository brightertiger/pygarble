"""The shared evidence layer: which words count, how much, and one sum.

A canonical text is cut into pieces, runs of letters and digits. Each piece
has a weight between 0 (vouched for: it is no evidence) and 1. A strategy only
says how odd one piece is; ``strongest`` adds the answers up. The constants
were fitted together on the tuning half of a survey corpus.
"""

import re
import unicodedata
from bisect import bisect_left
from functools import lru_cache
from math import fsum
from typing import FrozenSet, List, NamedTuple, Sequence, Tuple

from .preprocessing import TextFeatures, fold_diacritics

# score = M / (M + FIXED + SHARE * letters), M being the evidence in letters:
# text is flagged when M passes a fixed allowance plus a share of the text.
FIXED = 0.52
SHARE = 0.0085
# Letters per window, so one bad paragraph shows in a long document.
WINDOW = 600
# An answer counts as evidence above this degree. Below it, a word counts
# against by this factor when the strategy measures fit to English.
FLOOR = 0.3
GOOD_FIT = 1.5
# Damaged characters count by the square: one is noise, six decide.
DAMAGE = 0.2

NEAR_KNOWN = 0.1  # five letters or more, one edit from a dictionary word
NEAR_KNOWN_SHORT = 0.3  # the same for three or four letters
CAPITALISED = 0.3  # likely a name
ACRONYM = 0.6  # all capitals, at most this many letters:
ACRONYM_LETTERS = 6
TAGGED = 0.5  # hashtags and handles

# Whole-token shapes that are data, not words.
_SHAPES = re.compile(
    r"(?:[a-z][a-z0-9+.-]{1,10}://|www\.)\S+|data:\S+"
    # A bare domain.
    r"|[\w-]+(?:\.[\w-]+)*"
    r"\.(?:com|org|net|io|co|gov|edu|uk|de|in|me|ly)(?:/\S*)?"
    # An e-mail address.
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}"
    # A path.
    r"|(?:~|\.{1,2}|[a-z]:)?[/\\][\w.@ -]+(?:[/\\][\w.@-]*)+|[a-z]:\\\S+"
    # A UUID, then a JWT.
    r"|\{?[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\}?"
    r"|eyJ[\w-]{8,}\.[\w-]{8,}(?:\.[\w-]*)?",
    re.IGNORECASE,
)
_HEX = re.compile(r"(?:0x)?[0-9a-fA-F]{8,}")
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{20,}={0,2}")

_CHUNK = re.compile(r"\S+")
_MARKS = "".join(
    char
    for char in map(chr, range(0x300, 0xFE30))
    if unicodedata.category(char)[0] == "M"
)
_RUN = re.compile(rf"[^\W_](?:[^\W_]|[{_MARKS}])*")
_CONTRACTIONS = frozenset({"s", "t", "d", "m", "ll", "re", "ve"})
_CAMEL_PART = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
_HELD = re.compile(r"(.)\1{2,}")
_ROWS = tuple(
    walk
    for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm")
    for walk in (row, row[::-1])
)
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_EDGE = 4
# Longer tokens rarely repeat, so they are never kept in a cache.
CACHED_LETTERS = 40


class Piece(NamedTuple):
    word: str  # folded lowercase letters, digits left out
    weight: float
    start: int
    end: int
    allowed: bool = False


# First piece, one past the last piece, and the letters between them.
Window = Tuple[int, int, int]


def is_identifier(token: str) -> bool:
    """Whether a whitespace-separated token has the shape of an identifier:
    URL, e-mail, path, UUID, JWT, hex or base64."""
    token = token.strip("\"'()[]<>,;:!?").rstrip(".")
    if token.isalpha():
        return False
    if _SHAPES.fullmatch(token):
        return True
    if _HEX.fullmatch(token):
        if sum(c.isdigit() for c in token) >= 2 and (
            token.islower() or token.isupper() or token.startswith("0x")
        ):
            return True
    if not _BASE64.fullmatch(token):
        return False
    body = token.rstrip("=")
    # Joined words change case too, but not this often.
    rises = sum(a.islower() and b.isupper() for a, b in zip(body, body[1:]))
    return (
        any(c.isupper() for c in body)
        and (body != token or any(c.isdigit() for c in body))
        and rises >= len(body) / 12
    )


@lru_cache(maxsize=1)
def _dictionary() -> FrozenSet[str]:
    # Loaded on first use: strategies outside the layer never need it.
    from ..data import ENGLISH_WORDS

    return ENGLISH_WORDS


def _is_known(word: str) -> bool:
    """In the dictionary, which lists some keyboard walks ("asdf")."""
    return word in _dictionary() and not (
        len(word) >= 4 and any(word in row for row in _ROWS)
    )


def _is_held(word: str) -> bool:
    """A known word with a letter or two held, such as "sooooo"."""
    if not 1 <= len(_HELD.findall(word)) <= 2:
        return False
    return any(
        len(plain) >= 3 and _is_known(plain)
        for plain in (_HELD.sub(r"\1", word), _HELD.sub(r"\1\1", word))
    )


@lru_cache(maxsize=1)
def _edges() -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """Every way a dictionary word starts and ends, up to _EDGE letters."""
    words = _dictionary()
    sizes = range(1, _EDGE + 1)
    return (
        frozenset(word[:size] for size in sizes for word in words),
        frozenset(word[-size:] for size in sizes for word in words),
    )


def _one_edit_from_known(word: str) -> bool:
    if not word.isascii() and sum(not c.isascii() for c in word) > 1:
        return False
    # An edit leaves the start or the end of the word alone. When no
    # dictionary word starts (ends) that way, the edit must be there.
    # This decides most mashed words without trying a single edit.
    starts, ends = _edges()
    size = min(_EDGE, (len(word) - 1) // 2)
    first = 0 if word[-size:] in ends else len(word) - size - 1
    stop = len(word) + 1 if word[:size] in starts else size
    cuts = [(word[:i], word[i:]) for i in range(first, stop)]
    if not cuts:
        return False
    likely = [head + tail[1:] for head, tail in cuts if tail]
    likely += [
        head + tail[1] + tail[0] + tail[2:]
        for head, tail in cuts
        if len(tail) > 1
    ]
    words = _dictionary()
    if len(word) >= 5 and not words.isdisjoint(likely):
        return True
    likely += [
        head + letter + rest
        for head, tail in cuts
        for letter in _LETTERS
        for rest in (tail, tail[1:])
    ]
    if len(word) >= 5:
        return not words.isdisjoint(likely)
    return any(
        len(other) >= 3 and _is_known(other)
        for other in words.intersection(likely)
    )


def _doubt(raw: str, word: str) -> float:
    """What the vocabulary leaves of a word's evidence: 0 when it is known,
    1 when nothing speaks for it."""
    if len(word) < 2 or _is_known(word) or _is_held(word):
        return 0.0
    # Joined words: "getUserName", "iPhone12".
    parts = _CAMEL_PART.findall(fold_diacritics(raw))
    if (
        len(parts) > 1
        and any(len(part) > 2 for part in parts)
        and all(len(part) == 1 or _is_known(part.lower()) for part in parts)
    ):
        return 0.0
    if 3 <= len(word) <= 20 and _one_edit_from_known(word):
        return NEAR_KNOWN if len(word) >= 5 else NEAR_KNOWN_SHORT
    return 1.0


def _cut(token: str) -> Tuple[Piece, ...]:
    """The pieces of one whitespace-separated token, offsets inside it."""
    if is_identifier(token):
        return ()
    tagged = token[0] in "#@" and token[1:2].isalnum()
    pieces = []
    before = ""
    for match in _RUN.finditer(token):
        raw = match.group()
        plain = raw.isascii() and raw.isalpha()
        letters = raw if plain else "".join(c for c in raw if c.isalpha())
        if not letters:
            continue
        ending = before == "'" and raw.lower() in _CONTRACTIONS
        before = token[match.end() : match.end() + 1]
        if ending:
            continue
        word = raw if plain else "".join(c for c in raw if not c.isdigit())
        word = fold_diacritics(word).lower()
        weight = _doubt(raw, word)
        if (
            word[-1:] == "n"
            and token[match.end() : match.end() + 2].lower() == "'t"
            and _is_known(word[:-1])
        ):
            weight = 0.0  # couldn't, wouldn't
        if weight:
            if letters.isupper() and 1 < len(letters) <= ACRONYM_LETTERS:
                weight *= ACRONYM
            elif letters.istitle():
                weight *= CAPITALISED
            if tagged:
                weight *= TAGGED
            if not plain:
                weight *= len(letters) / sum(c.isalnum() for c in raw)
        pieces.append(Piece(word, weight, match.start(), match.end()))
    return tuple(pieces)


@lru_cache(maxsize=16384)
def _cached_cut(token: str) -> Tuple[Piece, ...]:
    return _cut(token)


def cut(text: str) -> List[Piece]:
    pieces = []
    for match in _CHUNK.finditer(text):
        token, offset = match.group(), match.start()
        short = len(token) <= CACHED_LETTERS
        found = _cached_cut(token) if short else _cut(token)
        for word, weight, start, end, _ in found:
            pieces.append(Piece(word, weight, offset + start, offset + end))
    return pieces


def windows(pieces: Sequence[Piece]) -> List[Window]:
    """The longest window of at most WINDOW letters ending at each piece,
    from the first that is full; the whole text when it is no longer."""
    found: List[Window] = []
    start = letters = 0
    for index, piece in enumerate(pieces):
        size = len(piece.word)
        if index and letters + size > WINDOW and not found:
            found.append((0, index, letters))
        letters += size
        while letters > WINDOW and start < index:
            letters -= len(pieces[start].word)
            start += 1
        if found:
            found.append((start, index + 1, letters))
    return found or [(0, len(pieces), letters)]


def _score(evidence: float, letters: int, share: float) -> float:
    return evidence / (evidence + FIXED + share * letters)


def strongest(
    gains: Sequence[float], spans: Sequence[Window], share: float
) -> float:
    """The score of the window with the most evidence for its length."""
    if not any(gain > 0.0 for gain in gains):
        return 0.0
    if len(spans) == 1:
        return _score(max(0.0, fsum(gains)), spans[0][2], share)
    totals = [0.0]
    for gain in gains:
        totals.append(totals[-1] + gain)
    return max(
        _score(max(0.0, totals[stop] - totals[start]), letters, share)
        for start, stop, letters in spans
    )


def damage_score(damaged: Sequence[int], text: TextFeatures) -> float:
    """The score of the window with the most damaged characters for its
    length, from their sorted offsets in the text as given."""
    view = text.canonical
    starts = [view.original_range(p.start, p.end)[0] for p in view.pieces]
    # A window reaches to the next piece and includes what is between.
    starts.append(len(text.text))
    return max(
        _score(
            DAMAGE
            * (
                bisect_left(damaged, starts[stop])
                - (bisect_left(damaged, starts[start]) if start else 0)
            )
            ** 2,
            min(letters, WINDOW),
            SHARE,
        )
        for start, stop, letters in view.windows
    )
