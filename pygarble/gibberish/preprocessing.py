"""Request-local English features with offsets into the original text."""

import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Dict, FrozenSet, List, Set, Tuple

# Latin letters that NFKD leaves whole. Some map to two letters, so the
# folded string can be longer than the original; every consumer either
# re-tokenises the folded string or keeps offsets from the raw text.
# "ð" stays unfolded: it leads every mojibake'd emoji (UTF-8 F0 read as
# cp1252), which must keep reading as outside the English alphabet.
_LATIN_TRANSLITERATION = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "ß": "ss",
        "ẞ": "SS",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "þ": "th",
        "Þ": "TH",
        "ı": "i",
    }
)
# Emoji and text presentation selectors (U+FE00 to U+FE0F) have combining
# class 0, so the check below would keep them and "ok\ufe0f" would read as
# outside the English alphabet.
_LATIN_TRANSLITERATION.update(dict.fromkeys(range(0xFE00, 0xFE10), ""))


# Characters typed for an apostrophe: curly, backtick, acute, modifier letter.
# Apply it before fold_diacritics, which turns the acute accent into a space.
APOSTROPHES = str.maketrans(dict.fromkeys("\u2019`\u00b4\u02bc", "'"))


def fold_diacritics(text: str) -> str:
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    ).translate(_LATIN_TRANSLITERATION)


_ASCII_ALPHA = re.compile(r"[a-zA-Z]+")


def ascii_alpha_words(text: str) -> List[str]:
    """Lowercase ASCII-letter runs, the tokenizer several strategies share.

    Diacritics are folded first, so "crêperie" stays one word.
    """
    return _ASCII_ALPHA.findall(fold_diacritics(text).lower())


def has_latin(word: str) -> bool:
    """Whether a folded word has a letter English letter statistics cover."""
    return any("a" <= c <= "z" for c in word)


def title_case_ratio(text: str) -> float:
    """Fraction of alphabetic tokens that are Capitalized but not ALL-CAPS.

    Name lists and headlines are mostly Title Case; a shouted mash of
    consonants is not.
    """
    tokens = [t for t in text.split() if any(c.isalpha() for c in t)]
    if not tokens:
        return 0.0
    titled = 0
    for token in tokens:
        letters = [c for c in token if c.isalpha()]
        if letters[0].isupper() and not (
            len(letters) > 1 and all(c.isupper() for c in letters)
        ):
            titled += 1
    return titled / len(tokens)


@dataclass(frozen=True)
class Token:
    text: str
    folded: str
    start: int
    end: int
    structured: bool = False


def allowlist_entries(words: List[str]) -> FrozenSet[str]:
    """The normalized allowlist TextFeatures matches text against."""
    entries = set()
    for word in words:
        folded = fold_diacritics(word.translate(APOSTROPHES)).lower()
        entries.add(folded)
        if folded.isalpha() and not word.isalpha():
            # Folding hid a symbol ("Foo\u2122" gives "footm"). The space keeps
            # the entry from passing for a plain word in _phrases.
            entries.add(folded + " ")
    return frozenset(entries)


@lru_cache(maxsize=4096)
def _literal_char(char: str) -> str:
    # An opening quote is also typed for an apostrophe. It stays out of the
    # shared table, where word_lookup would read quoted words as endings.
    char = "'" if char == "\u2018" else char.translate(APOSTROPHES)
    return fold_diacritics(char).casefold()


def _literal(text: str) -> Tuple[str, List[int]]:
    """Text folded for literal matching, with each character's source index.

    Case, diacritics and apostrophe style are folded and whitespace runs
    collapse to one space; every other character is kept.
    """
    chars: List[str] = []
    origins: List[int] = []
    for index, source in enumerate(text):
        for char in _literal_char(source):
            if char.isspace():
                if chars and chars[-1] == " ":
                    continue
                char = " "
            chars.append(char)
            origins.append(index)
    return "".join(chars), origins


def _splits_run(left: str, right: str) -> bool:
    """Whether a cut between two characters splits a word or a number."""
    if left.isdigit() or right.isdigit():
        return left.isdigit() and right.isdigit()
    return left.isalpha() and (
        right.isalpha() or unicodedata.category(right)[0] == "M"
    )


@lru_cache(maxsize=16)
def _phrases(
    allowlist: FrozenSet[str],
) -> Tuple[FrozenSet[str], Dict[str, List[int]]]:
    """Entries that are not one plain word, and their lengths by first
    character, so a lookup never walks the entries themselves."""
    phrases = {
        _literal(entry)[0].strip()
        for entry in allowlist
        if not entry.isalpha() and any(c.isalpha() for c in entry)
    }
    lengths: Dict[str, Set[int]] = {}
    for phrase in phrases:
        lengths.setdefault(phrase[0], set()).add(len(phrase))
    return frozenset(phrases), {k: sorted(v) for k, v in lengths.items()}


@dataclass(frozen=True)
class TextFeatures:
    text: str
    allowlist: FrozenSet[str] = frozenset()

    @cached_property
    def folded(self) -> str:
        return fold_diacritics(self.text).lower()

    @cached_property
    def _allowed_starts(self) -> FrozenSet[int]:
        """Offsets where a token that starts there is allowlisted.

        A plain word matches any token equal to it. Every other entry
        matches only where the text spells it out, punctuation and digits
        included.
        """
        if not self.allowlist:
            return frozenset()
        starts = {t.start for t in self.tokens if t.folded in self.allowlist}
        phrases, lengths = _phrases(self.allowlist)
        if not phrases:
            return frozenset(starts)
        literal, origins = _literal(self.text)
        for begin, char in enumerate(literal):
            if char not in lengths or (
                begin and _splits_run(literal[begin - 1], char)
            ):
                continue
            for length in lengths[char]:
                end = begin + length
                if end > len(literal):
                    break
                if literal[begin:end] in phrases and not (
                    end < len(literal)
                    and _splits_run(literal[end - 1], literal[end])
                ):
                    starts.update(range(origins[begin], origins[end - 1] + 1))
        return frozenset(starts)

    def allows(self, token: Token) -> bool:
        """Whether one of ``tokens`` is allowlisted, alone or as part of a
        multi-token entry."""
        return token.start in self._allowed_starts

    @cached_property
    def scrubbed(self) -> str:
        """Text with allowlisted words blanked out, offsets preserved.

        Strategies that scan raw text (keyboard rows, phonotactics,
        regex patterns) receive this instead of ``text`` so an allowlisted
        token can never contribute evidence. Only the letter run of a
        token is blanked, so "asdfgh's" leaves "'s" behind. Direct
        ``BaseStrategy.predict``/``predict_proba`` calls carry no
        allowlist and never see this.
        """
        if not self.allowlist:
            return self.text
        chars = list(self.text)
        for token in self.tokens:
            if self.allows(token):
                for index in range(token.start, token.end):
                    chars[index] = " "
        return "".join(chars)

    @cached_property
    def only_other_scripts(self) -> bool:
        """Whether the text has words, none of them with a Latin letter."""
        if self.text.isascii():
            return False
        return bool(self.tokens) and not any(
            has_latin(token.folded) for token in self.tokens
        )

    @cached_property
    def ascii_words(self) -> Tuple[str, ...]:
        return tuple(
            word
            for token in self.tokens
            if not token.structured and not self.allows(token)
            for word in re.findall(r"[a-z]+", token.folded)
        )

    @cached_property
    def tokens(self) -> Tuple[Token, ...]:
        tokens: List[Token] = []
        for chunk in re.finditer(r"\S+", self.text):
            raw = chunk.group()
            lower = raw.lower()
            structured = (
                any(c.isdigit() for c in raw)
                or "://" in lower
                or "@" in lower
                or lower.startswith(("www.", "data:", "/", "./", "../"))
                or "\\" in raw
                or re.search(r"[a-z][A-Z]", raw) is not None
            )
            start = None
            for i, char in enumerate(raw + " "):
                # Marks continue a word whatever their combining class:
                # Indic vowel signs are spacing marks of class 0.
                if char.isalpha() or (
                    start is not None and unicodedata.category(char)[0] == "M"
                ):
                    if start is None:
                        start = i
                elif start is not None:
                    word = raw[start:i]
                    tokens.append(
                        Token(
                            word,
                            fold_diacritics(word).lower(),
                            chunk.start() + start,
                            chunk.start() + i,
                            structured,
                        )
                    )
                    start = None
        return tuple(tokens)

    @cached_property
    def novel(self) -> Tuple[Token, ...]:
        from ..data import ENGLISH_WORDS

        return tuple(
            token
            for token in self.tokens
            if not token.structured
            and not (token.text.isupper() and len(token.folded) <= 6)
            and token.folded not in ENGLISH_WORDS
            and not self.allows(token)
        )

    @cached_property
    def bigram_stats(self) -> Tuple[float, int]:
        from .scoring import bigram_stats

        return bigram_stats(self.ascii_words)
