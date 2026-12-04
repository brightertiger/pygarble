"""Rule-based profanity detection with obfuscation handling."""

import re
from functools import lru_cache
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from ...findings import Finding, sort_key
from ...validation import reject_string
from .normalize import TOKEN_RE, collapse_runs, has_long_run, normalize_token
from .wordlist import (
    EMBEDDED,
    NAME_AMBIGUOUS,
    PHRASES,
    PROFANITY_MILD,
    PROFANITY_STRONG,
)

CATEGORY = "profanity"
KIND = "profanity"
ALL_KINDS: FrozenSet[str] = frozenset({KIND})
TIERS = ("strong", "mild")
_STRONG = frozenset(PROFANITY_STRONG)
_MILD = frozenset(PROFANITY_MILD)
_WILD_CHARS = frozenset("*#@$!")
_WILD_TOKEN = re.compile(r"^[\w*#@$!]+$")
_GAP = re.compile(r"^[ .\-]{1,3}$")
_POSSESSIVE = re.compile(r"['’][sS]$")
_SPACED_FILLERS = frozenset({"a", "i"})  # one-letter words before a run
_NAME_AMBIGUOUS = frozenset(NAME_AMBIGUOUS)
_NAME_CONFIDENCE = 0.4  # below the scanner's default min_confidence
_NAME_GAP = re.compile(r"^\s+$")
_INITIAL_GAP = re.compile(r"^\.\s+$")  # "Philip K. Dick"
_SENTENCE_END = re.compile(r"[.!?]")
# Product, model and part codes, sizes and hex colours: a token that
# matches a listed word only through leetspeak digits ("A55", "P155",
# "#a55", "F4G-200") is reported below the default min_confidence.
_CODE_CONFIDENCE = 0.4
_LEET_DIGIT = re.compile(r"[0134578]")
_HEX_COLOUR = re.compile(
    r"^#(?:[0-9A-Fa-f]{3,4}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$"
)
_CODE_AFTER = re.compile(r"[-/][A-Za-z]*\d")
_CODE_BEFORE = re.compile(r"\d[A-Za-z]*[-/]$")
_PHRASE_MAX = max(len(p) for p in PHRASES)
_PHRASE_SET = frozenset(PHRASES)
# First words of the phrases of each length: a window can be a phrase only
# if its first word is one of these.
_PHRASE_FIRSTS: Dict[int, FrozenSet[str]] = {
    size: frozenset(p[0] for p in PHRASES if len(p) == size)
    for size in {len(p) for p in PHRASES}
}
_PHRASE_FIRST_WORDS = frozenset(p[0] for p in PHRASES)
_FORMS_MAX_LENGTH = 64
_VERDICTS_MAX = 65536
Verdict = Optional[Tuple[float, str]]
_BY_LENGTH: Dict[int, Tuple[str, ...]] = {}
for _word in PROFANITY_STRONG:
    _BY_LENGTH[len(_word)] = _BY_LENGTH.get(len(_word), ()) + (_word,)
del _word

Token = Tuple[int, int, str, str]  # start, end, raw lookup form, normalised


@lru_cache(maxsize=None)
def _clean_words(length: int) -> Tuple[str, ...]:
    """Unlisted English words of one length, loaded on first use."""
    from ...data import ENGLISH_WORDS

    return tuple(
        sorted(
            word
            for word in ENGLISH_WORDS
            if len(word) == length and word not in _STRONG | _MILD
        )
    )


def _fits(masked: str, word: str) -> bool:
    return all(c in _WILD_CHARS or c == w for c, w in zip(masked, word))


@lru_cache(maxsize=4096)
def _masked_candidates(masked: str) -> Tuple[Tuple[str, ...], bool]:
    """Strong words a lowercase masked token fits, and whether a clean
    English word fits it too. Independent of any allowlist."""
    if not _WILD_TOKEN.match(masked):
        return ((), False)
    # A leading "#" or "@" opens a hashtag or a mention ("#hits",
    # "@itch"); it is not a masked letter.
    if masked[:1] in "#@":
        masked = masked[1:]
    # Markdown emphasis wraps a word in equal runs of "*" ("*hi*",
    # "**hi**"); masking replaces letters, so the wrapped word is unmasked.
    lead = len(masked) - len(masked.lstrip("*"))
    trail = len(masked) - len(masked.rstrip("*"))
    if lead and lead == trail and lead * 2 < len(masked):
        if not set(masked[lead:-trail]) & _WILD_CHARS:
            return ((), False)
    if not set(masked) & _WILD_CHARS:
        return ((), False)
    if sum(1 for c in masked if c.isalpha()) < 2:
        return ((), False)
    strong = tuple(
        word for word in _BY_LENGTH.get(len(masked), ()) if _fits(masked, word)
    )
    if not strong:
        return ((), False)
    clean = any(_fits(masked, word) for word in _clean_words(len(masked)))
    return (strong, clean)


def _starts_sentence(text: str, tokens: Sequence[Token], index: int) -> bool:
    """The token opens the text or follows ".", "!" or "?"."""
    if index == 0:
        return True
    return (
        _SENTENCE_END.search(text[tokens[index - 1][1] : tokens[index][0]])
        is not None
    )


def _in_name_context(text: str, tokens: Sequence[Token], index: int) -> bool:
    """A Capitalised token right next to another Capitalised token that is
    not capitalised only because it starts a sentence ("Hey Dyke")."""
    raw = tokens[index][2]
    if not (raw[:1].isupper() and raw[1:].islower()):
        return False
    if index > 0:
        before = tokens[index - 1]
        gap = text[before[1] : tokens[index][0]]
        if (
            before[2][:1].isupper()
            and not _starts_sentence(text, tokens, index - 1)
            and (
                _NAME_GAP.match(gap)
                or (len(before[2]) == 1 and _INITIAL_GAP.match(gap))
            )
        ):
            return True
    if index + 1 < len(tokens):
        after = tokens[index + 1]
        gap = text[tokens[index][1] : after[0]]
        if after[2][:1].isupper() and _NAME_GAP.match(gap):
            return True
    return False


def _joined_to_code(text: str, token: Token) -> bool:
    """The token is a short code part, at most two letters, joined by "-"
    or "/" to a part that holds a digit ("F4G-200"). Longer words keep
    their verdict: "sh1t-2" and "b1tch-1" are still profanity."""
    if sum(1 for c in token[2] if c.isalpha()) > 2:
        return False
    start, end = token[0], token[1]
    return (
        _CODE_AFTER.match(text, end) is not None
        or _CODE_BEFORE.search(text[max(0, start - 16) : start]) is not None
    )


def _forms(group: str) -> Tuple[int, str, str]:
    """For a TOKEN_RE match: the length of the token without trailing "!",
    the raw lookup form and the normalised form."""
    # Strip "!" off the end ("Shit!") but keep it inside ("sh!t"); the
    # span ends where the stripped token ends.
    bare = group.rstrip("!")
    raw = _POSSESSIVE.sub("", bare)
    # A digits-only token ("455") never matches: no "ass".
    norm = "" if raw.isdigit() else normalize_token(raw)
    return (len(bare), raw, norm)


_forms_cached = lru_cache(maxsize=65536)(_forms)


class ProfanityDetector:
    category = CATEGORY

    def __init__(
        self,
        allowlist: Optional[Iterable[str]] = None,
        tiers: Iterable[str] = TIERS,
        obfuscation: bool = True,
    ) -> None:
        chosen = tuple(dict.fromkeys(tiers))
        bad = [t for t in chosen if t not in TIERS]
        if bad or not chosen:
            raise ValueError(
                f"tiers must be a non-empty subset of {', '.join(TIERS)}"
            )
        self.strong = _STRONG if "strong" in chosen else frozenset()
        self.mild = _MILD if "mild" in chosen else frozenset()
        reject_string("allowlist", allowlist)
        self.allowlist = frozenset(
            " ".join(normalize_token(word) for word in entry.split())
            for entry in (allowlist or ())
        )
        self.obfuscation = bool(obfuscation)
        self._verdict_state: Optional[Tuple[Any, ...]] = None
        self._verdict_cache: Dict[str, Verdict] = {}

    def _verdicts(self) -> Optional[Dict[str, Verdict]]:
        """Cache of _single verdicts by raw token form, valid for the
        current word sets and flags. A token's normalised form is a
        function of its raw form (see _forms), so the raw form is the key.
        None (no caching) if a word set is not a frozenset, since a mutable
        set could change without the state changing."""
        state = (self.strong, self.mild, self.allowlist, self.obfuscation)
        if not all(isinstance(words, frozenset) for words in state[:3]):
            return None
        if state != self._verdict_state or (
            len(self._verdict_cache) >= _VERDICTS_MAX
        ):
            self._verdict_cache = {}
            self._verdict_state = state
        return self._verdict_cache

    def _tier(self, word: str) -> Optional[Tuple[float, str]]:
        if word in self.strong:
            return (1.0, "strong")
        if word in self.mild:
            return (0.7, "mild")
        return None

    def _digit_evidence(self, raw: str) -> bool:
        """The token matches only because leetspeak digits stand in for
        letters: without its digits it is not a listed word."""
        if not _LEET_DIGIT.search(raw):
            return False
        return self._tier(normalize_token(re.sub(r"\d", "", raw))) is None

    def _single(self, token: Token) -> Optional[Tuple[float, str]]:
        verdict = self._judge(token)
        raw = token[2]
        if (
            verdict is not None
            and verdict[0] > _CODE_CONFIDENCE
            and (
                _HEX_COLOUR.match(raw)
                or sum(1 for c in raw if c.isalpha()) < 2
            )
            and self._digit_evidence(raw)
        ):
            return (_CODE_CONFIDENCE, "code_like")
        return verdict

    def _judge(self, token: Token) -> Optional[Tuple[float, str]]:
        raw, norm = token[2], token[3]
        if not norm or norm in self.allowlist:
            return None
        tier = self._tier(norm)
        if tier is not None:
            return tier
        if has_long_run(norm):
            for width in (2, 1):
                collapsed = collapse_runs(norm, width)
                if collapsed in self.allowlist:
                    return None
                collapsed_tier = self._tier(collapsed)
                if collapsed_tier is not None:
                    return (min(0.8, collapsed_tier[0]), "elongated")
        if self.strong and any(
            w in norm and w not in self.allowlist for w in EMBEDDED
        ):
            return (0.8, "embedded")
        if self.obfuscation and self.strong:
            return self._wildcard(raw)
        return None

    def _wildcard(self, raw: str) -> Optional[Tuple[float, str]]:
        strong, clean = _masked_candidates(raw.lower())
        matches = [word for word in strong if word not in self.allowlist]
        if not matches:
            return None
        if len(matches) > 1 or clean:
            return (0.6, "masked_ambiguous")
        return (0.9, "masked")

    def _phrases(
        self, tokens: Sequence[Token], used: Set[int], out: List[Finding]
    ) -> None:
        if not self.strong:
            return
        norms = [t[3] for t in tokens]
        # Only a token that opens some phrase can start a window that is a
        # phrase; the windows are still visited in the original order.
        starts = [i for i, n in enumerate(norms) if n in _PHRASE_FIRST_WORDS]
        if not starts:
            return
        for size in range(_PHRASE_MAX, 1, -1):
            firsts = _PHRASE_FIRSTS.get(size, frozenset())
            for i in starts:
                if i > len(tokens) - size:
                    break
                if norms[i] not in firsts:
                    continue
                if any(j in used for j in range(i, i + size)):
                    continue
                window = tuple(norms[i : i + size])
                if window not in _PHRASE_SET:
                    continue
                joined = "".join(window)
                if " ".join(window) in self.allowlist or (
                    joined in self.allowlist
                ):
                    continue
                confidence, reason = self._tier(joined) or (1.0, "strong")
                out.append(
                    Finding(
                        CATEGORY,
                        KIND,
                        tokens[i][0],
                        tokens[i + size - 1][1],
                        confidence,
                        reason,
                    )
                )
                used.update(range(i, i + size))

    def _spaced(
        self,
        text: str,
        tokens: Sequence[Token],
        used: Set[int],
        out: List[Finding],
    ) -> None:
        # A run needs three single-letter tokens; with fewer there is none.
        singles = 0
        for token in tokens:
            if len(token[2]) == 1 and token[2].isalpha():
                singles += 1
                if singles >= 3:
                    break
        if singles < 3:
            return
        i = 0
        while i < len(tokens):
            j = i
            while (
                j + 1 < len(tokens)
                and j + 1 not in used
                and len(tokens[j][2]) == 1
                and len(tokens[j + 1][2]) == 1
                and tokens[j][2].isalpha()
                and tokens[j + 1][2].isalpha()
                and _GAP.match(text[tokens[j][1] : tokens[j + 1][0]])
            ):
                j += 1
            if j - i + 1 >= 3 and i not in used:
                hit = self._spaced_run(tokens, i, j)
                if hit is not None:
                    first, last, confidence = hit
                    out.append(
                        Finding(
                            CATEGORY,
                            KIND,
                            tokens[first][0],
                            tokens[last][1],
                            confidence,
                            "spaced",
                        )
                    )
                    used.update(range(first, last + 1))
                i = j + 1
            else:
                i += 1

    def _spaced_run(
        self, tokens: Sequence[Token], i: int, j: int
    ) -> Optional[Tuple[int, int, float]]:
        """The listed word spelled by tokens i..j, or by that run without a
        leading or trailing "a"/"I" ("what a s h i t show")."""
        lead = tokens[i][3] in _SPACED_FILLERS
        trail = tokens[j][3] in _SPACED_FILLERS
        spans = [(i, j), (i + 1, j) if lead else None]
        spans += [(i, j - 1) if trail else None]
        spans += [(i + 1, j - 1) if lead and trail else None]
        for span in spans:
            if span is None or span[1] - span[0] + 1 < 3:
                continue
            first, last = span
            joined = "".join(t[3] for t in tokens[first : last + 1])
            tier = None if joined in self.allowlist else self._tier(joined)
            if tier is not None:
                return (first, last, min(0.8, tier[0]))
        return None

    def detect(self, text: str) -> Tuple[Finding, ...]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokens: List[Token] = []
        for match in TOKEN_RE.finditer(text):
            group = match.group()
            length, raw, norm = (
                _forms_cached(group)
                if len(group) <= _FORMS_MAX_LENGTH
                else _forms(group)
            )
            start = match.start()
            tokens.append((start, start + length, raw, norm))
        out: List[Finding] = []
        used: Set[int] = set()
        self._phrases(tokens, used, out)
        if self.obfuscation:
            self._spaced(text, tokens, used, out)
        cache = self._verdicts()
        for index, token in enumerate(tokens):
            if index in used:
                continue
            if cache is None or len(token[2]) > _FORMS_MAX_LENGTH:
                # Long tokens are rare and would pin their text in memory.
                verdict = self._single(token)
            elif token[2] in cache:
                verdict = cache[token[2]]
            else:
                verdict = cache[token[2]] = self._single(token)
            if (
                verdict is not None
                and token[3] in _NAME_AMBIGUOUS
                and verdict[1] in TIERS
                and _in_name_context(text, tokens, index)
            ):
                verdict = (min(verdict[0], _NAME_CONFIDENCE), "name_context")
            if (
                verdict is not None
                and verdict[0] > _CODE_CONFIDENCE
                and _joined_to_code(text, token)
                and self._digit_evidence(token[2])
            ):
                verdict = (_CODE_CONFIDENCE, "code_like")
            if verdict is not None:
                out.append(
                    Finding(
                        CATEGORY,
                        KIND,
                        token[0],
                        token[1],
                        verdict[0],
                        verdict[1],
                    )
                )
        return tuple(sorted(out, key=sort_key))


def detect(text: str, **kwargs: Any) -> Tuple[Finding, ...]:
    return ProfanityDetector(**kwargs).detect(text)


__all__ = ["ProfanityDetector", "detect", "ALL_KINDS", "TIERS"]
