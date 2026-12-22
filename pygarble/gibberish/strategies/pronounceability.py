"""
Pronounceability strategy for garble detection.

Analyzes if character sequences follow English phonotactic rules
(valid consonant clusters, syllable patterns, etc.).
"""

from typing import Any, Set

from ...validation import parameter_value
from ..preprocessing import TextFeatures
from .base import BaseStrategy


def has_latin(word: str) -> bool:
    """Whether a folded word has a letter English letter statistics cover."""
    return any("a" <= c <= "z" for c in word)


def only_other_scripts(text: str) -> bool:
    """Whether the text has words, none of them with a Latin letter."""
    if text.isascii():
        return False
    tokens = TextFeatures(text).tokens
    return bool(tokens) and not any(has_latin(t.folded) for t in tokens)


# Valid English consonant clusters at word START
# Based on English phonotactics
VALID_ONSET_CLUSTERS: Set[str] = {
    # Single consonants (all are valid)
    "b",
    "c",
    "d",
    "f",
    "g",
    "h",
    "j",
    "k",
    "l",
    "m",
    "n",
    "p",
    "q",
    "r",
    "s",
    "t",
    "v",
    "w",
    "x",
    "y",
    "z",
    # Two-consonant clusters
    "bl",
    "br",
    "ch",
    "cl",
    "cr",
    "dr",
    "dw",
    "fl",
    "fr",
    "gl",
    "gr",
    "pl",
    "pr",
    "sc",
    "sh",
    "sk",
    "sl",
    "sm",
    "sn",
    "sp",
    "st",
    "sw",
    "th",
    "tr",
    "tw",
    "wh",
    "wr",
    "kn",
    "gn",
    "pn",
    "ps",
    "ph",
    "rh",
    "sq",
    "gh",
    # Three-consonant clusters
    "chl",
    "chr",
    "phl",
    "phr",
    "sch",
    "scl",
    "scr",
    "shr",
    "sph",
    "spl",
    "spr",
    "str",
    "thr",
    "thw",
    # Four-consonant clusters
    "schl",
}

# Valid English consonant clusters at word END
VALID_CODA_CLUSTERS: Set[str] = {
    # Single consonants
    "b",
    "c",
    "d",
    "f",
    "g",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "x",
    "z",
    # Two-consonant clusters
    "ch",
    "ck",
    "ct",
    "ft",
    "ht",
    "lb",
    "lc",
    "ld",
    "lf",
    "lk",
    "ll",
    "lm",
    "ln",
    "lp",
    "ls",
    "lt",
    "lv",
    "lz",
    "mb",
    "mp",
    "ms",
    "nd",
    "ng",
    "nk",
    "ns",
    "nt",
    "nz",
    "ks",
    "pt",
    "rb",
    "rc",
    "rd",
    "rf",
    "rg",
    "rk",
    "rl",
    "rm",
    "rn",
    "rp",
    "rs",
    "rt",
    "rv",
    "rz",
    "sh",
    "sk",
    "sm",
    "sp",
    "ss",
    "st",
    "th",
    "ts",
    "xt",
    "zz",
    # Three-consonant clusters
    "lls",
    "lts",
    "nds",
    "ngs",
    "nks",
    "nts",
    "rbs",
    "rds",
    "rks",
    "rms",
    "rns",
    "rps",
    "rts",
    "sks",
    "sts",
    "tch",
    "dth",
    "fth",
    "ght",
    "nth",
    "pth",
    "ths",
    "xth",
}

# Completely invalid consonant combinations (never occur in English)
FORBIDDEN_CLUSTERS: Set[str] = {
    # Unpronounceable combinations
    "bk",
    "bv",
    "bz",
    "cb",
    "cd",
    "cf",
    "cg",
    "cj",
    "cm",
    "cn",
    "cp",
    "cv",
    "cz",
    "db",
    "dc",
    "df",
    "dg",
    "dj",
    "dk",
    "dl",
    "dm",
    "dn",
    "dp",
    "dt",
    "dv",
    "dx",
    "dz",
    "fb",
    "fc",
    "fd",
    "fg",
    "fj",
    "fk",
    "fm",
    "fn",
    "fp",
    "fv",
    "fw",
    "fx",
    "fz",
    "gb",
    "gc",
    "gd",
    "gf",
    "gj",
    "gk",
    "gm",
    "gp",
    "gt",
    "gv",
    "gw",
    "gx",
    "gz",
    "hb",
    "hc",
    "hd",
    "hf",
    "hg",
    "hh",
    "hj",
    "hk",
    "hl",
    "hm",
    "hn",
    "hp",
    "hs",
    "ht",
    "hv",
    "hw",
    "hx",
    "hz",
    # Note: "hr" removed - appears in valid clusters like "thr", "chr", "phr"
    "jb",
    "jc",
    "jd",
    "jf",
    "jg",
    "jh",
    "jj",
    "jk",
    "jl",
    "jm",
    "jn",
    "jp",
    "jr",
    "js",
    "jt",
    "jv",
    "jw",
    "jx",
    "jz",
    "kb",
    "kc",
    "kd",
    "kf",
    "kg",
    "kh",
    "kj",
    "kk",
    "kl",
    "km",
    "kp",
    "kq",
    "kr",
    "ks",
    "kt",
    "kv",
    "kw",
    "kx",
    "kz",
    "lj",
    "lq",
    "lx",
    "mf",
    "mg",
    "mj",
    "mk",
    "ml",
    "mq",
    "mr",
    "mt",
    "mv",
    "mw",
    "mx",
    "mz",
    "nf",
    "nj",
    "nl",
    "nm",
    "np",
    "nq",
    "nr",
    "nv",
    "nw",
    "nx",
    "pb",
    "pc",
    "pd",
    "pf",
    "pg",
    "pj",
    "pk",
    "pm",
    "pp",
    "pq",
    "pt",
    "pv",
    "pw",
    "px",
    "pz",
    # Note: "pn" removed - valid onset (pneumonia, pneumatic)
    "qb",
    "qc",
    "qd",
    "qe",
    "qf",
    "qg",
    "qh",
    "qi",
    "qj",
    "qk",
    "ql",
    "qm",
    "qn",
    "qo",
    "qp",
    "qq",
    "qr",
    "qs",
    "qt",
    "qv",
    "qw",
    "qx",
    "qy",
    "qz",
    "rj",
    "rq",
    "rx",
    "sb",
    "sd",
    "sf",
    "sg",
    "sj",
    "sr",
    "sv",
    "sx",
    "sz",
    "tb",
    "tc",
    "td",
    "tf",
    "tg",
    "tj",
    "tk",
    "tl",
    "tm",
    "tn",
    "tp",
    "tq",
    "tt",
    "tv",
    "tx",
    "tz",
    "vb",
    "vc",
    "vd",
    "vf",
    "vg",
    "vh",
    "vj",
    "vk",
    "vl",
    "vm",
    "vn",
    "vp",
    "vq",
    "vr",
    "vs",
    "vt",
    "vv",
    "vw",
    "vx",
    "vz",
    "wb",
    "wc",
    "wd",
    "wf",
    "wg",
    "wj",
    "wk",
    "wl",
    "wm",
    "wn",
    "wp",
    "wq",
    "ws",
    "wt",
    "wv",
    "ww",
    "wx",
    "wz",
    "xb",
    "xc",
    "xd",
    "xf",
    "xg",
    "xh",
    "xj",
    "xk",
    "xl",
    "xm",
    "xn",
    "xp",
    "xq",
    "xr",
    "xs",
    "xv",
    "xw",
    "xx",
    "xz",
    # Note: "y" bigrams removed - "y" acts as a vowel in non-initial
    # positions (rhythm, sync, myth), so yn/ys/yt/ym etc. are valid
    "zb",
    "zc",
    "zd",
    "zf",
    "zg",
    "zh",
    "zj",
    "zk",
    "zl",
    "zm",
    "zn",
    "zp",
    "zq",
    "zr",
    "zs",
    "zt",
    "zv",
    "zw",
    "zx",
}

VOWELS = set("aeiou")
CONSONANTS = set("bcdfghjklmnpqrstvwxyz")


class PronouncabilityStrategy(BaseStrategy):
    """
    Detect garbled text based on pronounceability.

    Analyzes if text follows English phonotactic rules:
    - Valid consonant clusters at word boundaries
    - Reasonable vowel distribution
    - No impossible consonant sequences

    Parameters
    ----------
    forbidden_cluster_threshold : int, optional
        Number of forbidden clusters to flag as garbled.
        Default is 2.

    min_word_length : int, optional
        Shortest word judged (default 4; 2-3 letter unknowns are usually
        abbreviations).

    vowel_min_ratio : float, optional
        Minimum vowel ratio for pronounceable text.
        Default is 0.1.

    Examples
    --------
    >>> from pygarble import GarbleDetector, Strategy
    >>> detector = GarbleDetector(Strategy.PRONOUNCEABILITY)
    >>> detector.predict("xkcd qwfp zxcv")  # Unpronounceable
    True
    >>> detector.predict("hello world")
    False
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.forbidden_cluster_threshold: int = parameter_value(
            "forbidden_cluster_threshold",
            kwargs.get("forbidden_cluster_threshold", 2),
            2,
        )
        self.min_word_length: int = parameter_value(
            "min_word_length", kwargs.get("min_word_length", 4), 4
        )
        self.vowel_min_ratio: float = parameter_value(
            "vowel_min_ratio", kwargs.get("vowel_min_ratio", 0.1), 0.1
        )

        if self.forbidden_cluster_threshold < 1:
            raise ValueError("forbidden_cluster_threshold must be at least 1")
        if self.min_word_length < 2:
            raise ValueError("min_word_length must be at least 2")
        if not 0.0 <= self.vowel_min_ratio <= 1.0:
            raise ValueError("vowel_min_ratio must be between 0.0 and 1.0")

    def applicable(self, text: str) -> bool:
        """Text written only in other scripts is no evidence either way."""
        self._validate_input(text)
        return not only_other_scripts(text)

    @staticmethod
    def _is_vowel(char: str, position: int) -> bool:
        """Check if a character acts as a vowel at a word position.

        'y' acts as a vowel when not word-initial (rhythm, sync,
        myth) - the standard heuristic.
        """
        if char in VOWELS:
            return True
        return char == "y" and position > 0

    def _get_word_onset(self, word: str) -> str:
        """Get consonant cluster at start of word."""
        onset = ""
        for i, char in enumerate(word.lower()):
            if char in CONSONANTS and not self._is_vowel(char, i):
                onset += char
            else:
                break
        return onset

    def _get_word_coda(self, word: str) -> str:
        """Get consonant cluster at end of word."""
        lowered = word.lower()
        # Find where the trailing consonant run starts, then slice once;
        # prepending one character at a time is quadratic in its length.
        start = len(lowered)
        while start > 0:
            char = lowered[start - 1]
            if char in CONSONANTS and not self._is_vowel(char, start - 1):
                start -= 1
            else:
                break
        return lowered[start:]

    def _count_forbidden_clusters(self, text: str) -> int:
        """Count forbidden consonant clusters at word boundaries."""
        count = 0
        words = text.lower().split()

        for word in words:
            alpha_word = "".join(c for c in word if c.isalpha())
            if len(alpha_word) < self.min_word_length:
                continue

            # Only check onset and coda positions.
            # Internal clusters often have valid cross-syllable
            # bigrams (e.g. "ht" in "night", "ks" in "books").
            onset = self._get_word_onset(alpha_word)
            coda = self._get_word_coda(alpha_word)

            # Whole clusters that are valid onsets/codas (e.g. "pn"
            # in pneumonia, "ths" in myths) are never violations.
            if len(onset) >= 2 and onset not in VALID_ONSET_CLUSTERS:
                for i in range(len(onset) - 1):
                    bigram = onset[i : i + 2]
                    if (
                        bigram in FORBIDDEN_CLUSTERS
                        and bigram not in VALID_ONSET_CLUSTERS
                    ):
                        count += 1

            # Skip coda check if it's the same as onset
            # (all-consonant word) to avoid double-counting
            if (
                coda != onset
                and len(coda) >= 2
                and coda not in VALID_CODA_CLUSTERS
            ):
                for i in range(len(coda) - 1):
                    bigram = coda[i : i + 2]
                    if (
                        bigram in FORBIDDEN_CLUSTERS
                        and bigram not in VALID_CODA_CLUSTERS
                    ):
                        count += 1

        return count

    def _check_vowel_ratio(self, text: str) -> float:
        """Check if text has reasonable vowel distribution."""
        vowel_count = 0
        total_count = 0
        for word in text.lower().split():
            alpha_word = [c for c in word if c.isalpha()]
            for i, char in enumerate(alpha_word):
                total_count += 1
                if self._is_vowel(char, i):
                    vowel_count += 1

        if total_count == 0:
            return 0.0

        ratio = vowel_count / total_count

        if ratio < self.vowel_min_ratio:
            # Very low vowel ratio = unpronounceable
            return 1.0 - (ratio / self.vowel_min_ratio)
        return 0.0

    def _check_onset_validity(self, text: str) -> float:
        """Check if word onsets are valid English clusters."""
        words = text.lower().split()
        invalid_count = 0
        checked_count = 0

        for word in words:
            alpha_word = "".join(c for c in word if c.isalpha())
            if len(alpha_word) < self.min_word_length:
                continue

            onset = self._get_word_onset(alpha_word)
            if len(onset) >= 2:
                checked_count += 1
                if onset not in VALID_ONSET_CLUSTERS:
                    invalid_count += 1

        if checked_count == 0:
            return 0.0

        return invalid_count / checked_count

    def _predict_proba_impl(self, text: str) -> float:
        """
        Compute garble probability based on pronounceability.
        """
        if not text or len(text) < 3:
            return 0.0

        # Phonotactic rules only apply to words the dictionary can't
        # vouch for: loanwords ("fjord"), acronyms (HTTP), proper nouns
        # (Nguyen, McDonald), and URLs all violate English phonotactics
        # legitimately.
        novel = self._novel_words(text, skip_titlecase=True)
        # 2-3 letter unknowns are usually abbreviations ("sq", "ft"),
        # not words phonotactics can judge; hence the default of 4.
        # Vowels are only known for a-z, so words in other scripts are out.
        novel = [
            w for w in novel if len(w) >= self.min_word_length and has_latin(w)
        ]
        if not novel:
            return 0.0
        text = " ".join(novel)

        # Only analyze if text has enough alphabetic content
        alpha_chars = [c for c in text if c.isalpha()]
        if len(alpha_chars) < 4:
            return 0.0

        scores = []

        # Check forbidden clusters
        forbidden_count = self._count_forbidden_clusters(text)
        if forbidden_count >= self.forbidden_cluster_threshold:
            forbidden_score = min(1.0, 0.6 + (forbidden_count * 0.1))
            scores.append(forbidden_score)

        # Check vowel ratio
        vowel_score = self._check_vowel_ratio(text)
        if vowel_score > 0:
            scores.append(vowel_score)

        # Check onset validity
        onset_score = self._check_onset_validity(text)
        if onset_score > 0.3:  # More than 30% invalid onsets
            scores.append(onset_score)

        # Combine scores
        if not scores:
            return 0.0

        # Use weighted combination favoring the strongest signal
        max_score = max(scores)
        avg_score = sum(scores) / len(scores)

        # Blend max and average (max has more weight)
        return 0.7 * max_score + 0.3 * avg_score


# Correctly spelled name; the misspelled class name is kept for
# backward compatibility.
PronounceabilityStrategy = PronouncabilityStrategy
