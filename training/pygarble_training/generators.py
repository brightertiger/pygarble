"""Text generators, deterministic for a seed (they draw only from the
`random.Random` passed in).

- `gibberish(rng, ctx)`: a positive (label 1) for one bullet of the label
  policy, as (text, generator name).
- `augment(rng, text)`: a clean augmentation (label stays 0), as (text,
  augmentation name).
- `hard_negative(rng)`: a synthetic clean hard negative (label 0), as (text,
  kind).

`ctx` gives the generators that start from real text a clean row:
`ctx.clean(rng)` (any row) and `ctx.nonlatin(rng)` (a row that is mostly
non-Latin script), and `ctx.markov`, a character model built from clean rows
(`markov_model`).
"""

import base64
import hashlib
import string
import unicodedata
import uuid

LOWER = string.ascii_lowercase
UPPER = string.ascii_uppercase
DIGITS = string.digits
# Symbols outside the base64 and URL alphabets: a long run of letters and
# digits on its own is a bare machine token (clean, see README), so random
# alphanumerics that form one long token always carry one of these.
SYMBOLS = "!@#$%^&*~;:,?<>[]{}|\\\"'`()"
VOWELS = "aeiou"
# English letter frequencies (per mille), for letter soup that looks typed.
FREQ = (
    "e" * 12
    + "t" * 9
    + "a" * 8
    + "o" * 8
    + "i" * 7
    + "n" * 7
    + "s" * 6
    + "h" * 6
    + "r" * 6
    + "d" * 4
    + "l" * 4
    + "c" * 3
    + "u" * 3
    + "m" * 2
    + "w" * 2
    + "f" * 2
    + "g" * 2
    + "y" * 2
    + "p" * 2
    + "b"
    + "v"
    + "k"
    + "j"
    + "x"
    + "q"
    + "z"
)
KEYBOARDS = (
    ("qwertyuiop", "asdfghjkl", "zxcvbnm"),
    ("azertyuiop", "qsdfghjklm", "wxcvbn"),
    ("qwertzuiop", "asdfghjkl", "yxcvbnm"),
    ("йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"),
)
SCRIPTS = {
    "cyrillic": "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    "greek": "αβγδεζηθικλμνξοπρστυφχψω",
    "arabic": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
    "hebrew": "אבגדהוזחטיכלמנסעפצקרשת",
    "devanagari": "अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह",
    "thai": "กขคฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ",
    "hiragana": "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほ",
    "katakana": "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホ",
}
# Laughter, sleep and other repeated letters people type on purpose: junk
# repetition never uses them.
MEANINGFUL_RUNS = "aehikmouwxz"
LAUGHTER = (
    "haha",
    "hahaha",
    "hahahaha",
    "hehehe",
    "hehe",
    "lol",
    "lolol",
    "lmao",
    "lmfao",
    "rofl",
    "jajaja",
    "jejeje",
    "kkkkk",
    "wkwkwk",
    "555555",
    "ahahah",
    "xD",
    "XD",
    ":D",
    "hihihi",
    "mdr",
    "ㅋㅋㅋ",
    "www",
)
SHORT_ANSWERS = (
    "ok",
    "okay",
    "OK",
    "k",
    "kk",
    "yes",
    "Yes",
    "no",
    "No",
    "n/a",
    "N/A",
    "NA",
    "na",
    "idk",
    "IDK",
    "yep",
    "nope",
    "sure",
    "thx",
    "ty",
    "np",
    "brb",
    "-",
    "none",
    "None",
    "nil",
    "same",
    "+1",
    "?",
    "??",
    "...",
    "test",
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank you",
    "maybe",
    "done",
    "nah",
    "yeah",
    "ya",
    "yup",
    "omg",
    "tbd",
    "TBD",
    "asap",
    "fyi",
    "x",
    "0",
    "1",
    "no idea",
    "not sure",
    "dunno",
    "good",
    "fine",
    "nothing",
    "all good",
    "noted",
    "agreed",
    "+",
    "lgtm",
    "LGTM",
    "ack",
    "y",
    "n",
    "si",
    "oui",
    "ja",
    "nein",
    "да",
    "нет",
    "はい",
    "好的",
    "네",
)
EMOJI = (
    "😂",
    "❤️",
    "🤣",
    "👍",
    "😭",
    "🙏",
    "😘",
    "🥰",
    "😍",
    "😊",
    "🎉",
    "🔥",
    "😁",
    "💕",
    "🥺",
    "😅",
    "🤔",
    "🙄",
    "😎",
    "💯",
    "✨",
    "😢",
    "👏",
    "🙌",
    "🤷",
    "😴",
    "🍕",
    "⚽",
    "🚀",
    "✅",
)
FIRST = (
    "James",
    "Mary",
    "Olivia",
    "Liam",
    "Sofia",
    "Mateo",
    "Lucia",
    "Diego",
    "Wei",
    "Mei",
    "Jun",
    "Xiaoming",
    "Aarav",
    "Priya",
    "Ananya",
    "Rohan",
    "Mohammed",
    "Fatima",
    "Omar",
    "Aisha",
    "Yuki",
    "Haruto",
    "Sakura",
    "Chidi",
    "Ngozi",
    "Kwame",
    "Amara",
    "Olga",
    "Dmitri",
    "Anya",
    "Ivan",
    "Minh",
    "Linh",
    "Thanh",
    "Ji-woo",
    "Seo-yeon",
    "Min-jun",
    "Lars",
    "Ingrid",
    "Siobhan",
    "Tadhg",
    "Kai",
    "Leilani",
    "Tupac",
    "Ximena",
    "Zeynep",
    "Emre",
    "Noa",
    "Yosef",
    "Thandiwe",
    "Sipho",
)
LAST = (
    "Smith",
    "Johnson",
    "Garcia",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Wang",
    "Li",
    "Zhang",
    "Chen",
    "Patel",
    "Sharma",
    "Iyer",
    "Reddy",
    "Khan",
    "Hassan",
    "Al-Farsi",
    "Haddad",
    "Tanaka",
    "Suzuki",
    "Sato",
    "Okafor",
    "Adeyemi",
    "Mensah",
    "Ivanova",
    "Petrov",
    "Kowalski",
    "Nguyen",
    "Tran",
    "Pham",
    "Kim",
    "Park",
    "Choi",
    "Andersson",
    "Nielsen",
    "O'Brien",
    "Murphy",
    "Kahale",
    "Quispe",
    "Yilmaz",
    "Demir",
    "Cohen",
    "Levi",
    "Dlamini",
    "Ndlovu",
    "Muller",
    "Schmidt",
    "Rossi",
    "Silva",
    "Santos",
)
WORDS = (
    "the",
    "and",
    "for",
    "you",
    "that",
    "this",
    "with",
    "have",
    "just",
    "like",
    "good",
    "time",
    "great",
    "love",
    "really",
    "today",
    "people",
    "know",
    "think",
    "work",
    "new",
    "day",
    "home",
    "game",
    "team",
    "music",
    "food",
    "best",
    "happy",
    "night",
    "week",
    "news",
    "free",
    "life",
    "world",
    "city",
    "school",
    "photo",
    "travel",
    "summer",
    "coffee",
    "weekend",
    "friends",
    "family",
    "update",
    "order",
    "account",
    "price",
    "help",
    "please",
    "thanks",
    "check",
    "need",
    "want",
    "going",
    "made",
)
BRANDS = (
    ("Galaxy", ("A", "S", "Z Fold", "Z Flip", "Note ", "Tab S")),
    ("iPhone", ("", " Pro", " Pro Max", " mini", " Plus")),
    ("Pixel", ("", " Pro", "a")),
    ("ThinkPad", ("X", "T", "E", "P")),
    ("Redmi Note", ("",)),
    ("RTX", ("",)),
    ("GTX", ("",)),
    ("Ryzen", (" 5 ", " 7 ", " 9 ")),
    ("Core i", ("5-", "7-", "9-")),
    ("Dyson", (" V", " Airwrap HS")),
    ("PlayStation", (" ",)),
    ("Xbox Series", (" X", " S")),
    ("Canon EOS", (" R", " ", " M")),
    ("Nikon", (" Z", " D")),
    ("Sony", (" WH-", " A", " FX")),
    ("Bose", (" QC", " SoundLink ")),
    ("Kindle", (" Paperwhite ", " Scribe", " ")),
    ("Corolla", (" ",)),
    ("Model", (" 3", " Y", " S")),
    ("Air Jordan", (" ",)),
    ("Lenovo Legion", (" 5i Gen ", " Pro 7i ")),
    ("MacBook", (" Air M", " Pro M")),
    ("Surface", (" Pro ", " Laptop ")),
    ("Instant Pot", (" Duo ", " Pro ")),
)
UNITS = ("GB", "TB", "mAh", "W", "Hz", "mm", "ml", "kg", "inch", '"')
TLDS = ("com", "org", "net", "io", "co.uk", "de", "in", "com.br", "fr", "jp")
SLUGS = (
    "about",
    "blog",
    "news",
    "products",
    "help",
    "docs",
    "account",
    "settings",
    "search",
    "cart",
    "checkout",
    "2024",
    "posts",
    "watch",
    "article",
    "download",
    "en",
    "user",
    "profile",
    "category",
    "sale",
)
STREETS = (
    "Main Street",
    "Oak Avenue",
    "Baker Street",
    "Elm Road",
    "Park Lane",
    "High Street",
    "Maple Drive",
    "Station Road",
    "Church Lane",
    "Hauptstraße",
    "Rue de la Paix",
    "Calle Mayor",
    "Via Roma",
    "MG Road",
    "Nehru Place",
    "Rua Augusta",
    "King Street W",
)
CITIES = (
    ("Springfield, IL", "62704"),
    ("London", "NW1 6XE"),
    ("Berlin", "10115"),
    ("Paris", "75002"),
    ("Madrid", "28013"),
    ("Mumbai", "400001"),
    ("Bengaluru", "560001"),
    ("Toronto, ON", "M5V 2T6"),
    ("São Paulo, SP", "01310-100"),
    ("Sydney NSW", "2000"),
    ("Austin, TX", "78701"),
    ("Lagos", "100001"),
    ("Tokyo", "100-0005"),
)
ACRONYMS = (
    "NASA",
    "FAQ",
    "ASAP",
    "AFAIK",
    "IMHO",
    "BRB",
    "TL;DR",
    "LGTM",
    "FYI",
    "R&D",
    "CEO",
    "HR",
    "PDF",
    "USB",
    "HDMI",
    "API",
    "SQL",
    "GDPR",
    "NATO",
    "UNESCO",
    "WHO",
    "FIFA",
    "NBA",
    "BBC",
    "CNN",
    "ETA",
    "RSVP",
    "DIY",
    "AKA",
    "TBA",
    "OOO",
    "EOD",
    "KPI",
    "ROI",
    "B2B",
    "SaaS",
    "IIRC",
    "SMH",
    "IKR",
    "NGL",
    "GOAT",
    "PTO",
    "WFH",
    "AI",
    "ML",
    "UX",
    "QA",
    "CI/CD",
)
CODE_IDS = (
    "IMG{d8}",
    "IMG_{d4}.JPG",
    "DSC{d5}",
    "VID_{d8}_{d6}.mp4",
    "ORD-{y}-{d5}",
    "INV-{d5}",
    "PO {y}/{d3}",
    "SKU {d4}-{d2}-{L}",
    "TKT#{d5}",
    "{LL}-{d4}",
    "{LLL}{d6}",
    "REF {LL}{d7}",
    "#{d6}",
    "Case {d8}",
    "Ticket {d6}",
    "Flight {LL}{d3}",
    "Room {d3}B",
    "Invoice No. {d4}/{y}",
    "AWB {d10}",
    "PNR {LLL}{d3}",
    "Screenshot_{y}{d4}-{d6}.png",
    "report_final_v{d1}.docx",
    "v{d1}.{d1}.{d2}",
    "build {d4}",
    "{LL}{d2} {d1}{LL}",
)
CODE_LINES = (
    "for i in range({n}):",
    "if (x > {n}) {{ return null; }}",
    "SELECT * FROM users WHERE id = {n};",
    "const total = items.length;",
    'git commit -m "fix typo"',
    'print(f"done in {{t:.2f}}s")',
    "import numpy as np",
    "return a + b",
    "x = [i * 2 for i in data]",
    "ls -la /var/log",
    "npm install --save-dev eslint",
    "def main(args):",
    "public static void main(String[] args) {{",
    "while (n-- > 0) sum += n;",
    '<div class="row">',
    "}} else {{",
    "#include <stdio.h>",
    "let mut v = Vec::new();",
    "echo $HOME",
    "docker run -p {n}:{n} app",
    "UPDATE orders SET status = 'paid';",
)


def _digits(rng, n):
    return "".join(rng.choice(DIGITS) for _ in range(n))


def _fill(rng, pattern):
    out = pattern
    for k in range(10, 0, -1):
        while "{d%d}" % k in out:
            out = out.replace("{d%d}" % k, _digits(rng, k), 1)
    for key, n in (("{LLL}", 3), ("{LL}", 2), ("{L}", 1)):
        while key in out:
            letters = "".join(rng.choice(UPPER) for _ in range(n))
            out = out.replace(key, letters, 1)
    while "{y}" in out:
        out = out.replace("{y}", str(rng.randint(2015, 2026)), 1)
    while "{n}" in out:
        out = out.replace("{n}", str(rng.randint(1, 9999)), 1)
    return out


def _case(rng, text):
    r = rng.random()
    if r < 0.5:
        return text.lower()
    if r < 0.65:
        return text.upper()
    if r < 0.8:
        return text.title()
    return "".join(c.upper() if rng.random() < 0.5 else c for c in text)


def _n_tokens(rng, lo=1, hi=60):
    r = rng.random()
    if r < 0.15:
        n = 1
    elif r < 0.5:
        n = rng.randint(2, 5)
    elif r < 0.85:
        n = rng.randint(6, 20)
    else:
        n = rng.randint(21, 60)
    return max(lo, min(hi, n))


def _join(rng, tokens):
    """Spacing: spaces mostly, sometimes none or punctuation between."""
    r = rng.random()
    if r < 0.75 or len(tokens) == 1:
        return " ".join(tokens)
    if r < 0.85:
        return "".join(tokens)
    seps = (", ", ". ", "  ", "\t", "-", "_", "! ", "? ", "; ")
    out = tokens[0]
    for t in tokens[1:]:
        out += rng.choice(seps) + t
    return out


def is_latin(text):
    """Most letters of the first 300 characters are Latin."""
    letters = [c for c in text[:300] if c.isalpha()]
    if not letters:
        return True
    latin = sum(
        1
        for c in letters
        if c.isascii() or "LATIN" in unicodedata.name(c, "")
    )
    return latin >= 0.5 * len(letters)


# --- gibberish (label 1) ---------------------------------------------------


def _letter_token(rng, lo=1, hi=12, alphabet=None):
    n = rng.randint(lo, hi)
    if alphabet is None:
        alphabet = FREQ if rng.random() < 0.6 else LOWER
    return "".join(rng.choice(alphabet) for _ in range(n))


def random_letters(rng, ctx):
    n = _n_tokens(rng)
    lo = 5 if n == 1 else 1  # one short all-letter token may be an acronym
    tokens = [_letter_token(rng, lo, 12) for _ in range(n)]
    return _case(rng, _join(rng, tokens))


def random_script(rng, ctx):
    name = rng.choice(sorted(SCRIPTS))
    alphabet = SCRIPTS[name]
    n = _n_tokens(rng, 1, 40)
    tokens = [_letter_token(rng, 4 if n == 1 else 2, 9, alphabet)]
    tokens += [_letter_token(rng, 2, 9, alphabet) for _ in range(n - 1)]
    if name in ("hiragana", "katakana", "thai"):
        return "".join(tokens) if rng.random() < 0.7 else " ".join(tokens)
    return " ".join(tokens)


def _mash_token(rng):
    rows = rng.choice(KEYBOARDS[:3] if rng.random() < 0.9 else KEYBOARDS)
    r = rng.random()
    if r < 0.4:  # a walk along one row: asdfgh, poiuy
        row = rng.choice(rows)
        k = rng.randint(3, min(8, len(row)))
        s = rng.randint(0, len(row) - k)
        tok = row[s : s + k]
        tok = tok[::-1] if rng.random() < 0.3 else tok
    elif r < 0.75:  # a short chunk typed again: sdfsdf, jkljkl
        row = rng.choice(rows)
        k = rng.randint(2, 4)
        s = rng.randint(0, len(row) - k)
        tok = row[s : s + k] * rng.randint(2, 4)
    else:  # hands on the keys: letters near each other, at random
        row = rng.choice(rows)
        s = rng.randint(0, len(row) - 4)
        tok = "".join(
            rng.choice(row[s : s + 5]) for _ in range(rng.randint(4, 10))
        )
    return tok


def keyboard_mash(rng, ctx):
    n = _n_tokens(rng, 1, 30)
    return _case(rng, _join(rng, [_mash_token(rng) for _ in range(n)]))


def _alnum_token(rng, hi=12):
    pool = rng.choice(
        (LOWER + DIGITS, LOWER + UPPER + DIGITS, LOWER + DIGITS + SYMBOLS)
    )
    tok = "".join(rng.choice(pool) for _ in range(rng.randint(1, hi)))
    return tok


def random_alnum(rng, ctx):
    n = _n_tokens(rng, 1, 40)
    tokens = [_alnum_token(rng) for _ in range(n)]
    text = _join(rng, tokens)
    if " " not in text and len(text) > 8:
        # never a bare machine token: break the run with symbols
        cut = rng.randint(1, len(text) - 1)
        mid = "".join(rng.choice(SYMBOLS) for _ in range(rng.randint(1, 3)))
        text = text[:cut] + mid + text[cut:]
    if len(text) < 3:
        text += "".join(rng.choice(SYMBOLS + DIGITS) for _ in range(3))
    return text


def _words(text):
    return text.split()


def _crop_words(rng, words, lo=1, hi=60):
    if len(words) <= lo:
        return words
    k = rng.randint(lo, min(hi, len(words)))
    s = rng.randint(0, len(words) - k)
    return words[s : s + k]


def _scramble_word(rng, w):
    letters = list(w)
    if len(set(letters)) < 2:
        return w
    for _ in range(5):
        rng.shuffle(letters)
        if "".join(letters) != w:
            break
    return "".join(letters)


def scrambled_words(rng, ctx):
    words = _crop_words(rng, _words(ctx.clean(rng)), 2, 40)
    if not any(len(w) >= 4 for w in words):
        words = [_letter_token(rng, 4, 9) for _ in range(rng.randint(2, 8))]
    out = [_scramble_word(rng, w) if len(w) >= 3 else w for w in words]
    long = [i for i, w in enumerate(words) if len(w) >= 3]
    # short words survive scrambling; keep most of the text junk
    shorts = [i for i, w in enumerate(words) if len(w) < 3]
    while shorts and len(shorts) > 0.3 * len(words):
        i = shorts.pop(rng.randrange(len(shorts)))
        out[i] = _letter_token(rng, 3, 6)
    if not long and len(out) == 1:
        out = [_letter_token(rng, 5, 9)]
    return " ".join(out)


def char_noise(rng, ctx):
    words = _crop_words(rng, _words(ctx.clean(rng)), 2, 40)
    text = " ".join(words) or _letter_token(rng, 5, 12)
    p = rng.uniform(0.45, 0.8)
    noise = LOWER + DIGITS + "!@#$%^&*~"
    out = []
    for c in text:
        r = rng.random()
        if c == " " and r < 0.7:
            out.append(c)
        elif r < p * 0.6:
            out.append(rng.choice(noise))
        elif r < p * 0.8:
            out.append(c + rng.choice(noise))
        elif r < p:
            continue
        else:
            out.append(c)
    text = "".join(out).strip()
    return text or _letter_token(rng, 5, 12)


def to_mojibake(text, rng):
    """UTF-8 bytes read with a single-byte codec (cp1252, else Latin-1)."""
    codec = "cp1252" if rng.random() < 0.7 else "latin-1"
    data = text.encode("utf-8")
    if codec == "latin-1":
        return data.decode("latin-1")
    out = []
    for b in data:
        try:
            out.append(bytes([b]).decode("cp1252"))
        except UnicodeDecodeError:
            out.append(chr(b))
    return "".join(out)


FALLBACK_NONLATIN = (
    "Привет, как дела? Давно не виделись",
    "Καλημέρα σε όλους, τι κάνετε;",
    "今日はとても良い天気ですね",
    "مرحبا كيف حالك اليوم",
    "नमस्ते आप कैसे हैं",
    "안녕하세요 반갑습니다",
    "这是一个很好的例子",
)


def mojibake(rng, ctx):
    text = ctx.nonlatin(rng) or rng.choice(FALLBACK_NONLATIN)
    if " " in text:
        text = " ".join(_crop_words(rng, _words(text), 1, 25))
    else:
        k = rng.randint(4, min(60, max(4, len(text))))
        s = rng.randint(0, max(0, len(text) - k))
        text = text[s : s + k]
    out = to_mojibake(text, rng)
    if rng.random() < 0.1:  # mangled twice
        out = to_mojibake(out, rng)
    return out


def repetition(rng, ctx):
    r = rng.random()
    if r < 0.4:  # asdasdasd
        while True:
            chunk = "".join(
                rng.choice(LOWER) for _ in range(rng.randint(2, 4))
            )
            if not any(chunk in w for w in LAUGHTER):
                break
        text = chunk * rng.randint(3, 10)
        text = text[: rng.randint(len(chunk) * 3, len(text))]
    elif r < 0.65:  # jjjjjjjjj
        c = rng.choice([x for x in LOWER if x not in MEANINGFUL_RUNS])
        text = c * rng.randint(6, 30)
    elif r < 0.9:  # !!!@@@###
        syms = "!@#$%^&*~?=+-_/\\|<>"
        parts = [
            rng.choice(syms) * rng.randint(2, 5)
            for _ in range(rng.randint(2, 5))
        ]
        text = "".join(parts)
    else:  # several repeated junk runs
        text = " ".join(
            rng.choice([x for x in LOWER if x not in MEANINGFUL_RUNS])
            * rng.randint(4, 10)
            for _ in range(rng.randint(2, 6))
        )
    if rng.random() < 0.3:
        text = text.upper()
    return text


def _junk_token(rng):
    return rng.choice(
        (_letter_token(rng, 3, 10), _mash_token(rng), _alnum_token(rng, 10))
    )


def mixed(rng, ctx):
    """Real words with at least 60 percent of the tokens junk."""
    words = _crop_words(rng, _words(ctx.clean(rng)), 3, 40)
    n = max(3, len(words))
    words = (words + [_junk_token(rng) for _ in range(n)])[:n]
    share = rng.uniform(0.6, 0.95)
    k = max(int(n * share + 0.999), (3 * n + 4) // 5)
    junk = rng.sample(range(n), min(n, k))
    out = list(words)
    for i in junk:
        out[i] = _junk_token(rng)
    return " ".join(out)


def markov_model(texts, order=2):
    """Character transitions of the lowercase Latin words of `texts`, and
    the words themselves (markov() never emits one of them)."""
    nxt, words = {}, set()
    for text in texts:
        for w in text.lower().split():
            w = "".join(c for c in w if c in LOWER)
            if len(w) < 2:
                continue
            words.add(w)
            w = "^" * order + w + "$"
            for i in range(order, len(w)):
                nxt.setdefault(w[i - order : i], []).append(w[i])
    return {"order": order, "next": nxt, "words": words} if nxt else None


def _markov_word(rng, model):
    order, nxt = model["order"], model["next"]
    state, w = "^" * order, ""
    while len(w) < 14:
        c = rng.choice(nxt.get(state, ["$"]))
        if c == "$":
            break
        w += c
        state = (state + c)[-order:]
    return w


def markov(rng, ctx):
    """Pronounceable pseudo-words from a character model of clean rows."""
    model = ctx.markov
    if not model:
        return random_letters(rng, ctx)
    tokens = []
    for _ in range(_n_tokens(rng, 1, 40)):
        for _try in range(6):
            w = _markov_word(rng, model)
            if len(w) >= 3 and w not in model["words"]:
                break
        else:
            w = _letter_token(rng, 4, 8)
        tokens.append(w)
    return _case(rng, " ".join(tokens))


GIBBERISH = {
    "random_letters": (random_letters, 0.14),
    "random_script": (random_script, 0.06),
    "keyboard_mash": (keyboard_mash, 0.14),
    "random_alnum": (random_alnum, 0.12),
    "scrambled_words": (scrambled_words, 0.12),
    "char_noise": (char_noise, 0.10),
    "mojibake": (mojibake, 0.08),
    "repetition": (repetition, 0.08),
    "mixed": (mixed, 0.08),
    "markov": (markov, 0.08),
}


def _pick(rng, table, weights=None):
    names = list(table)
    w = [(weights or {}).get(n, table[n][1]) for n in names]
    return rng.choices(names, weights=w)[0]


def gibberish(rng, ctx, weights=None):
    name = _pick(rng, GIBBERISH, weights)
    return GIBBERISH[name][0](rng, ctx), name


# --- clean hard negatives (label 0) ---------------------------------------


def bare_token(rng):
    """UUID, hex digest or base64 blob (clean: see the README ruling)."""
    r = rng.random()
    if r < 0.35:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))
    if r < 0.7:
        algo = rng.choice(("md5", "sha1", "sha256"))
        h = hashlib.new(algo, rng.getrandbits(64).to_bytes(8, "big"))
        return h.hexdigest()
    n = rng.randint(12, 64)
    return base64.b64encode(rng.getrandbits(8 * n).to_bytes(n, "big")).decode()


def _name(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _handle(rng):
    first, last = rng.choice(FIRST).lower(), rng.choice(LAST).lower()
    last = last.replace("'", "").replace("-", "")
    shape = rng.choice(
        ("{f}{l}", "{f}_{l}", "{f}.{l}", "{f}{d}", "{f}_{l}{d}", "the{f}")
    )
    return shape.format(f=first, l=last, d=rng.randint(1, 2026))


def _url(rng):
    host = rng.choice(("www.", "", "shop.", "blog.", "m.", "docs."))
    name = rng.choice(
        ("example", "mystore", "citynews", "openmaps", "acme", "foodblog")
    )
    path = "/".join(rng.choice(SLUGS) for _ in range(rng.randint(0, 3)))
    url = f"https://{host}{name}.{rng.choice(TLDS)}/{path}"
    if rng.random() < 0.3:
        url += f"?id={rng.randint(1, 99999)}"
    if rng.random() < 0.2:
        url = "https://t.co/" + "".join(
            rng.choice(LOWER + UPPER + DIGITS) for _ in range(10)
        )
    return url


def _email(rng):
    user = _handle(rng)
    dom = rng.choice(("example.com", "example.org", "mail.example.net"))
    return f"{user}@{dom}"


def _phone(rng):
    return _fill(
        rng,
        rng.choice(
            (
                "+1 ({d3}) {d3}-{d4}",
                "{d3}-{d3}-{d4}",
                "+44 7700 9{d5}",
                "020 7946 0{d3}",
                "+91 9{d4} {d5}",
                "+49 30 {d8}",
                "+33 6 {d2} {d2} {d2} {d2}",
                "+81 3-{d4}-{d4}",
                "555-01{d2}",
                "+55 11 9{d4}-{d4}",
                "(0{d2}) {d4} {d4}",
            )
        ),
    )


def _date(rng):
    y, m, d = rng.randint(1990, 2030), rng.randint(1, 12), rng.randint(1, 28)
    months = (
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    )
    return rng.choice(
        (
            f"{y}-{m:02d}-{d:02d}",
            f"{d:02d}/{m:02d}/{y}",
            f"{m}/{d}/{y}",
            f"{months[m - 1]} {d}, {y}",
            f"{d} {months[m - 1][:3]} {y}",
            f"{d:02d}.{m:02d}.{y % 100:02d}",
            f"Q{rng.randint(1, 4)} {y}",
            f"{y}-{m:02d}-{d:02d}T{rng.randint(0, 23):02d}:"
            f"{rng.randint(0, 59):02d}:00Z",
            f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d} "
            f"{rng.choice(('AM', 'PM', 'am', 'pm'))}",
        )
    )


def _address(rng):
    city, code = rng.choice(CITIES)
    num = rng.randint(1, 2500)
    street = rng.choice(STREETS)
    if rng.random() < 0.5:
        return f"{num} {street}, {city} {code}"
    return f"{street} {num}, {code} {city}"


def _product(rng):
    brand, series = rng.choice(BRANDS)
    s = rng.choice(series)
    model = (
        str(rng.randint(1, 99))
        if rng.random() < 0.6
        else _fill(rng, rng.choice(("{d4}", "{d3}0", "{d1}{L}", "{d4}XM{d1}")))
    )
    text = f"{brand} {s}{model}".replace("  ", " ")
    if rng.random() < 0.4:
        text += f" {rng.choice((64, 128, 256, 512, 1, 2))}{rng.choice(UNITS)}"
    if rng.random() < 0.2:
        text += rng.choice((" (Black)", " - Renewed", " 2-Pack", " Gen 2"))
    return text


def _number(rng):
    return rng.choice(
        (
            f"{rng.randint(1, 999)},{rng.randint(0, 999):03d}."
            f"{rng.randint(0, 99):02d}",
            f"${rng.randint(1, 999)}.{rng.randint(0, 99):02d}",
            f"€ {rng.randint(1, 500)}",
            f"{rng.uniform(0, 100):.1f}%",
            str(rng.randint(0, 10**6)),
            f"{rng.randint(1, 9)}e-{rng.randint(1, 9)}",
            f"v{rng.randint(0, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 99)}",
            f"{rng.randint(1, 99)} x {rng.randint(1, 99)} cm",
        )
    )


def _acronym(rng):
    if rng.random() < 0.8:
        return rng.choice(ACRONYMS)
    return "".join(rng.choice(UPPER) for _ in range(rng.randint(2, 4)))


def _laughter(rng):
    w = rng.choice(LAUGHTER)
    if rng.random() < 0.3:
        w = rng.choice(("sooo", "noooo", "yesss", "omggg", "pleaseee"))
        w = w + w[-1] * rng.randint(0, 5)
    return w


def _emoji(rng):
    e = "".join(rng.choice(EMOJI) for _ in range(rng.randint(1, 5)))
    if rng.random() < 0.4:
        e = (
            rng.choice(("love it", "same", "omg", "yes", "thank you"))
            + " "
            + e
        )
    return e


def _code_line(rng):
    return _fill(rng, rng.choice(CODE_LINES))


def _sentence_with_id(rng):
    """Readable text carrying one identifier (well under 20 % junk)."""
    ident = rng.choice(
        (_fill(rng, rng.choice(CODE_IDS)), bare_token(rng), _url(rng))
    )
    return _fill(
        rng,
        rng.choice(
            (
                "Your order {i} has shipped and should arrive by Friday.",
                "Please quote reference {i} when you contact our support "
                "team about this request.",
                "I attached the file {i} to the ticket, can you take a look "
                "when you get a chance?",
                "The build failed again on commit {i} after the last merge "
                "to the main branch.",
                "Check out this link {i} for the full details of the event.",
            )
        ).replace("{i}", ident),
    )


HARD_NEGATIVES = {
    "product": (_product, 0.12),
    "code_id": (lambda rng: _fill(rng, rng.choice(CODE_IDS)), 0.1),
    "handle": (lambda rng: "@" + _handle(rng), 0.06),
    "hashtag": (
        lambda rng: " ".join(
            "#" + "".join(w.title() for w in rng.sample(WORDS, 2))
            for _ in range(rng.randint(1, 3))
        ),
        0.04,
    ),
    "url": (_url, 0.08),
    "email": (_email, 0.06),
    "phone": (_phone, 0.06),
    "date": (_date, 0.06),
    "address": (_address, 0.06),
    "number": (_number, 0.04),
    "acronym": (_acronym, 0.04),
    "name": (_name, 0.06),
    "bare_token": (bare_token, 0.05),
    "short_answer": (lambda rng: rng.choice(SHORT_ANSWERS), 0.06),
    "laughter": (_laughter, 0.03),
    "emoji": (_emoji, 0.03),
    "code_line": (_code_line, 0.03),
    "sentence_with_id": (_sentence_with_id, 0.04),
}


def hard_negative(rng):
    name = _pick(rng, HARD_NEGATIVES)
    return HARD_NEGATIVES[name][0](rng), name


# --- clean augmentations (label stays 0) ----------------------------------

NEIGHBOURS = {}
for _row in KEYBOARDS[0]:
    for _i, _c in enumerate(_row):
        NEIGHBOURS[_c] = _row[max(0, _i - 1) : _i] + _row[_i + 1 : _i + 2]


def _typos(rng, text):
    words = text.split(" ")
    k = max(1, int(len(words) * rng.uniform(0.03, 0.12)))
    for i in rng.sample(range(len(words)), min(k, len(words))):
        w = words[i]
        if len(w) < 3:
            continue
        j = rng.randrange(len(w) - 1)
        op = rng.random()
        if op < 0.3:
            w = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
        elif op < 0.55:
            w = w[:j] + w[j + 1 :]
        elif op < 0.75:
            w = w[:j] + w[j] + w[j:]
        else:
            c = w[j].lower()
            w = w[:j] + rng.choice(NEIGHBOURS.get(c, c) or c) + w[j + 1 :]
        words[i] = w
    return " ".join(words)


def _recase(rng, text):
    r = rng.random()
    if r < 0.4:
        return text.lower()
    if r < 0.7:
        return text.upper()
    if r < 0.85:
        return text.title()
    return text[:1].upper() + text[1:].lower()


def _drop_punct(rng, text):
    out = "".join(
        c for c in text if not unicodedata.category(c).startswith("P")
    )
    return " ".join(out.split()) or text


def _tweet(rng, text):
    parts = []
    if rng.random() < 0.25:
        parts.append(f"RT @{_handle(rng)}:")
    for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
        parts.append("@" + _handle(rng))
    parts.append(text)
    for _ in range(rng.choice((0, 1, 1, 2, 3))):
        words = [w for w in text.split() if w.isalpha() and len(w) > 3]
        w = rng.choice(words) if words and rng.random() < 0.5 else None
        parts.append("#" + (w or rng.choice(WORDS).title()))
    if rng.random() < 0.4:
        parts.append(_url(rng))
    if rng.random() < 0.3:
        parts.append(_emoji(rng))
    return " ".join(parts)


def _elongate(rng, text):
    words = text.split(" ")
    for i in rng.sample(range(len(words)), min(len(words), rng.randint(1, 2))):
        w = words[i]
        if w and w[-1].isalpha():
            words[i] = w + w[-1] * rng.randint(2, 7)
    if rng.random() < 0.5:
        words.insert(rng.randint(0, len(words)), rng.choice(LAUGHTER))
    return " ".join(words)


def _squash(rng, text):
    words = text.split(" ")
    if len(words) < 3:
        return "".join(words)
    k = rng.randint(2, min(4, len(words)))
    s = rng.randint(0, len(words) - k)
    return " ".join(words[:s] + ["".join(words[s : s + k])] + words[s + k :])


def _embed_id(rng, text):
    words = text.split(" ")
    if len(words) < 6:
        return None
    ident = rng.choice(
        (
            _fill(rng, rng.choice(CODE_IDS)),
            bare_token(rng),
            _url(rng),
            _email(rng),
            _phone(rng),
            "@" + _handle(rng),
        )
    )
    if 4 * len(ident.split()) > len(words):  # keep it under 20 % of tokens
        return None
    words.insert(rng.randint(0, len(words)), ident)
    return " ".join(words)


def _crop(rng, text):
    words = text.split()
    if len(words) > 1:
        return " ".join(_crop_words(rng, words, 1, 30))
    if len(text) > 8 and not is_latin(text):
        k = rng.randint(2, min(40, len(text)))
        s = rng.randint(0, len(text) - k)
        return text[s : s + k]
    return text


MOJIBAKE_SWAPS = (
    ("'", "â€™"),
    ("’", "â€™"),
    ("“", "â€œ"),
    ("”", "â€\x9d"),
    ("–", "â€“"),
    ("—", "â€”"),
    ("é", "Ã©"),
    ("è", "Ã¨"),
    ("á", "Ã¡"),
    ("ü", "Ã¼"),
    ("ö", "Ã¶"),
    ("ñ", "Ã±"),
    ("…", "â€¦"),
)


def _light_mojibake(rng, text):
    """A few garbled sequences in mostly-ASCII readable text."""
    if len(text.split()) < 5 or not is_latin(text):
        return None
    out, n = text, 0
    for a, b in rng.sample(MOJIBAKE_SWAPS, len(MOJIBAKE_SWAPS)):
        if a in out and n < 3:
            out = out.replace(a, b, rng.randint(1, 2))
            n += 1
    if n == 0:
        out += " " + to_mojibake(rng.choice(EMOJI), rng)
    return out


def _add_emoji(rng, text):
    e = "".join(rng.choice(EMOJI) for _ in range(rng.randint(1, 3)))
    return text + " " + e if rng.random() < 0.8 else e + " " + text


AUGMENTATIONS = {
    "typos": (_typos, 0.16),
    "recase": (_recase, 0.1),
    "drop_punct": (_drop_punct, 0.1),
    "tweet": (_tweet, 0.12),
    "elongate": (_elongate, 0.08),
    "squash": (_squash, 0.06),
    "embed_id": (_embed_id, 0.08),
    "crop": (_crop, 0.18),
    "light_mojibake": (_light_mojibake, 0.06),
    "emoji": (_add_emoji, 0.06),
}


def augment(rng, text, steps=None):
    """One or two clean augmentations; ("", "none") never happens: when an
    augmentation does not apply the text comes back unchanged."""
    names = []
    for _ in range(steps or (1 if rng.random() < 0.7 else 2)):
        name = _pick(rng, AUGMENTATIONS)
        out = AUGMENTATIONS[name][0](rng, text)
        if out and out.strip():
            text, names = out, names + [name]
    return text, "+".join(names) or "none"


class Context:
    """Clean rows for the generators that start from real text."""

    def __init__(self, clean, nonlatin, markov=None):
        self._clean, self._nonlatin, self.markov = clean, nonlatin, markov

    def clean(self, rng):
        return self._clean(rng)

    def nonlatin(self, rng):
        return self._nonlatin(rng)


def list_context(rng, texts, markov_rows=500):
    """A Context over a list of clean texts (tests, validation, pools)."""
    texts = [t for t in texts if t.strip()]
    nonlatin = [t for t in texts if not is_latin(t)]
    latin = [t for t in texts if is_latin(t)]
    sample = rng.sample(latin, min(markov_rows, len(latin)))
    return Context(
        lambda r: r.choice(texts),
        lambda r: r.choice(nonlatin) if nonlatin else None,
        markov_model(sample),
    )
