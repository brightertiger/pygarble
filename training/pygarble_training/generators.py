"""Text generators, deterministic for a seed (they draw only from the
`random.Random` passed in).

- `gibberish(rng, ctx)`: a positive (label 1) for one bullet of the label
  policy, as (text, generator name, lang). Generators work per language and
  script: mashing on native keyboard layouts, random letters with each
  language's own frequencies, random CJK characters, scrambled words and
  character Markov text per language, character noise, mojibake of each
  script, junk repetition, random alphanumerics and mixed text. Text typed
  on the wrong keyboard layout is "neither" and never emitted.
- `augment(rng, text)`: a clean augmentation (label stays 0), as (text,
  augmentation name); script-aware.
- `hard_negative(rng)`: a synthetic clean hard negative (label 0), as (text,
  kind).

`ctx` (`build_context(rng, rows)` over clean (text, lang) rows) gives the
generators clean rows, per language, with each language's letter
frequencies and character model.
"""

import base64
import hashlib
import re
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
    "ㅋㅋㅋㅋ",
    "ㅎㅎㅎ",
    "хахаха",
    "ахаха",
    "ههههه",
    "חחחח",
    "哈哈哈",
    "笑",
    "χαχαχα",
    "kkkkkk",
    "rsrsrs",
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
        1 for c in letters if c.isascii() or "LATIN" in unicodedata.name(c, "")
    )
    return latin >= 0.5 * len(letters)


# --- scripts, layouts and languages ----------------------------------------

CORE_LANGS = (
    "en es fr de pt it nl ru uk pl tr ar fa he hi bn ta ur zh ja ko th vi id"
).split()
# the native script of each language that is not written in Latin letters
LANG_SCRIPT = {
    "ru": "cyrillic",
    "uk": "cyrillic",
    "bg": "cyrillic",
    "sr": "cyrillic",
    "kk": "cyrillic",
    "el": "greek",
    "ar": "arabic",
    "fa": "arabic",
    "ur": "arabic",
    "he": "hebrew",
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "bn": "bengali",
    "ta": "tamil",
    "th": "thai",
    "ko": "hangul",
    "ja": "japanese",
    "zh": "han",
}
SCRIPT_LANG = {
    "latin": "en",
    "cyrillic": "ru",
    "greek": "el",
    "arabic": "ar",
    "hebrew": "he",
    "devanagari": "hi",
    "bengali": "bn",
    "tamil": "ta",
    "thai": "th",
    "hangul": "ko",
    "japanese": "ja",
    "han": "zh",
}
UNSPACED_SCRIPTS = ("han", "japanese", "thai")
CASED_SCRIPTS = ("latin", "cyrillic", "greek")
NOT_LANGS = ("", "und", "mul", "code", "-", "zxx")
# Unicode blocks of each script (first, last code point)
SCRIPT_RANGES = (
    ("cyrillic", 0x0400, 0x052F),
    ("greek", 0x0370, 0x03FF),
    ("hebrew", 0x0590, 0x05FF),
    ("arabic", 0x0600, 0x06FF),
    ("arabic", 0x0750, 0x077F),
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("tamil", 0x0B80, 0x0BFF),
    ("thai", 0x0E00, 0x0E7F),
    ("hangul", 0x1100, 0x11FF),
    ("latin", 0x1E00, 0x1EFF),
    ("kana", 0x3040, 0x30FF),
    ("hangul", 0x3130, 0x318F),
    ("han", 0x3400, 0x4DBF),
    ("han", 0x4E00, 0x9FFF),
    ("hangul", 0xAC00, 0xD7AF),
    ("arabic", 0xFB50, 0xFDFF),
    ("arabic", 0xFE70, 0xFEFF),
)
# Native keyboard layouts, three letter rows each. QWERTY, AZERTY and
# QWERTZ stand for the Latin keyboards (tagged en, fr, de); Hindi and
# Bengali are InScript, Tamil is Tamil99, Thai is Kedmanee, Korean is
# dubeolsik (jamo, composed the way an IME would), Japanese is JIS kana.
LAYOUTS = {
    "en": ("qwertyuiop", "asdfghjkl", "zxcvbnm"),
    "fr": ("azertyuiop", "qsdfghjklm", "wxcvbn"),
    "de": ("qwertzuiopü", "asdfghjklöä", "yxcvbnm"),
    "ru": ("йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"),
    "uk": ("йцукенгшщзхї", "фівапролджє", "ячсмитьбю"),
    "el": ("ςερτυθιοπ", "ασδφγηξκλ", "ζχψωβνμ"),
    "ar": ("ضصثقفغعهخحجد", "شسيبلاتنمكط", "ئءؤرىةوزظ"),
    "fa": ("ضصثقفغعهخحجچ", "شسیبلاتنمکگ", "ظطزرذدپو"),
    "ur": ("قوعرتےءیہپ", "اسدفگحجکل", "زشچطبنم"),
    "he": ("קראטוןםפ", "שדגכעיחלךף", "זסבהנמצתץ"),
    "hi": ("ौैाीूबहगदजड", "ोेिुपरकतचट", "ंमनवलसय"),
    "bn": ("ৌৈাীূবহগদজড", "োেিুপরকতচট", "ংমনবলসয"),
    "ta": ("ஆஈஊஐஏளறனடணசஞ", "அஇஉஎகபமதநய", "ஔஓஒவஙலர"),
    "th": ("ๆไำพะัีรนยบลฃ", "ฟหกดเ้่าสวง", "ผปแอิืทมใฝ"),
    "ko": ("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔ", "ㅁㄴㅇㄹㅎㅗㅓㅏㅣ", "ㅋㅌㅊㅍㅠㅜㅡ"),
    "ja": (
        "たていすかんなにらせ",
        "ちとしはきくまのりれけ",
        "つさそひこみもねるめ",
    ),
}
# letters of each script when no clean row of the language is at hand
FALLBACK_ALPHABET = {
    "han": "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年",
    "japanese": "のにはをたがでてとしれさあいうかきくけこすせそなまもる日本人年大",
    "hangul": "이다는에의가을하고지기리한서사도로자어수시나요",
}
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
# laughter and other runs people type on purpose, per script: never
# emitted as gibberish
LAUGHTER_RE = re.compile(
    r"^(?:h[aeiou]|[aeiou]h|j[aeiou]|k|wk|w|ｗ|5|lol|xd|rs|ه|خ|ح|х[аеи]|"
    r"[аеи]х|ㅋ|ㅎ|ㅠ|ㅜ|哈|呵|笑|嘿|χα|ฮ|ก)+$",
    re.IGNORECASE,
)


def norm_lang(lang):
    """`pt-BR`, `zh_TW` -> `pt`, `zh`."""
    lang = (lang or "").strip().lower().replace("_", "-")
    return lang.split("-")[0] if lang not in NOT_LANGS else lang


def char_script(c):
    o = ord(c)
    if o < 0x250:
        return "latin" if c.isalpha() else None
    for name, lo, hi in SCRIPT_RANGES:
        if lo <= o <= hi:
            return name
    return None


def script_of(text):
    """The main script of the first 300 characters (latin when there are
    no letters); Japanese is han with any kana."""
    counts = {}
    for c in text[:300]:
        s = char_script(c)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return "latin"
    kana = counts.pop("kana", 0)
    if kana:
        counts["japanese"] = kana + counts.pop("han", 0)
    return max(sorted(counts), key=counts.get)


def lang_script(lang):
    return LANG_SCRIPT.get(lang, "latin")


def _in_script(c, script):
    s = char_script(c)
    if script == "japanese":
        return s in ("kana", "han")
    return s == script


def _lang_weight(lang):
    """English about a third, the other core languages evenly, the long
    tail a little."""
    if lang == "en":
        return 0.26
    if lang in CORE_LANGS:
        return 0.6 / (len(CORE_LANGS) - 1)
    return 0.003


def _pick_lang(rng, langs):
    langs = sorted(set(langs))
    return rng.choices(langs, weights=[_lang_weight(x) for x in langs])[0]


def compose_hangul(jamo):
    """What a Korean IME shows for a run of keystrokes: a consonant then a
    vowel form a syllable (with a final consonant unless a vowel follows);
    anything else stays a bare jamo."""
    out, i, n = [], 0, len(jamo)
    while i < n:
        c = jamo[i]
        if c in CHO and i + 1 < n and jamo[i + 1] in JUNG:
            lead, vow, tail, i = (
                CHO.index(c),
                JUNG.index(jamo[i + 1]),
                0,
                i + 2,
            )
            if (
                i < n
                and jamo[i] in JONG[1:]
                and not (i + 1 < n and jamo[i + 1] in JUNG)
            ):
                tail, i = JONG.index(jamo[i]), i + 1
            out.append(chr(0xAC00 + (lead * 21 + vow) * 28 + tail))
        else:
            out.append(c)
            i += 1
    return "".join(out)


# --- gibberish (label 1) ---------------------------------------------------
# Every generator takes (rng, ctx, lang=None) and returns (text, lang);
# `lang` forces the language (tests), else one is drawn.


def _letter_token(rng, lo=1, hi=12, alphabet=None):
    n = rng.randint(lo, hi)
    if alphabet is None:
        alphabet = FREQ if rng.random() < 0.6 else LOWER
    return "".join(rng.choice(alphabet) for _ in range(n))


def _alphabet(lang):
    """Static letters of a language: its layout, else a fallback."""
    script = lang_script(lang)
    if script in FALLBACK_ALPHABET:
        return FALLBACK_ALPHABET[script]
    if lang in LAYOUTS and script != "latin":
        return "".join(LAYOUTS[lang])
    key = SCRIPT_LANG.get(script, "en")
    if script != "latin" and key in LAYOUTS:
        return "".join(LAYOUTS[key])
    return FREQ


def _draw(rng, ctx, lang, k):
    """k letters of `lang` drawn with its own frequencies (counted from the
    context rows of that language), else from its static alphabet."""
    table = ctx.freq(lang) if ctx is not None else None
    if table:
        return "".join(rng.choices(table[0], cum_weights=table[1], k=k))
    alphabet = _alphabet(lang)
    return "".join(rng.choice(alphabet) for _ in range(k))


def _script_token(rng, ctx, lang, lo=2, hi=10):
    return _draw(rng, ctx, lang, rng.randint(lo, hi))


def _ctx_langs(ctx, kind="rows"):
    langs = ctx.langs(kind) if ctx is not None else []
    return langs or ["en"]


def random_letters(rng, ctx, lang=None):
    """English letter soup (the classic shape)."""
    n = _n_tokens(rng)
    lo = 5 if n == 1 else 1  # one short all-letter token may be an acronym
    tokens = [_letter_token(rng, lo, 12) for _ in range(n)]
    return _case(rng, _join(rng, tokens)), "en"


def random_chars(rng, ctx, lang=None):
    """Random letters of one language, drawn with its own frequencies."""
    lang = lang or _pick_lang(rng, set(_ctx_langs(ctx, "freq")) | set(LAYOUTS))
    script = lang_script(lang)
    if script in UNSPACED_SCRIPTS:
        text = _draw(rng, ctx, lang, rng.randint(4, 60))
        if rng.random() < 0.3:  # a few spaces
            chunks, i = [], 0
            while i < len(text):
                k = rng.randint(2, 12)
                chunks.append(text[i : i + k])
                i += k
            text = " ".join(chunks)
        return text, lang
    n = _n_tokens(rng, 1, 40)
    lo = 5 if n == 1 else 1
    tokens = [_script_token(rng, ctx, lang, lo, 11) for _ in range(n)]
    text = _join(rng, tokens)
    if script in CASED_SCRIPTS:
        text = _case(rng, text)
    return text, lang


def random_cjk(rng, ctx, lang=None):
    """Random Chinese characters: rare ones uniformly from the CJK block,
    or common ones with their frequencies in random order."""
    if rng.random() < 0.5:
        n = rng.randint(3, 40)
        text = "".join(chr(rng.randint(0x4E00, 0x9FFF)) for _ in range(n))
    else:
        text = _draw(rng, ctx, "zh", rng.randint(4, 40))
    if len(text) > 8 and rng.random() < 0.2:
        i = rng.randint(2, len(text) - 2)
        text = text[:i] + rng.choice("，。、 ") + text[i:]
    return text, "zh"


def _mash_token(rng, rows=None):
    rows = rows or rng.choice(
        (LAYOUTS["en"], LAYOUTS["fr"], LAYOUTS["de"])
        if rng.random() < 0.9
        else (LAYOUTS["ru"],)
    )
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


def keyboard_mash(rng, ctx, lang=None):
    """Mashing on the native layout of a language."""
    lang = lang or _pick_lang(rng, LAYOUTS)
    key = lang if lang in LAYOUTS else "en"
    rows = LAYOUTS[key]
    tokens = [_mash_token(rng, rows) for _ in range(_n_tokens(rng, 1, 30))]
    if key == "ko" and rng.random() < 0.7:
        tokens = [compose_hangul(t) for t in tokens]
    if lang_script(key) in UNSPACED_SCRIPTS and rng.random() < 0.6:
        text = "".join(tokens)
    else:
        text = _join(rng, tokens)
    if lang_script(key) in CASED_SCRIPTS:
        text = _case(rng, text)
    return text, key


def _alnum_token(rng, hi=12):
    pool = rng.choice(
        (LOWER + DIGITS, LOWER + UPPER + DIGITS, LOWER + DIGITS + SYMBOLS)
    )
    tok = "".join(rng.choice(pool) for _ in range(rng.randint(1, hi)))
    return tok


def random_alnum(rng, ctx, lang=None):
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
    return text, "und"


def _words(text):
    return text.split()


def _crop_words(rng, words, lo=1, hi=60):
    if len(words) <= lo:
        return words
    k = rng.randint(lo, min(hi, len(words)))
    s = rng.randint(0, len(words) - k)
    return words[s : s + k]


def _crop_chars(rng, text, lo=4, hi=40):
    if len(text) <= lo:
        return text
    k = rng.randint(lo, min(hi, len(text)))
    s = rng.randint(0, len(text) - k)
    return text[s : s + k]


def _scramble_word(rng, w):
    letters = list(w)
    if len(set(letters)) < 2:
        return w
    for _ in range(5):
        rng.shuffle(letters)
        if "".join(letters) != w:
            break
    return "".join(letters)


def _row(rng, ctx, lang=None, kinds=("rows",)):
    """(text, lang): a clean row of `lang` when the context has one, else a
    row of a language drawn from those it has, else a fallback."""
    if ctx is not None:
        if lang is None:
            langs = [x for k in kinds for x in ctx.langs(k)]
            lang = _pick_lang(rng, langs) if langs else None
        if lang is not None:
            text = ctx.row(rng, lang)
            if text:
                return text, lang
        text, got = ctx.clean(rng)
        if text:
            return text, got
    return rng.choice(FALLBACK_TEXT)


def scrambled_words(rng, ctx, lang=None):
    text, lang = _row(rng, ctx, lang)
    script = script_of(text)
    if script in UNSPACED_SCRIPTS:
        chars = "".join(text.split())
        crop = _crop_chars(rng, chars, 4, 40)
        if len(set(crop)) < 3:
            crop = _draw(rng, ctx, lang, rng.randint(5, 20))
        return _scramble_word(rng, crop), lang
    words = _crop_words(rng, _words(text), 2, 40)
    if not any(len(w) >= 4 for w in words):
        words = [
            _script_token(rng, ctx, lang, 4, 9)
            for _ in range(rng.randint(2, 8))
        ]
    k = 2 if script == "hangul" else 3  # Korean words are a few syllables
    out = [_scramble_word(rng, w) if len(w) >= k else w for w in words]
    # short words survive scrambling; keep most of the text junk
    shorts = [i for i, w in enumerate(words) if len(w) < k]
    while shorts and len(shorts) > 0.3 * len(words):
        i = shorts.pop(rng.randrange(len(shorts)))
        out[i] = _script_token(rng, ctx, lang, 3, 6)
    if len(out) == 1 and len(words[0]) < 3:
        out = [_script_token(rng, ctx, lang, 5, 9)]
    return " ".join(out), lang


def char_noise(rng, ctx, lang=None):
    """Character noise past readability, in the row's own script."""
    text, lang = _row(rng, ctx, lang)
    if script_of(text) in UNSPACED_SCRIPTS:
        text = _crop_chars(rng, text, 4, 60)
    else:
        text = " ".join(_crop_words(rng, _words(text), 2, 40))
    text = text or _script_token(rng, ctx, lang, 5, 12)
    p = rng.uniform(0.45, 0.8)
    ascii_noise = LOWER + DIGITS + "!@#$%^&*~"
    native = rng.random() < 0.6

    def noise():
        if native and rng.random() < 0.7:
            return _draw(rng, ctx, lang, 1)
        return rng.choice(ascii_noise)

    out = []
    for c in text:
        r = rng.random()
        if c == " " and r < 0.7:
            out.append(c)
        elif r < p * 0.6:
            out.append(noise())
        elif r < p * 0.8:
            out.append(c + noise())
        elif r < p:
            continue
        else:
            out.append(c)
    text = "".join(out).strip()
    return text or _script_token(rng, ctx, lang, 5, 12), lang


_CP1252 = []
for _b in range(256):
    try:
        _CP1252.append(bytes([_b]).decode("cp1252"))
    except UnicodeDecodeError:
        _CP1252.append(chr(_b))
_CP1252 = "".join(_CP1252)

# (encoding the text was written in, encoding it was read with), per script
MOJIBAKE_PATHS = {
    "cyrillic": (
        ("utf-8", "cp1252"),
        ("utf-8", "cp1251"),
        ("cp1251", "cp1252"),
        ("koi8-r", "cp1251"),
    ),
    "greek": (("utf-8", "cp1252"), ("cp1253", "cp1252")),
    "arabic": (("utf-8", "cp1252"), ("cp1256", "cp1252")),
    "hebrew": (("utf-8", "cp1252"), ("cp1255", "cp1252")),
    "han": (("utf-8", "cp1252"), ("utf-8", "gbk"), ("gbk", "cp1252")),
    "japanese": (
        ("utf-8", "cp1252"),
        ("utf-8", "shift_jis"),
        ("shift_jis", "cp1252"),
    ),
    "hangul": (("utf-8", "cp1252"), ("utf-8", "cp949"), ("cp949", "cp1252")),
    "thai": (("utf-8", "cp1252"), ("cp874", "cp1252")),
}
MOJIBAKE_DEFAULT = (("utf-8", "cp1252"), ("utf-8", "latin-1"))


def misdecode(text, written="utf-8", read="cp1252"):
    """Text written in one encoding and read with another."""
    data = text.encode(written, errors="replace")
    if read == "cp1252":
        return "".join(_CP1252[b] for b in data)
    return data.decode(read, errors="replace")


def to_mojibake(text, rng):
    """UTF-8 bytes read with a single-byte codec (cp1252, else Latin-1)."""
    return misdecode(
        text, "utf-8", "cp1252" if rng.random() < 0.7 else "latin-1"
    )


FALLBACK_TEXT = (
    ("The weather was lovely so we walked to the old harbour", "en"),
    ("Привет, как дела? Давно не виделись", "ru"),
    ("Καλημέρα σε όλους, τι κάνετε;", "el"),
    ("今日はとても良い天気ですね", "ja"),
    ("مرحبا كيف حالك اليوم", "ar"),
    ("नमस्ते आप कैसे हैं", "hi"),
    ("안녕하세요 반갑습니다", "ko"),
    ("这是一个很好的例子", "zh"),
    ("שלום, מה שלומך היום", "he"),
    ("สวัสดีครับ วันนี้อากาศดีมาก", "th"),
)
FALLBACK_NONLATIN = tuple(t for t, _ in FALLBACK_TEXT[1:])
MOJIBAKE_LATIN = ("vi",)  # Latin languages whose words mostly carry marks


def _mojibake_langs(ctx):
    return [
        x
        for x in _ctx_langs(ctx, "rows")
        if lang_script(x) != "latin" or x in MOJIBAKE_LATIN
    ]


def _garbled(text, out):
    """Whether misreading `text` as `out` left junk: at least two characters,
    and 35 percent of those shown (Vietnamese keeps its plain letters), are
    not in the text. An ASCII crop such as "Windows 11" is unchanged."""
    shown = [c for c in out if not c.isspace()]
    junk = sum(c not in text for c in shown)
    return junk >= max(2, 0.35 * len(shown))


def _misread(rng, text):
    """A crop of `text` and the same crop read in the wrong encoding."""
    script = script_of(text)
    if script in UNSPACED_SCRIPTS:
        text = _crop_chars(rng, text, 4, 60)
    else:
        text = " ".join(_crop_words(rng, _words(text), 1, 25))
    written, read = rng.choice(MOJIBAKE_PATHS.get(script, MOJIBAKE_DEFAULT))
    return text, misdecode(text, written, read)


def mojibake(rng, ctx, lang=None):
    """A non-Latin row (or Vietnamese) written in one encoding and read in
    another: most characters come out as junk. A context without such a
    language draws the row from its `shared` context, if it has one."""
    if lang is None:
        langs = _mojibake_langs(ctx)
        if not langs and ctx is not None and ctx.shared is not None:
            ctx = ctx.shared
            langs = _mojibake_langs(ctx)
        lang = _pick_lang(rng, langs) if langs else None
    for _try in range(8):
        text, got = _row(rng, ctx, lang)
        if script_of(text) == "latin" and got not in MOJIBAKE_LATIN:
            continue
        text, out = _misread(rng, text)
        if _garbled(text, out):
            break
    else:  # every crop of these texts comes out as junk
        text, got = rng.choice(FALLBACK_TEXT[1:])
        _text, out = _misread(rng, text)
    if rng.random() < 0.1:  # mangled twice
        out = to_mojibake(out, rng)
    return out, got


def repetition(rng, ctx, lang=None):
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
    return text, "und"


def _junk_token(rng, ctx=None, lang="en"):
    r = rng.random()
    if r < 0.4:
        return _script_token(rng, ctx, lang, 3, 10)
    if r < 0.75:
        return _mash_token(rng, LAYOUTS.get(lang, LAYOUTS["en"]))
    return _alnum_token(rng, 10)


def mixed(rng, ctx, lang=None):
    """Real words with at least 60 percent of the tokens junk (languages
    written with spaces)."""
    if lang is None:
        langs = [
            x
            for x in _ctx_langs(ctx, "rows")
            if lang_script(x) not in UNSPACED_SCRIPTS
        ]
        lang = _pick_lang(rng, langs) if langs else "en"
    text, lang = _row(rng, ctx, lang)
    words = _crop_words(rng, _words(text), 3, 40)
    n = max(3, len(words))
    words = (words + [_junk_token(rng, ctx, lang) for _ in range(n)])[:n]
    share = rng.uniform(0.6, 0.95)
    k = max(int(n * share + 0.999), (3 * n + 4) // 5)
    out = list(words)
    for i in rng.sample(range(n), min(n, k)):
        out[i] = _junk_token(rng, ctx, lang)
    return " ".join(out), lang


def _word_chars(word, script):
    return "".join(
        c
        for c in word
        if _in_script(c, script) or unicodedata.category(c)[0] == "M"
    )


def markov_model(texts, order=2, script="latin"):
    """Character transitions of the words of `texts` in `script`, and the
    words themselves (markov() never emits one of them)."""
    nxt, words = {}, set()
    for text in texts:
        for w in text.lower().split():
            w = _word_chars(w, script)[:40]
            if len(w) < 2:
                continue
            words.add(w)
            w = "^" * order + w + "$"
            for i in range(order, len(w)):
                nxt.setdefault(w[i - order : i], []).append(w[i])
    if not nxt:
        return None
    return {"order": order, "next": nxt, "words": words, "script": script}


def _markov_word(rng, model, hi=14):
    order, nxt = model["order"], model["next"]
    state, w = "^" * order, ""
    while len(w) < hi:
        c = rng.choice(nxt.get(state, ["$"]))
        if c == "$":
            break
        w += c
        state = (state + c)[-order:]
    return w


def markov(rng, ctx, lang=None):
    """Pronounceable pseudo-words from a character model of the clean rows
    of one language."""
    model = None
    if ctx is not None:
        if lang is None:
            langs = ctx.langs("markov")
            lang = _pick_lang(rng, langs) if langs else None
        model = ctx.markov_of(lang) if lang else None
        if model is None and ctx.markov and lang in (None, "en"):
            model, lang = ctx.markov, "en"
    if not model:
        return random_chars(rng, ctx, lang)
    script = model.get("script", "latin")
    hi = 20 if script == "thai" else 14
    tokens = []
    for _ in range(_n_tokens(rng, 1, 40)):
        for _try in range(6):
            w = _markov_word(rng, model, hi)
            if len(w) >= 3 and w not in model["words"]:
                break
        else:
            w = _script_token(rng, ctx, lang, 4, 8)
        tokens.append(w)
    text = " ".join(tokens)
    if script in CASED_SCRIPTS:
        text = _case(rng, text)
    return text, lang


GIBBERISH = {
    "keyboard_mash": (keyboard_mash, 0.16),
    "random_chars": (random_chars, 0.13),
    "random_cjk": (random_cjk, 0.03),
    "random_letters": (random_letters, 0.04),
    "random_alnum": (random_alnum, 0.10),
    "scrambled_words": (scrambled_words, 0.12),
    "markov": (markov, 0.08),
    "char_noise": (char_noise, 0.09),
    "mojibake": (mojibake, 0.08),
    "repetition": (repetition, 0.07),
    "mixed": (mixed, 0.10),
}


def _pick(rng, table, weights=None):
    names = list(table)
    w = [(weights or {}).get(n, table[n][1]) for n in names]
    return rng.choices(names, weights=w)[0]


def is_laughter(text):
    return bool(LAUGHTER_RE.match("".join(text.split())))


def gibberish(rng, ctx, weights=None):
    """A positive as (text, generator name, lang)."""
    for _try in range(8):
        name = _pick(rng, GIBBERISH, weights)
        text, lang = GIBBERISH[name][0](rng, ctx)
        if text.strip() and not is_laughter(text):
            break
    return text, name, norm_lang(lang) or "und"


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
# Script-aware: typos only where words are spelled letter by letter (Latin,
# Cyrillic, Greek), character crops for scripts written without spaces.

NEIGHBOURS = {}
for _key in ("en", "ru", "el"):
    for _row_keys in LAYOUTS[_key]:
        for _i, _c in enumerate(_row_keys):
            NEIGHBOURS[_c] = (
                _row_keys[max(0, _i - 1) : _i] + _row_keys[_i + 1 : _i + 2]
            )
LAUGHTER_BY_SCRIPT = {
    "cyrillic": ("хаха", "хахаха", "ахахах", "ахаха"),
    "arabic": ("ههههه", "هههه", "ههههههه"),
    "hebrew": ("חחחח", "חחחחחח"),
    "thai": ("555", "5555", "55555"),
    "hangul": ("ㅋㅋㅋ", "ㅋㅋㅋㅋ", "ㅎㅎ", "ㅎㅎㅎ"),
    "japanese": ("www", "ｗｗｗ", "笑"),
    "han": ("哈哈哈", "哈哈", "呵呵"),
    "greek": ("χαχαχα", "χαχα"),
}
LATIN_LAUGHTER = tuple(w for w in LAUGHTER if w.isascii())
ELONGATE_SCRIPTS = ("latin", "cyrillic", "greek", "arabic", "hebrew")


def _typos(rng, text):
    if script_of(text) not in ("latin", "cyrillic", "greek"):
        return None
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
    script = script_of(text)
    words = text.split(" ")
    if script in ELONGATE_SCRIPTS:
        for i in rng.sample(
            range(len(words)), min(len(words), rng.randint(1, 2))
        ):
            w = words[i]
            if w and w[-1].isalpha():
                words[i] = w + w[-1] * rng.randint(2, 7)
    if rng.random() < 0.5 or script not in ELONGATE_SCRIPTS:
        laugh = LAUGHTER_BY_SCRIPT.get(script, LATIN_LAUGHTER)
        words.insert(rng.randint(0, len(words)), rng.choice(laugh))
    return " ".join(words)


def _squash(rng, text):
    if script_of(text) in UNSPACED_SCRIPTS:
        return None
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
    if script_of(text) in UNSPACED_SCRIPTS and len(text) > 8:
        return _crop_chars(rng, text, 2, 40).strip() or text
    words = text.split()
    if len(words) > 1:
        return " ".join(_crop_words(rng, words, 1, 30))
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


# --- context ---------------------------------------------------------------


def _freq_table(texts, script):
    counts = {}
    for text in texts:
        for c in text.lower():
            if _in_script(c, script) or (
                not c.isascii() and unicodedata.category(c)[0] == "M"
            ):
                counts[c] = counts.get(c, 0) + 1
    if len(counts) < 5:
        return None
    chars, cum, total = [], [], 0
    for c, n in counts.items():
        chars.append(c)
        total += n
        cum.append(total)
    return chars, cum


class Context:
    """Clean rows for the generators that start from real text.

    `clean(rng)` and `nonlatin(rng)` give (text, lang); `row(rng, lang)` a
    row of one language; `freq(lang)` that language's letter frequencies;
    `markov_of(lang)` its character model; `langs(kind)` the languages that
    have rows, frequencies or a model. `shared` is an optional second
    Context with rows of other languages, for a generator that has no use
    for this one's (mojibake of a Latin-script language). The old form
    Context(clean, nonlatin, markov) over functions returning bare texts
    still works.
    """

    def __init__(
        self,
        clean,
        nonlatin,
        markov=None,
        by_lang=None,
        freqs=None,
        markovs=None,
    ):
        self._clean, self._nonlatin, self.markov = clean, nonlatin, markov
        self.by_lang = by_lang or {}
        self.freqs = freqs or {}
        self.markovs = markovs or {}
        self.shared = None

    @staticmethod
    def _pair(out):
        if out is None or isinstance(out, tuple):
            return out
        return out, SCRIPT_LANG.get(script_of(out), "und")

    def clean(self, rng):
        return self._pair(self._clean(rng)) or ("", "und")

    def nonlatin(self, rng):
        return self._pair(self._nonlatin(rng))

    def row(self, rng, lang):
        texts = self.by_lang.get(lang)
        return rng.choice(texts) if texts else None

    def freq(self, lang):
        return self.freqs.get(lang)

    def markov_of(self, lang):
        return self.markovs.get(lang)

    def langs(self, kind="rows"):
        table = {
            "rows": self.by_lang,
            "freq": self.freqs,
            "markov": self.markovs,
        }[kind]
        return sorted(table)


def build_context(rng, rows, markov_rows=400):
    """A Context over clean (text, lang) rows. Letter frequencies and
    character models come from the rows of each language written in its
    own script (romanised rows count only as rows)."""
    rows = [
        (t, norm_lang(lang) or "und") for t, lang in rows if t and t.strip()
    ]
    if not rows:
        return Context(lambda r: None, lambda r: None)
    by_lang = {}
    for t, lang in rows:
        if lang in NOT_LANGS:
            continue
        by_lang.setdefault(lang, []).append(t)
    freqs, markovs = {}, {}
    for lang in sorted(by_lang):
        ts = by_lang[lang]
        script = LANG_SCRIPT.get(lang)
        if script is None:  # long tail: the script most of its rows use
            seen = [script_of(t) for t in ts[:50]]
            script = max(sorted(set(seen)), key=seen.count)
        native = [
            t
            for t in ts
            if script_of(t) == script
            or (script == "japanese" and script_of(t) == "han")
        ]
        if not native:
            continue
        table = _freq_table(native, script)
        if table:
            freqs[lang] = table
        if script not in ("han", "japanese") and len(native) >= 10:
            sample = rng.sample(native, min(markov_rows, len(native)))
            model = markov_model(sample, 2, script)
            if model:
                markovs[lang] = model
    nonlatin = [(t, lang) for t, lang in rows if not is_latin(t)]
    latin = [t for t, lang in rows if is_latin(t)]
    legacy = markovs.get("en") or markov_model(
        rng.sample(latin, min(markov_rows, len(latin)))
    )
    return Context(
        lambda r: r.choice(rows),
        lambda r: r.choice(nonlatin) if nonlatin else None,
        legacy,
        by_lang,
        freqs,
        markovs,
    )


def list_context(rng, texts, markov_rows=400):
    """A Context over clean texts or (text, lang) rows (tests, validation,
    pools); a bare text gets the language of its script."""
    rows = [
        t if isinstance(t, tuple) else (t, SCRIPT_LANG[script_of(t)])
        for t in texts
    ]
    return build_context(rng, rows, markov_rows)
