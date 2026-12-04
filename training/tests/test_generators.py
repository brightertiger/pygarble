"""The generators are deterministic for a seed, run for every script and
land on the right side of the label policy (torch-free)."""

import random
import re

from pygarble_training import generators as g

ROWS = [
    ("I can't believe it's already December, where did the year go?", "en"),
    ("The museum opens at nine and closes at five on weekdays.", "en"),
    ("Please send the updated invoice to the finance team by Friday", "en"),
    ("Ich habe heute leider keine Zeit, vielleicht morgen Abend", "de"),
    ("Hôm nay trời đẹp quá, chúng ta đi dạo công viên nhé", "vi"),
    ("Привет, как дела? Давно не виделись, пиши почаще", "ru"),
    ("Η Αθήνα είναι η πρωτεύουσα και η μεγαλύτερη πόλη της Ελλάδας", "el"),
    ("مرحبا كيف حالك اليوم، أتمنى أن تكون بخير دائما", "ar"),
    ("שלום, מה שלומך היום? אני מקווה שהכל טוב אצלך", "he"),
    ("नमस्ते आप कैसे हैं, आज मौसम बहुत अच्छा है", "hi"),
    ("আমি আজ বাজারে যাব এবং কিছু ফল কিনব", "bn"),
    ("நான் இன்று காலை கடைக்குச் சென்று பழங்கள் வாங்கினேன்", "ta"),
    ("สวัสดีครับ วันนี้อากาศดีมาก ไปเที่ยวกันไหม", "th"),
    ("안녕하세요 오늘 날씨가 정말 좋네요 같이 산책할까요", "ko"),
    ("今日はとても良い天気ですね、散歩に行きましょう", "ja"),
    ("这是一个很好的例子，我们明天在学校见面吧", "zh"),
    ("yaar kal ka match to full paisa vasool tha", "hi"),
]
SCRIPTS = sorted({lang for _, lang in ROWS})
BARE = re.compile(
    r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|[0-9a-f]{32,64}|[A-Za-z0-9+/_-]{16,}={0,2})$"
)


def ctx(seed=1):
    return g.build_context(random.Random(seed), ROWS * 3)


def sample(seed, n=300):
    rng, c = random.Random(seed), ctx()
    out = [g.gibberish(rng, c) for _ in range(n)]
    out += [g.augment(rng, rng.choice(ROWS)[0]) for _ in range(n)]
    out += [g.hard_negative(rng) for _ in range(n)]
    return out


def test_deterministic_for_a_seed():
    assert sample(7) == sample(7)
    assert sample(7) != sample(8)


def test_every_generator_runs_for_every_script():
    rng, c = random.Random(3), ctx()
    for name, (fn, _w) in g.GIBBERISH.items():
        texts = set()
        for lang in SCRIPTS:
            for _ in range(5):
                text, got = fn(rng, c, lang)
                assert text.strip() and got, (name, lang)
                texts.add(text)
        assert len(texts) > 10, name
    langs = {g.gibberish(rng, c)[2] for _ in range(3000)}
    assert set(SCRIPTS) <= langs | {"vi"}, set(SCRIPTS) - langs
    out = [g.gibberish(rng, c)[0].split() for _ in range(2000)]
    assert min(map(len, out)) == 1 and max(map(len, out)) >= 40
    # native layouts: mashing in Russian is Cyrillic, in Korean Hangul
    assert g.script_of(g.keyboard_mash(rng, c, "ru")[0]) == "cyrillic"
    assert g.script_of(g.keyboard_mash(rng, c, "ko")[0]) == "hangul"
    assert g.script_of(g.random_chars(rng, c, "th")[0]) == "thai"


def test_policy_shapes():
    rng, c = random.Random(5), ctx()
    # mixed rows: at least 60 percent of the tokens are junk
    for _ in range(300):
        text, lang = g.mixed(rng, c)
        words = {w for t, x in ROWS if x == lang for w in t.split()}
        toks = text.split()
        kept = sum(1 for t in toks if t in words)
        assert kept <= 0.4 * len(toks) + 1e-9, text
    # an identifier in readable text stays under 20 percent of the tokens
    for _ in range(100):
        text = rng.choice(ROWS[:3])[0]
        out = g._embed_id(rng, text) or text
        assert len(out.split()) - len(text.split()) <= 0.2 * len(out.split())
    # random alphanumerics never take the shape of a bare machine token,
    # which the README ruling labels clean
    for _ in range(2000):
        assert not BARE.match(g.random_alnum(rng, c)[0])
    assert all(BARE.match(g.bare_token(rng)) for _ in range(200))
    # junk repetition never repeats laughter or other meaningful runs
    for _ in range(500):
        t = g.repetition(rng, c)[0].lower()
        assert not any(t.startswith(w * 2) for w in ("ha", "he", "lol", "k"))
    assert all(g.is_laughter(w) for w in ("hahaha", "ㅋㅋㅋ", "555", "ههههه"))
    for _ in range(2000):
        assert not g.is_laughter(g.gibberish(rng, c)[0])
    # mojibake: most of the text changes, whatever the script
    for lang in ("ru", "ar", "ja", "zh", "ko", "hi", "th"):
        text, _ = g.mojibake(rng, c, lang)
        src = [t for t, x in ROWS if x == lang][0]
        assert sum(ch in src for ch in text) < 0.4 * len(text), text
    # typos only where words are spelled letter by letter
    assert g._typos(rng, ROWS[13][0]) is None
    assert g._typos(rng, ROWS[0][0]) is not None
    # unspaced scripts crop by characters
    assert len(g._crop(random.Random(1), ROWS[15][0])) < len(ROWS[15][0])
