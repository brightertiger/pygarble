"""The generators are deterministic for a seed and land on the right side of
the label policy (torch-free)."""

import random
import re

from pygarble_training import generators as g

CLEAN = [
    "I can't believe it's already December, where did the year go?",
    "The museum opens at nine and closes at five on weekdays.",
    "Привет, как дела? Давно не виделись, пиши почаще",
    "今日はとても良い天気ですね、散歩に行きましょう",
    "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας",
    "Please send the updated invoice to the finance team by Friday",
]
BARE = re.compile(
    r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|[0-9a-f]{32,64}|[A-Za-z0-9+/_-]{16,}={0,2})$"
)


def ctx(seed=1):
    return g.list_context(random.Random(seed), CLEAN)


def sample(seed, n=300):
    rng, c = random.Random(seed), ctx()
    out = [g.gibberish(rng, c) for _ in range(n)]
    out += [g.augment(rng, rng.choice(CLEAN)) for _ in range(n)]
    out += [g.hard_negative(rng) for _ in range(n)]
    return out


def test_deterministic_for_a_seed():
    assert sample(7) == sample(7)
    assert sample(7) != sample(8)


def test_every_generator_runs_and_varies():
    rng, c = random.Random(3), ctx()
    for name, (fn, _w) in g.GIBBERISH.items():
        texts = {fn(rng, c) for _ in range(50)}
        assert all(t.strip() for t in texts), name
        assert len(texts) > 10, name
    lengths = [len(g.gibberish(rng, c)[0].split()) for _ in range(2000)]
    assert min(lengths) == 1 and max(lengths) >= 40


def test_policy_shapes():
    rng, c = random.Random(5), ctx()
    # mixed rows: at least 60 percent of the tokens are junk
    for _ in range(300):
        words = rng.choice(CLEAN).split()
        text = g.mixed(rng, c)
        toks = text.split()
        kept = sum(1 for t in toks if t in words)
        assert kept <= 0.4 * len(toks) + 1e-9, text
    # an identifier in readable text stays under 20 percent of the tokens
    for _ in range(100):
        text = rng.choice(CLEAN[:2] + CLEAN[5:])
        out = g._embed_id(rng, text) or text
        assert len(out.split()) - len(text.split()) <= 0.2 * len(out.split())
    # random alphanumerics never take the shape of a bare machine token,
    # which the README ruling labels clean
    for _ in range(2000):
        assert not BARE.match(g.random_alnum(rng, c))
    assert all(BARE.match(g.bare_token(rng)) for _ in range(200))
    # junk repetition never repeats laughter or other meaningful runs
    for _ in range(500):
        t = g.repetition(rng, c).lower()
        assert not any(t.startswith(w * 2) for w in ("ha", "he", "lol", "k"))
    # mojibake of non-Latin text is mostly Latin-1 junk, not the script
    m = g.mojibake(rng, c)
    assert g.is_latin(m) and not g.is_latin(CLEAN[2])
