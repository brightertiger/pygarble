"""The real-positive share: caps on upsampling and on DGA hold, and the
true share is reported when the sources are too small (torch-free)."""

from pygarble_training.dataset import real_mix, write_store

CFG = {"share": 0.3, "max_upsample": 20, "caps": {"dga": 0.05}}


def store(tmp_path, sizes):
    rows = [
        {"text": f"{s} {i}", "role": "real", "lang": "en", "source": s}
        for s, n in sizes.items()
        for i in range(n)
    ]
    write_store(str(tmp_path), rows)
    return str(tmp_path)


def test_small_sources_are_capped_not_padded(tmp_path):
    path = store(tmp_path, {"icdar": 300, "dga": 5000, "wvc": 10})
    rec, mix = real_mix(path, CFG, steps=1000, batch=256)  # 128000 seen
    src = rec["sources"]
    assert src["icdar"]["seen"] == 6000 and src["wvc"]["seen"] == 200
    assert src["dga"]["share_of_positives"] <= 0.05 + 1e-9
    assert all(s["upsample"] <= 20 for s in src.values())
    assert abs(rec["real_share"] - (6000 + 200 + 6400) / 128000) < 1e-6
    assert abs(sum(mix["weights"].values()) - 1) < 1e-9


def test_big_sources_meet_the_target_share(tmp_path):
    path = store(tmp_path, {"a": 3000, "b": 1000})
    rec, _mix = real_mix(path, CFG, steps=100, batch=256)  # 12800 seen
    assert abs(rec["real_share"] - 0.3) < 1e-3
    assert rec["sources"]["a"]["seen"] > rec["sources"]["b"]["seen"]
