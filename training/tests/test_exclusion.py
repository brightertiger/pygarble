import pytest
from pygarble_training import build_data, dataset


def test_drawn_rows_matching_a_benchmark_text_are_redrawn(tmp_path):
    outputs = iter(["ASFG", "  asfg ", "qwpoeiru zxmn"])
    ex = dataset.Exclusion([build_data.key("asfg")])
    text, tag = ex.draw(lambda: (next(outputs), "mash"), "generated")
    assert (text, ex.redrawn) == ("qwpoeiru zxmn", 2)
    # nothing but benchmark texts: the row is dropped, or an error where
    # the caller needs its count
    assert ex.draw(lambda: ("asfg",), "real") is None
    assert ex.counts["real:dropped"] == 1
    with pytest.raises(RuntimeError, match="asfg"):
        ex.draw(lambda: ("asfg",), "real", required=True)
    with pytest.raises(FileNotFoundError):
        dataset.Exclusion.load(str(tmp_path / "exclude_keys.json"))
