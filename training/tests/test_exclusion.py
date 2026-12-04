from pygarble_training import build_data, dataset


def test_generated_rows_matching_a_benchmark_text_are_redrawn():
    outputs = iter(["ASFG", "  asfg ", "qwpoeiru zxmn"])
    ex = dataset.Exclusion([build_data.key("asfg")])
    text, tag = ex.draw(lambda: (next(outputs), "mash"))
    assert (text, ex.redrawn) == ("qwpoeiru zxmn", 2)
