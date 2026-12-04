"""The CER labelling rule of the real-gibberish sources (torch-free)."""

from pygarble_training.real_sources import cer, cer_label


def test_cer_rule_on_real_ocr_pairs():
    ref = "LICKED UP BY THE FLAMES, An Incendiary Wreaks His Vengeance"
    good = "LICKED UP BY THE FLAMES , An Incendiary Wreaks His Vengeance"
    bad = "LlCKF.D Ul' BV TUB FLAMKS , Au lucuiidlary Wrcuku Hlu Vuugouuco"
    assert cer("kitten", "sitting") == 3 / 7
    assert cer_label(cer(good, ref)) == 0
    assert cer_label(cer(bad, ref)) == 1
    assert cer_label(0.25) is None
