from pygarble.strategies.symbol_ratio import SymbolRatioStrategy


class TestSymbolRatioDigits:
    """Bug 12: digits counted as symbols, flagging phone numbers,
    prices and simple math."""

    def test_phone_number_not_flagged(self):
        strategy = SymbolRatioStrategy()
        assert strategy.predict_proba("Call 555 867 5309") < 0.5

    def test_price_not_flagged(self):
        strategy = SymbolRatioStrategy()
        assert strategy.predict_proba("Price: $19.99") < 0.5

    def test_symbol_soup_still_flagged(self):
        strategy = SymbolRatioStrategy()
        assert strategy.predict_proba("@#$%^&*!@#$") >= 0.5

    def test_count_digits_opt_in(self):
        strategy = SymbolRatioStrategy(count_digits=True)
        assert strategy.predict_proba("1234567890") >= 0.5
