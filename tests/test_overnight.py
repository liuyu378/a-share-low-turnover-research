"""Timing and cross-sectional checks for the monthly overnight signal."""

import numpy as np
import pandas as pd
import pytest

from quant_lab.factors.overnight import build_month_end, overnight_pairs


@pytest.fixture
def prices():
    dates = pd.bdate_range("2024-01-01", periods=22)
    frames = []
    for symbol, scale in [("A", 1), ("B", -1), ("C", 2)]:
        close = np.arange(100.0, 122.0)
        returns = scale * np.arange(1, 22) / 1000
        frames.append(pd.DataFrame({
            "trade_date": dates, "symbol": symbol, "research_segment": 1,
            "adj_close": close, "adj_open": np.r_[100., close[:-1] * (1 + returns)],
            "turnover_rate": np.arange(22, 0, -1, dtype=float),
            "is_suspended": False, "is_suspended_known": True,
            "in_zz500": True, "is_st": False, "is_st_known": True,
            "listing_age_sessions": 100, "amount": 20000000.,
        }))
    return pd.concat(frames, ignore_index=True), dates


def test_prior_turnover_and_direction(prices):
    frame, dates = prices
    data = frame[frame.trade_date <= dates[20]].copy()
    data.loc[data.trade_date.eq(dates[20]), "turnover_rate"] = 999.
    data.loc[data.trade_date.eq(dates[2]), "in_zz500"] = False
    pairs = overnight_pairs(data.sample(frac=1, random_state=7), dates[:21])
    result = build_month_end(pairs, dates[20]).set_index("symbol")
    assert result.at["A", "Overnight_part1"] == pytest.approx(0.0185)
    assert result.at["A", "Overnight_part5"] == pytest.approx(0.0025)
    expected = np.prod(1 + np.arange(1, 21) / 1000) - 1
    assert result.at["A", "OLD_Overnight"] == pytest.approx(expected)
    assert np.allclose(result["NEW_Overnight"], 0, atol=1e-12)
    data.loc[data.symbol.eq("B"), "turnover_rate"] = np.arange(21.)
    pairs = overnight_pairs(data, dates[:21])
    result = build_month_end(pairs, dates[20]).set_index("symbol")
    low = np.array([0.0185, -0.0025, 0.037])
    high = np.array([0.0025, -0.0185, 0.005])
    expected = (low - low.mean()) / low.std() - (high - high.mean()) / high.std()
    np.testing.assert_allclose(result.loc[["A", "B", "C"], "NEW_Overnight"], expected)


@pytest.mark.parametrize("issue", ["gap", "suspension", "segment", "missing_turnover"])
def test_incomplete_window_is_never_compressed(prices, issue):
    frame, dates = prices
    row = frame.symbol.eq("A") & frame.trade_date.eq(dates[8])
    if issue == "gap":
        frame = frame[~row]
    elif issue == "suspension":
        frame.loc[row, "is_suspended"] = True
    elif issue == "segment":
        frame.loc[frame.symbol.eq("A") & frame.trade_date.ge(dates[8]), "research_segment"] = 2
    else:
        frame.loc[row, "turnover_rate"] = np.nan
    result = build_month_end(overnight_pairs(frame, dates), dates[-1]).set_index("symbol")
    assert pd.isna(result.at["A", "NEW_Overnight"])
    assert result.at["A", "valid_pairs"] < 20
    assert result.loc[["B", "C"], "NEW_Overnight"].notna().all()


def test_ties_use_date_and_universe_is_point_in_time(prices):
    frame, dates = prices
    frame["turnover_rate"] = 1.
    frame.loc[frame.symbol.eq("B"), "is_st"] = True
    frame.loc[frame.symbol.eq("C"), "listing_age_sessions"] = 59
    result = build_month_end(overnight_pairs(frame, dates), dates[20]).set_index("symbol")
    assert result.at["A", "Overnight_part1"] == pytest.approx(0.0025)
    assert not result.at["B", "eligible"]
    assert result.at["C", "eligible"]
    assert pd.isna(result.at["B", "NEW_Overnight"])


def test_short_history_has_no_scores(prices):
    frame, dates = prices
    result = build_month_end(overnight_pairs(frame, dates), dates[19])
    assert result["valid_pairs"].eq(19).all()
    assert result[["OLD_Overnight", "NEW_Overnight"]].isna().all(axis=None)
