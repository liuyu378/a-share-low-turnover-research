import numpy as np
import pandas as pd
import pytest

from quant_lab.backtest.audit import audit_ledger
from quant_lab.backtest.engine import BacktestConfig, run_backtest
from quant_lab.research.overnight_features import EXTRA, extra_features


@pytest.mark.parametrize("reference", [9.7, 5.0, 10.0])
def test_reinvest_before_open_without_cash_double_count(reference):
    dates = pd.bdate_range("2024-02-01", periods=4)
    market = pd.DataFrame({
        "trade_date": dates, "symbol": "600000.SH",
        "open": [10., 10., reference, reference],
        "close": [10., 10., reference, reference],
        "preclose": [10., 10., reference, reference],
    })
    targets = pd.DataFrame({
        "trade_date": dates[:2], "symbol": "600000.SH", "target_weight": [1., 0.],
    })
    cfg = BacktestConfig(initial_cash=1000., commission_rate=0, minimum_commission=0,
                         slippage_bps=0, transfer_fee_rate=0, stamp_duty_rate=0,
                         reinvest_adjustments=True)
    bt = run_backtest(market, targets, cfg)
    np.testing.assert_allclose(bt.equity.equity, 1000.)
    assert bt.trades.shares.tolist() == [100, int(1000 / reference)]
    assert audit_ledger(bt.equity, bt.trades, bt.positions, 1000., adjustments=bt.adjustments)["passed"]
    if reference != 10:
        assert len(bt.adjustments) == 1
        altered = bt.adjustments.copy()
        altered.loc[0, "cash_delta"] += 1
        assert not audit_ledger(bt.equity, bt.trades, bt.positions, 1000., adjustments=altered)["passed"]


def test_features_use_past_adjusted_prices_and_reset_after_gap():
    dates = pd.bdate_range("2021-01-01", periods=55)
    idx = np.arange(len(dates))
    price = 10 + np.sin(idx / 3)
    market = pd.DataFrame({
        "trade_date": dates, "symbol": "600000.SH", "adj_close": price,
        "close": np.where(idx < 28, price, price / 2), "research_segment": 1,
        "amount": 1e7 * (1 + idx), "turnover_rate": idx / 10,
        "is_suspended": False, "amount_outside_price_range": False,
    })
    full = extra_features(market, dates)
    prefix = extra_features(market.iloc[:40].sample(frac=1, random_state=42), dates[:40])
    pd.testing.assert_frame_equal(full.iloc[:40], prefix)
    assert full.iloc[30].volatility_20 == pytest.approx(pd.Series(price).pct_change().iloc[11:31].std())
    market.loc[40:, "research_segment"] = 2
    broken = extra_features(market, dates)
    assert broken.loc[40, EXTRA].isna().all()
    assert pd.isna(full.at[30, "volatility_60"])
    assert full.loc[40, EXTRA].notna().all()
