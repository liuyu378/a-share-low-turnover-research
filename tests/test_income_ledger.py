import pandas as pd
import pytest

from quant_lab.backtest.audit import audit_ledger
from quant_lab.backtest.engine import BacktestConfig, run_backtest


def simulate(pay=3, bonus=0.0, sell=False):
    dates = pd.bdate_range("2024-01-02", periods=5)
    price = [10.0, 10.0] + [8.0 / (1 + bonus)] * 3
    market = pd.DataFrame(
        {"trade_date": dates, "symbol": "600000.SH", "open": price, "close": price}
    )
    targets = pd.DataFrame(
        {
            "trade_date": dates[:4],
            "symbol": "600000.SH",
            "target_weight": [1.0, 0.0 if sell else 1.0, 1.0, 1.0],
        }
    )
    costs = BacktestConfig(
        initial_cash=8000,
        commission_rate=0,
        minimum_commission=0,
        transfer_fee_rate=0,
        stamp_duty_rate=0,
        slippage_bps=0,
    )
    events = pd.DataFrame(
        [
            {
                "symbol": "600000.SH",
                "record_date": dates[1],
                "ex_date": dates[2],
                "dividend": 2.0,
                "pay_date": dates[pay],
                "bonus": bonus,
                "list_date": dates[3],
            }
        ]
    )
    result = run_backtest(market, targets, costs, distributions=events)
    assert audit_ledger(
        result.equity,
        result.trades,
        result.positions,
        8000,
        distributions=result.distributions,
    )["passed"]
    return result


def test_payment_at_close_waits_for_next_open_rebalance():
    r = simulate()
    assert r.equity.receivable.tolist() == [0, 0, 1600, 0, 0]
    assert r.equity.cash.tolist() == [8000, 0, 0, 1600, 0]
    assert r.positions.shares.tolist() == [800, 800, 800, 1000]
    assert r.equity.equity.eq(8000).all()


def test_selling_on_ex_date_does_not_forfeit_payment():
    r = simulate(sell=True)
    assert r.equity.cash.tolist() == [8000, 0, 6400, 1600, 0]
    assert r.equity.equity.eq(8000).all()


def test_bonus_shares_marked_but_locked_until_listing():
    r = simulate(sell=True, bonus=1.0, pay=2)
    assert r.trades.iloc[1].shares == 800
    assert r.positions.iloc[1].shares == 800
    assert r.equity.cash.iloc[2] == 4800
    assert r.equity.equity.eq(8000).all()


def test_no_payment_before_ex_date():
    with pytest.raises(ValueError, match="settlement"):
        simulate(pay=1)
