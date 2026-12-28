"""Optional order-level replay on licensed market data. See README for the schema."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from reproduce_turnover import DATA, LABELS, R, check, load_ranks, replay, signals

from quant_lab.backtest.audit import audit_ledger
from quant_lab.backtest.engine import BacktestConfig, run_backtest
from quant_lab.portfolio.selection import TARGET_COLUMNS, select_targets
from quant_lab.strategy.sandbox import StrategySpec, build_composite_signal


def simulate(panel, market, events, calendar):
    spec = StrategySpec({"score": 1.0}, rebalance_frequency="M")
    fees = BacktestConfig()
    score = build_composite_signal(panel.assign(in_universe=True), spec)
    dates = dict(list(score.groupby("trade_date")))
    # Retain all signal-day prices, and daily histories once a name can enter.
    top = panel.groupby("trade_date").score.rank(ascending=False, method="min") <= 32
    first = panel[top].groupby("symbol").trade_date.min()
    needed = market.trade_date.ge(market.symbol.map(first)) | market.trade_date.isin(
        dates
    )
    bars = market[needed & market.trade_date.isin(calendar)]
    actions = events[
        events.symbol.isin(first.index)
        & events.ex_date.between(calendar[0], calendar[-1])
    ]

    def rebalance(dt, day, balance, held, marks):
        if dt in dates:
            equity = balance + sum(q * marks[s] for s, q in held.items())
            return select_targets(
                dates[dt], day.reset_index(drop=True), held, equity, spec, fees
            )[0]
        return None

    result = run_backtest(
        bars,
        pd.DataFrame(columns=TARGET_COLUMNS),
        fees,
        target_builder=rebalance,
        distributions=actions,
    )
    audit = audit_ledger(
        result.equity,
        result.trades,
        result.positions,
        fees.initial_cash,
        distributions=result.distributions,
    )
    check(audit["passed"], "ledger audit")
    return result


def main(folder):
    replay()
    x = load_ranks()
    ids = pd.read_csv(DATA / "comparison_ids.csv").set_index("id").symbol
    check(
        ids.is_unique
        and ids.index.is_unique
        and ids.sort_index().is_monotonic_increasing,
        "symbol mapping",
    )
    panel = pd.DataFrame(
        {"trade_date": pd.to_datetime(x.date), "symbol": x.id.map(ids)}
    )
    check(panel.symbol.notna().all(), "missing symbols")
    market = pd.read_parquet(folder / "market.parquet")
    events = pd.read_parquet(folder / "events.parquet")
    out = R / "turnover_comparison"
    ref = pd.read_csv(out / "nav.csv", index_col=0, parse_dates=True)
    flows = pd.read_csv(DATA / "comparison_cash.csv", index_col=0, parse_dates=True)
    for i, s in enumerate(signals(x)):
        result = simulate(panel.assign(score=s), market, events, ref.index)
        equity = result.equity.set_index("trade_date").equity
        pd.testing.assert_index_equal(equity.index, ref.index, check_names=False)
        np.testing.assert_allclose(equity, ref[LABELS[i]] * 1e6, rtol=0, atol=1e-5)
        volume = (
            result.trades.groupby("trade_date")
            .gross.sum()
            .reindex(ref.index, fill_value=0)
        )
        np.testing.assert_allclose(
            volume, flows[f"buy{i}"] + flows[f"sell{i}"], rtol=0, atol=1e-5
        )
        print(LABELS[i], "daily equity and traded notional verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
