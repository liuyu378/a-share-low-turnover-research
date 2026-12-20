"""Attribute differences between base-model ranking, targets and realized P&L."""

from dataclasses import replace

import numpy as np
import pandas as pd

from quant_lab.backtest.audit import audit_ledger
from quant_lab.research.overnight_ml import KEYS
from quant_lab.strategy.sandbox import StrategySpec, run_strategy


def attribute_base(data, market, nav, books, costs, terms, output):
    output.mkdir()
    zero = books["raw_zero"]
    net = books["raw"]
    prices = market.loc[market.trade_date.ge(nav.index.min())]
    lookup = prices.set_index(KEYS)

    def marks(frame, date, column):
        keys = pd.MultiIndex.from_arrays([frame[date], frame.symbol], names=KEYS)
        return lookup[column].reindex(keys).set_axis(frame.index)

    ranked = data.sort_values(
        ["trade_date", "Base", "symbol"], ascending=[True, False, True]
    ).copy()
    ranked["rank"] = ranked.groupby("trade_date").cumcount() + 1
    pool = ranked.groupby("trade_date").future_return.mean()
    bands = {}
    for start, stop in [(1, 20), (21, 50), (51, 100), (1, 50), (1, 100)]:
        bucket = ranked.loc[ranked["rank"].between(start, stop)]
        bands[f"{start}-{stop}"] = (
            bucket.groupby("trade_date").future_return.mean() - pool
        )
    pd.DataFrame(bands).to_csv(output / "monthly_band_excess.csv")

    schedule = (
        ranked[["trade_date", "entry", "exit"]]
        .drop_duplicates()
        .set_index("trade_date")
        .sort_index()
    )
    bridge = pd.DataFrame(index=schedule.index)

    def monthly(curve):
        return schedule.exit.map(curve) / curve.reindex(schedule.index) - 1

    opening = marks(ranked, "entry", "open")
    close = marks(ranked, "exit", "close")
    valid = (
        marks(ranked, "entry", "is_suspended").eq(False)
        & marks(ranked, "entry", "is_suspended_known").eq(True)
        & opening.gt(0)
    )
    if not close.loc[valid].gt(0).all():
        raise ValueError("Unresolved month-end marks")
    ranked["raw"] = (close / opening - 1).where(valid, 0.0)
    selected = ranked.merge(
        zero.targets[KEYS + ["target_weight"]], on=KEYS, validate="one_to_one"
    )
    if len(selected) != len(zero.targets):
        raise ValueError("Unknown target")
    bridge["EW"] = monthly(nav.EW_raw)
    bridge["pool"] = ranked.groupby("trade_date").raw.mean()
    bridge["strict20"] = (
        ranked.loc[ranked["rank"] <= 20].groupby("trade_date").raw.mean()
    )
    bridge["buffered"] = (
        (selected.raw * selected.target_weight).groupby(selected.trade_date).sum()
    )

    equity = zero.equity.set_index("trade_date")
    pos = zero.positions.merge(
        schedule.reset_index(),
        left_on="trade_date",
        right_on="entry",
        suffixes=("_fill", ""),
        validate="many_to_one",
    )
    pos["price"] = marks(pos, "entry", "open")
    pos["raw"] = marks(pos, "exit", "close") / pos.price - 1
    value = (pos.shares * pos.price).groupby(pos.trade_date).sum() + schedule.entry.map(
        equity.cash
    )
    pos["weight"] = pos.shares * pos.price / pos.trade_date.map(value)
    bridge["filled"] = (pos.weight * pos.raw).groupby(pos.trade_date).sum()
    bridge["zero"] = monthly(nav.Base_raw_zero)
    bridge["net"] = monthly(nav.Base_raw)
    overnight = value / equity.equity.reindex(schedule.index) - 1
    np.testing.assert_allclose(
        (1 + bridge.filled) * (1 + overnight) - 1, bridge.zero, atol=1e-10
    )
    if bridge.isna().any(axis=None):
        raise ValueError("Missing monthly bridge values")
    total = (1 + bridge).prod() - 1
    annual = (1 + total) ** (252 / (len(nav) - 1)) - 1
    bridge.to_csv(output / "monthly_bridge.csv")
    pd.DataFrame(
        {"total_return": total, "annual_return": annual, "step": annual.diff()}
    ).to_csv(output / "annual_bridge.csv")
    index = prices.loc[prices.in_index, KEYS + ["close"]].merge(
        schedule.reset_index(), on="trade_date"
    )
    gap = (
        (marks(index, "entry", "open") / index.close - 1)
        .groupby(index.trade_date)
        .mean()
    )
    schedule.assign(portfolio_gap=overnight, benchmark_gap=gap).to_csv(
        output / "overnight_detail.csv"
    )
    changes = selected[KEYS + ["target_weight", "raw"]].merge(
        pos[KEYS + ["weight", "raw"]], on=KEYS, how="outer", validate="one_to_one"
    )
    issues = zero.execution_issues
    limits = issues.loc[
        issues.side.isin(["BUY", "SELL", "REBALANCE"]),
        ["signal_date", "symbol", "reason"],
    ]
    changes = changes.merge(
        limits.rename(columns={"signal_date": "trade_date"}),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    changes["effect"] = (
        changes.weight.fillna(0) - changes.target_weight.fillna(0)
    ) * changes.raw_y.combine_first(changes.raw_x)
    changes["reason"] = changes.reason.fillna("rounding_or_other")
    attribution = changes.pivot_table(
        index="trade_date",
        columns="reason",
        values="effect",
        aggfunc="sum",
        fill_value=0,
    )
    np.testing.assert_allclose(
        attribution.sum(axis=1), bridge.filled - bridge.buffered, atol=1e-10
    )
    attribution.to_csv(output / "execution_effects.csv")
    changes.to_csv(output / "deviations.csv", index=False)
    trades = net.trades.copy()
    trades["slippage"] = (
        (trades.price - marks(trades, "trade_date", "open"))
        * trades.shares
        * np.where(trades.side.eq("BUY"), 1, -1)
    )
    trades.groupby(trades.trade_date.dt.year)[["fee", "tax", "slippage"]].sum().to_csv(
        output / "costs_by_year.csv"
    )

    # Predeclared concentration and execution-cost controls from study 06.
    double = replace(
        costs,
        commission_rate=2 * costs.commission_rate,
        minimum_commission=2 * costs.minimum_commission,
        transfer_fee_rate=2 * costs.transfer_fee_rate,
        stamp_duty_rate=2 * costs.stamp_duty_rate,
        historical_stamp_duty_rate=2 * costs.historical_stamp_duty_rate,
        slippage_bps=2 * costs.slippage_bps,
    )
    base = StrategySpec({"Base": 1.0}, **terms)
    signals = data[KEYS + ["Base"]].assign(in_universe=True)
    controls = {
        f"top_{n}": (replace(base, top_n=n, exit_rank=n, max_weight=1 / n), costs)
        for n in (20, 50, 100)
    }
    controls["double_cost"] = base, double
    rows = []
    for name, (spec, fees) in controls.items():
        result = run_strategy(signals, prices, spec, fees)
        bt = result.backtest
        if not audit_ledger(bt.equity, bt.trades, bt.positions, fees.initial_cash)[
            "passed"
        ]:
            raise ValueError(f"Invalid sensitivity account: {name}")
        rows.append(
            {
                "variant": name,
                **result.metrics,
                "annual_turnover": result.metrics["turnover"] * 252 / (len(nav) - 1),
            }
        )
    pd.DataFrame(rows).to_csv(output / "robustness.csv", index=False)
