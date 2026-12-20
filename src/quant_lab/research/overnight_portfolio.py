"""Common monthly portfolio rules and reconciled execution exports."""

from dataclasses import replace

import numpy as np
import pandas as pd

from quant_lab.backtest.audit import audit_ledger
from quant_lab.backtest.metrics import equal_weight_benchmark, performance_metrics
from quant_lab.research.overnight_ml import KEYS
from quant_lab.research.overnight_training import FEATURE_SETS
from quant_lab.strategy.sandbox import StrategySpec, annual_returns, run_strategy


def verify_adjustment_dates(bt, marks, following):
    """Check reference-price changes against the full list of prior holdings."""
    held = bt.positions.loc[bt.positions.trade_date.isin(following.index)]
    dates = held.trade_date.map(following)
    keys = pd.MultiIndex.from_arrays([dates, held.symbol], names=KEYS)
    reference = marks.preclose.reindex(keys).set_axis(held.index)
    if not reference.gt(0).all():
        raise ValueError("Missing exchange reference for an overnight position")
    expected = keys[held.close.sub(reference).abs().gt(0.0051)]
    events = bt.adjustments.set_index(KEYS, verify_integrity=True)
    if not events.index.symmetric_difference(expected).empty:
        raise ValueError("Unexpected or missing reinvestment event")
    if events.empty:
        return
    np.testing.assert_allclose(
        events.exchange_preclose, marks.preclose.reindex(events.index), atol=1e-10
    )


def adjusted_overnight_proxy(bt, marks, sessions):
    """Replace only overnight returns at the raw ledger's prior close exposures."""
    equity = bt.equity.set_index("trade_date").equity
    pos = bt.positions.loc[bt.positions.trade_date.lt(sessions[-1])]
    prev_key = pd.MultiIndex.from_frame(pos[KEYS])
    dates = pos.trade_date.map(pd.Series(sessions[1:], index=sessions[:-1]))
    today_key = pd.MultiIndex.from_arrays([dates, pos.symbol], names=KEYS)
    before = marks.reindex(prev_key).set_axis(pos.index)
    today = marks.reindex(today_key).set_axis(pos.index)
    if not today.research_segment.eq(before.research_segment).all():
        raise ValueError("Cannot value an overnight exposure across a gap")
    exposure = pos.market_value / pos.trade_date.map(equity)
    difference = today.adj_open / before.adj_close - today.open / pos.close
    if not np.isfinite(difference).all():
        raise ValueError("Missing overnight prices")
    correction = (exposure * difference).groupby(dates).sum()
    return (
        1
        + equity.pct_change(fill_method=None).fillna(0)
        + correction.reindex(sessions, fill_value=0)
    ).cumprod()


def run_accounts(scores, market, names, terms, config, output, *, ml=False):
    """Use only signal-time columns for selection, and complete histories for execution."""
    output.mkdir()
    prices = market.loc[market.trade_date.ge(scores.trade_date.min())].copy()
    sessions = pd.DatetimeIndex(sorted(prices.trade_date.unique()))
    following = pd.Series(sessions[1:], index=sessions[:-1])
    marks = prices.set_index(KEYS)[
        ["open", "adj_open", "adj_close", "research_segment", "preclose"]
    ]
    signals = scores[KEYS + list(names)].assign(in_universe=True)
    raw = replace(config, reinvest_adjustments=False)
    free = replace(
        raw,
        commission_rate=0,
        minimum_commission=0,
        transfer_fee_rate=0,
        stamp_duty_rate=0,
        historical_stamp_duty_rate=0,
        slippage_bps=0,
    )
    modes = {"raw": raw, "raw_zero": free}
    if ml:
        modes.update(
            adjusted=replace(raw, reinvest_adjustments=True),
            adjusted_zero=replace(free, reinvest_adjustments=True),
        )

    metrics, books, audits = [], {}, {}
    nav = pd.DataFrame(index=sessions.rename("trade_date"))
    for name in names:
        spec = StrategySpec({name: 1.0}, **terms)
        for mode, fees in modes.items():
            if fees.reinvest_adjustments and name not in FEATURE_SETS:
                continue
            account = f"{name}_{mode}"
            result = run_strategy(signals, prices, spec, fees)
            bt = result.backtest
            if fees.reinvest_adjustments:
                verify_adjustment_dates(bt, marks, following)
            if not bt.trades.trade_date.eq(bt.trades.signal_date.map(following)).all():
                raise ValueError(f"Execution timing mismatch: {account}")
            target = output / account
            target.mkdir()
            for field in [
                "equity",
                "positions",
                "trades",
                "targets",
                "execution_issues",
                "adjustments",
            ]:
                getattr(bt, field).to_parquet(target / f"{field}.parquet", index=False)
            audit = audit_ledger(
                pd.read_parquet(target / "equity.parquet"),
                pd.read_parquet(target / "trades.parquet"),
                pd.read_parquet(target / "positions.parquet"),
                fees.initial_cash,
                adjustments=pd.read_parquet(target / "adjustments.parquet"),
            )
            if not audit["passed"]:
                raise ValueError(f"Ledger audit failed: {account}: {audit['checks']}")
            audits[account] = audit
            nav[account] = bt.equity.set_index("trade_date").equity / fees.initial_cash
            metrics.append(
                {
                    "account": account,
                    **result.metrics,
                    **result.diagnostics,
                    "adjustments": len(bt.adjustments),
                    "annual_turnover": result.metrics["turnover"]
                    * 252
                    / (len(sessions) - 1),
                }
            )
            if not fees.reinvest_adjustments:
                nav[account + "_proxy"] = adjusted_overnight_proxy(bt, marks, sessions)
            if ml and name == "Base" and not fees.reinvest_adjustments:
                books[mode] = bt
        print(f"Audited portfolios: {name}", flush=True)
    for label, col in [("EW_raw", "close"), ("EW_adjusted", "adj_close")]:
        bench = equal_weight_benchmark(
            prices, config.initial_cash, eligibility_col="in_index", price_col=col
        )
        nav[label] = bench.set_index("trade_date").equity / config.initial_cash
        metrics.append({"account": label, **performance_metrics(bench)})
    if nav.isna().any(axis=None):
        raise ValueError("Inconsistent portfolio calendars")
    report = pd.DataFrame(metrics).set_index("account")
    # The shared sandbox always uses adjusted closes. For raw ledgers
    # compare against the same original-price convention instead.
    for account in audits:
        benchmark = "EW_adjusted" if "_adjusted" in account else "EW_raw"
        report.at[account, "benchmark"] = benchmark
        report.at[account, "annual_excess_return"] = (
            report.at[account, "annual_return"] - report.at[benchmark, "annual_return"]
        )
    report.to_csv(output / "performance.csv")
    nav.to_csv(output / "daily_nav.csv")
    years = {
        name: annual_returns(curve.rename("equity").reset_index()).set_index("year")[
            "return"
        ]
        for name, curve in nav.items()
    }
    pd.DataFrame(years).to_csv(output / "annual_returns.csv")
    pd.DataFrame(
        {
            name: performance_metrics(nav[[name]].rename(columns={name: "equity"}))
            for name in nav
            if name.endswith("_proxy")
        }
    ).T.to_csv(output / "sensitivity.csv")
    return nav, books, audits
