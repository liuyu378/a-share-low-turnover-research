"""Independent accounting checks for saved backtest outputs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def audit_ledger(equity, trades, positions, initial_cash: float, *, adjustments=None,
                 distributions=None) -> dict:
    """Audit a zero-initial-position account with no external cash flows.

    This uses saved executions and optional reference-price adjustments.
    Passing cannot establish that market data,
    dividends, tax assumptions or the original strategy were economically valid.
    """
    if isinstance(initial_cash, bool) or not math.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")
    equity, trades, positions = (frame.copy() for frame in (equity, trades, positions))
    for frame, columns in (
        (equity, ["trade_date", "cash", "market_value", "equity"]),
        (trades, ["trade_date", "signal_date", "symbol", "side", "shares", "price", "gross", "fee", "tax"]),
        (positions, ["trade_date", "symbol", "shares", "close", "market_value"]),
    ):
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing ledger columns: {sorted(missing)}")
        frame["trade_date"] = pd.to_datetime(frame.trade_date, errors="raise")
        if frame.trade_date.isna().any():
            raise ValueError("Ledger dates cannot be missing")
    if equity.empty or equity.trade_date.duplicated().any() or positions.duplicated(["trade_date", "symbol"]).any():
        raise ValueError("Equity must be nonempty; equity/position primary keys must be unique")
    equity = equity.sort_values("trade_date").set_index("trade_date")
    dates = equity.index
    checks = {}

    def close_check(name, actual, expected):
        actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        differences = np.abs(actual - expected)
        checks[name] = {"passed": bool(np.isclose(actual, expected, rtol=1e-9, atol=1e-6).all()),
                        "maximum_absolute_error": float(differences.max()) if differences.size and np.isfinite(differences).all() else (0.0 if not differences.size else None)}

    for label, frame, fields in (
        ("equity", equity, ["cash", "market_value", "equity"]),
        ("trades", trades, ["shares", "price", "gross", "fee", "tax"]),
        ("positions", positions, ["shares", "close", "market_value"]),
    ):
        values = frame[fields].to_numpy(dtype=float)
        checks[label + "_finite_nonnegative"] = {"passed": bool(np.isfinite(values).all() and (values >= -1e-8).all())}
    checks["positive_integer_shares"] = {"passed": all(
        bool((frame.shares > 0).all() and frame.shares.eq(np.floor(frame.shares)).all()) for frame in (trades, positions))}
    checks["valid_trade_sides"] = {"passed": bool(trades.side.isin(["BUY", "SELL"]).all())}
    checks["positive_trade_prices"] = {"passed": bool(trades.price.gt(0).all())}
    checks["dates_within_equity_calendar"] = {"passed": bool(trades.trade_date.isin(dates).all() and positions.trade_date.isin(dates).all())}
    close_check("gross_equals_price_times_shares", trades.gross, trades.price * trades.shares)
    close_check("position_values_equal_marks_times_shares", positions.market_value, positions.close * positions.shares)
    expected = equity.cash + equity.market_value
    if distributions is not None:
        expected += equity.receivable
    close_check("equity_equals_cash_plus_market_value", equity.equity, expected)
    daily_market_value = positions.groupby("trade_date").market_value.sum().reindex(dates, fill_value=0)
    close_check("daily_position_values_match_equity", equity.market_value, daily_market_value)

    cash_flow = trades.gross.where(trades.side.eq("SELL"), -trades.gross) - trades.fee - trades.tax
    daily_cash = cash_flow.groupby(trades.trade_date).sum().reindex(dates, fill_value=0)
    trade_shares = trades.assign(net_shares=trades.shares.where(trades.side.eq("BUY"), -trades.shares))
    symbols = sorted(set(trades.symbol) | set(positions.symbol))
    changes = trade_shares.pivot_table(index="trade_date", columns="symbol", values="net_shares", aggfunc="sum").reindex(index=dates, columns=symbols).fillna(0)
    actual = positions.pivot(index="trade_date", columns="symbol", values="shares").reindex(index=dates, columns=symbols).fillna(0)
    if adjustments is not None and not adjustments.empty:
        events = adjustments.copy()
        events["trade_date"] = pd.to_datetime(events.trade_date)
        if events.duplicated(["trade_date", "symbol"]).any():
            raise ValueError("Duplicate reference-price adjustment")
        prior_dates = dates.to_series().shift()
        events["prior_date"] = events.trade_date.map(prior_dates)
        previous = positions.set_index(["trade_date", "symbol"]).reindex(
            pd.MultiIndex.from_frame(events[["prior_date", "symbol"]])
        )
        close_check("adjustment_prior_shares", events.prior_shares, previous.shares)
        close_check("adjustment_prior_mark", events.previous_close, previous.close)
        rebased = events.prior_shares + events.share_delta
        checks["valid_reinvestment"] = {"passed": bool(
            events.exchange_preclose.gt(0).all() and events.cash_delta.ge(0).all()
            and events.cash_delta.lt(events.exchange_preclose).all()
            and rebased.ge(0).all() and rebased.eq(np.floor(rebased)).all()
        )}
        close_check("adjustment_conserves_value", events.prior_shares * events.previous_close,
                    rebased * events.exchange_preclose + events.cash_delta)
        daily_cash += events.groupby("trade_date").cash_delta.sum().reindex(dates, fill_value=0)
        deltas = events.pivot(index="trade_date", columns="symbol", values="share_delta")
        changes = changes.add(deltas.reindex(index=dates, columns=symbols).fillna(0))
    if distributions is not None and not distributions.empty:
        if adjustments is not None and not adjustments.empty:
            raise ValueError("Cannot audit two corporate action methods together")
        paid = distributions.groupby("pay_date").cash_delta.sum().reindex(dates, fill_value=0)
        accrued = distributions.groupby("ex_date").cash_delta.sum().reindex(dates, fill_value=0)
        close_check("receivables_reconcile", equity.receivable, (accrued - paid).cumsum())
        daily_cash += paid
        gifts = distributions.pivot(index="ex_date", columns="symbol", values="share_delta")
        changes += gifts.reindex(index=dates, columns=symbols).fillna(0)
        registered = distributions.merge(positions, left_on=["record_date","symbol"],
                                         right_on=["trade_date","symbol"], how="left")
        close_check("record_date_positions", registered.shares, registered.prior_shares)
    close_check("cash_reconciles_from_executions", equity.cash, initial_cash + daily_cash.cumsum())
    close_check("holdings_reconcile_from_executions", actual.to_numpy(), changes.cumsum().to_numpy())
    checks["never_short_from_executions"] = {"passed": bool(changes.cumsum().ge(0).all(axis=None))}

    signals = pd.to_datetime(trades.signal_date, errors="raise")
    next_slots = dates.searchsorted(signals, side="right")
    valid_slots = next_slots < len(dates)
    next_dates = dates.take(np.minimum(next_slots, len(dates) - 1))
    checks["execution_on_next_observed_session"] = {"passed": bool(
        signals.notna().all() and signals.isin(dates).all() and valid_slots.all()
        and np.array_equal(next_dates.to_numpy(), trades.trade_date.to_numpy()))}
    fees = float(trades[["fee", "tax"]].sum().sum())
    net_profit = float(equity.equity.iloc[-1] - initial_cash)
    gross_profit = net_profit + fees
    fees = fees if math.isfinite(fees) else None
    net_profit = net_profit if math.isfinite(net_profit) else None
    gross_profit = gross_profit if math.isfinite(gross_profit) else None
    note = ("Reference-price adjustments are reconciled, actual shareholder distributions are unverified."
            if adjustments is not None and not adjustments.empty
            else "No reference-price adjustments were included.")
    return {"passed": all(item["passed"] for item in checks.values()), "sessions": len(equity),
            "trade_count": len(trades), "checks": checks,
            "net_profit": net_profit, "explicit_fees_and_taxes": fees,
            "net_profit_plus_explicit_costs": gross_profit,
            "limitations": "Saved ledger reconciliation. Adding fees back holds fills fixed. " + note}
