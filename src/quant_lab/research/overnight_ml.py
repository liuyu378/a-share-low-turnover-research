"""Yearly walk-forward learning on monthly overnight-factor cross sections."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.evaluation.preprocess import zscore
from quant_lab.factors.overnight import FACTORS, PARTS
from quant_lab.models.dataset import TimeSplit, cross_sectional_rank_label

FEATURES = [f"part_{i}" for i in range(1, 6)]
KEYS = ["trade_date", "symbol"]


def signal_inputs(scores):
    """Standardize observable scores before joining any future prices."""
    if scores.duplicated(KEYS).any():
        raise ValueError("Duplicate score key")
    eligible = scores.eligible & np.isfinite(scores[FACTORS]).all(axis=1)
    panel = scores.loc[eligible, KEYS + FACTORS].sort_values(KEYS).reset_index(drop=True)
    panel[FEATURES] = panel.groupby("trade_date")[PARTS].transform(zscore)
    if not np.isfinite(panel[FEATURES]).all(axis=None):
        raise ValueError("Degenerate feature cross section")
    panel["OLD"] = panel["OLD_Overnight"]
    panel["NEW"] = -panel["NEW_Overnight"]
    return panel


def monthly_panel(scores: pd.DataFrame, market: pd.DataFrame, sessions: pd.DatetimeIndex):
    """Pair each month-end score with next month's open-to-close return."""
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Trading calendar must be unique and sorted")
    months = sessions.to_series().groupby(sessions.to_period("M")).agg(["min", "max"])
    schedule = pd.DataFrame({
        "trade_date": months["max"],
        "entry": months["min"].shift(-1),
        "exit": months["max"].shift(-1),
    }).dropna().reset_index(drop=True)
    if not schedule.exit.dt.to_period("M").eq(schedule.trade_date.dt.to_period("M") + 1).all():
        raise ValueError("Missing calendar month")
    panel = signal_inputs(scores).merge(
        schedule, on="trade_date", how="inner", validate="many_to_one"
    ).sort_values(KEYS).reset_index(drop=True)
    if panel.trade_date.nunique() != len(schedule):
        raise ValueError("Missing eligible signal month")
    prices = market.set_index(KEYS, verify_integrity=True)
    signal_segment = prices.reindex(pd.MultiIndex.from_frame(panel[KEYS])).research_segment
    signal_segment = signal_segment.set_axis(panel.index)

    def endpoint(date, price):
        index = pd.MultiIndex.from_arrays([panel[date], panel.symbol], names=KEYS)
        rows = prices.reindex(index).set_axis(panel.index)
        valid = (
            rows.is_suspended_known.eq(True) & rows.is_suspended.eq(False)
            & rows.research_segment.eq(signal_segment)
            & rows[price].gt(0) & np.isfinite(rows[price])
        )
        return rows[price].where(valid)

    panel["future_return"] = endpoint("exit", "adj_close") / endpoint("entry", "adj_open") - 1
    return cross_sectional_rank_label(panel, "future_return")


def training_windows(panel: pd.DataFrame, year: int, first_signal: pd.Timestamp):
    """Split on label realization dates without requiring access to test prices."""
    years = panel.exit.dt.year
    validation = panel.loc[years.eq(year - 1) & panel.exit.lt(first_signal)]
    train = panel.loc[years.lt(year - 1) & panel.exit.lt(validation.trade_date.min())]
    train = train.dropna(subset=["label"]).copy()
    validation = validation.dropna(subset=["label"]).copy()
    if train.empty or validation.empty:
        raise ValueError(f"Insufficient history for {year}")
    return train, validation


def yearly_split(panel: pd.DataFrame, year: int) -> TimeSplit:
    """Exclude labels that finish on or after the next block's first signal."""
    test = panel.loc[panel.exit.dt.year.eq(year)].copy()
    if test.empty:
        raise ValueError(f"Missing prediction year: {year}")
    train, validation = training_windows(panel, year, test.trade_date.min())
    return TimeSplit(train, validation, test)
