"""Monthly overnight factors from section 3 of Dongwu Securities (2022-08-17)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.evaluation.preprocess import zscore
from quant_lab.universe.filters import UniverseConfig, build_universe_mask

PARTS = [f"Overnight_part{i}" for i in range(1, 6)]
FACTORS = ["OLD_Overnight", *PARTS, "NEW_Overnight"]
WINDOW = 20


def overnight_pairs(market: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Pair each adjusted opening gap with the preceding market session's turnover."""
    if not sessions.is_unique or not sessions.is_monotonic_increasing or sessions.hasnans:
        raise ValueError("Expected a sorted, unique trading calendar")
    if market.duplicated(["trade_date", "symbol"]).any():
        raise ValueError("Duplicate symbol-date keys")
    rows = market.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    rows["session"] = sessions.get_indexer(rows["trade_date"])
    if rows["session"].lt(0).any():
        raise ValueError("Price date outside the trading calendar")
    rows["traded"] = rows["is_suspended_known"].fillna(False) & ~rows["is_suspended"].fillna(True)
    previous = rows.groupby(["symbol", "research_segment"], sort=False)[
        ["session", "traded", "adj_close", "turnover_rate"]
    ].shift()
    consecutive = rows["session"].sub(previous["session"]).eq(1)
    paired = consecutive & rows["traded"] & previous["traded"].eq(True)
    gap = rows["adj_open"].div(previous["adj_close"].where(previous["adj_close"].gt(0))) - 1
    rows["overnight"] = gap.where(paired & rows["adj_open"].gt(0) & np.isfinite(gap))
    lagged = previous["turnover_rate"]
    rows["prior_turnover"] = lagged.where(paired & lagged.ge(0) & np.isfinite(lagged))
    return rows.sort_values("trade_date", kind="stable").reset_index(drop=True)


def build_month_end(pairs: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Keep observed index members, including missing scores, for coverage audits."""
    dates = pairs["trade_date"]
    if not dates.is_monotonic_increasing:
        raise ValueError("Pass date-sorted output from overnight_pairs")
    end = dates.searchsorted(date, side="right")
    current = pairs.iloc[dates.searchsorted(date):end]
    members = current.loc[current["in_zz500"]].copy()
    if members.empty:
        raise ValueError(f"No observed members on {date}")
    # Apply the report's 60-session listing threshold only on the signal date.
    eligible = build_universe_mask(members, UniverseConfig(min_listed_days=60))
    members["eligible"] = (
        eligible & members["is_st_known"] & members["is_suspended_known"]
    )
    result = members.set_index("symbol")[["trade_date", "eligible"]].copy()

    last = int(current["session"].iloc[0])
    start = pairs["session"].searchsorted(last - WINDOW + 1)
    window = pairs.iloc[start:end]
    window = window.loc[window["symbol"].isin(result.index)]
    returns = window.groupby("symbol")["overnight"]
    result["valid_returns"] = returns.count()
    compound = (1 + window["overnight"]).groupby(window["symbol"]).prod(min_count=WINDOW)
    result["OLD_Overnight"] = (compound - 1).where(result["eligible"])

    valid = window.dropna(subset=["overnight", "prior_turnover"])
    result["valid_pairs"] = valid.groupby("symbol").size().reindex(result.index, fill_value=0)
    qualified = result.index[result["eligible"] & result["valid_pairs"].eq(WINDOW)]
    ranked = valid.loc[valid["symbol"].isin(qualified)].sort_values(
        ["symbol", "prior_turnover", "trade_date"]
    )
    group_number = ranked.groupby("symbol").cumcount() // (WINDOW // len(PARTS))
    means = ranked.groupby(["symbol", group_number.rename("part")])["overnight"].mean()
    grouped = means.unstack("part").reindex(columns=range(len(PARTS)))
    grouped.columns = PARTS
    result = result.join(grouped)
    result["z_low"] = zscore(result[PARTS[0]])
    result["z_high"] = zscore(result[PARTS[-1]])
    result["NEW_Overnight"] = result["z_low"] - result["z_high"]
    return result.reset_index().sort_values("symbol").reset_index(drop=True)
