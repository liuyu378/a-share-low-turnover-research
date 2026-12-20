"""Point-in-time volatility, liquidity and price/activity features for study 08."""

import numpy as np
import pandas as pd

from quant_lab.factors.library import (
    amihud_20,
    price_volume_corr_20,
    turnover_mean_20,
    volatility_20,
    volatility_60,
)
from quant_lab.research.overnight_ml import KEYS

BLOCKS = {
    "Vol": ["volatility_20", "volatility_60"],
    "Liq": ["amihud_20", "turnover_mean_20"],
    "PV": ["price_volume_corr_20"],
}
EXTRA = [name for block in BLOCKS.values() for name in block]


def extra_features(market: pd.DataFrame, signal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute on full per-stock histories, then select the monthly snapshots."""
    columns = KEYS + ["adj_close", "close", "research_segment", "amount",
                      "turnover_rate", "is_suspended", "amount_outside_price_range"]
    work = market[columns].sort_values(KEYS[::-1]).reset_index(drop=True)
    if work.duplicated(KEYS).any() or work.research_segment.isna().any():
        raise ValueError("Expected unique price rows with valid research segments")
    selected = work.trade_date.isin(signal_dates)
    result = work.loc[selected, KEYS].copy()
    # The library groups by symbol. Give each continuous segment its own group.
    work["symbol"] = work.groupby(["symbol", "research_segment"], sort=False).ngroup()
    invalid = work.is_suspended | work.amount_outside_price_range
    work.loc[invalid, ["amount", "turnover_rate"]] = np.nan
    work.loc[work.is_suspended, "adj_close"] = np.nan
    for function in (volatility_20, volatility_60, amihud_20, turnover_mean_20, price_volume_corr_20):
        values = function(work)
        result[function.__name__] = values.loc[selected]
    result[EXTRA] = result[EXTRA].replace([np.inf, -np.inf], np.nan)
    return result.sort_values(KEYS).reset_index(drop=True)
