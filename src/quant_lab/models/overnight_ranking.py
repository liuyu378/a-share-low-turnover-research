"""Month-specific relevance grades and top-k metrics for overnight signals."""

import numpy as np
import pandas as pd

from quant_lab.research.overnight_ml import FEATURES, KEYS


def monthly_relevance(values: pd.Series) -> pd.Series:
    """Linear 0..9 grades, equal returns share the same average percentile."""
    percentile = (values.rank(method="average") - 1) / max(1, values.count() - 1)
    return np.floor(10 * percentile).clip(upper=9)


def ranking_data(frame: pd.DataFrame):
    """One contiguous LightGBM query per signal month, training/validation only."""
    ordered = frame.loc[np.isfinite(frame.future_return)].sort_values(KEYS)
    if ordered.empty or ordered.duplicated(KEYS).any() or ordered.trade_date.isna().any():
        raise ValueError("Expected unique, dated training examples")
    groups = ordered.groupby("trade_date", sort=False)
    sizes = groups.size().to_numpy()
    labels = groups.future_return.transform(monthly_relevance).astype("int32")
    return ordered[FEATURES], labels, sizes


def top_metrics(frame: pd.DataFrame, score: str, k: int = 20) -> dict:
    """Freeze picks before observing outcomes. NDCG uses labeled rows only."""
    if k < 1 or len(frame) < k or not np.isfinite(frame[score]).all():
        raise ValueError("Expected at least k candidates with finite predictions")
    ranked = frame.sort_values([score, "symbol"], ascending=[False, True])
    returns = ranked.future_return.replace([np.inf, -np.inf], np.nan)
    selected = returns.iloc[:k]
    valid = returns.dropna()
    grades = monthly_relevance(valid).to_numpy()
    discount = 1 / np.log2(np.arange(min(k, len(grades))) + 2)
    best = np.sort(grades)[::-1][:k] @ discount
    return {
        "ndcg": float(grades[:k] @ discount / best) if best > 0 else np.nan,
        "observed": int(selected.count()),
        "top_return": selected.mean(),
        "top_excess": selected.mean() - valid.mean(),
    }
