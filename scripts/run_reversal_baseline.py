"""Run the five-day reversal diagnostic on a small synthetic panel."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.data.synthetic import make_synthetic_daily_data
from quant_lab.evaluation.diagnostics import (
    add_execution_returns,
    information_coefficient,
)
from quant_lab.factors import compute_factor


def main() -> None:
    prices = make_synthetic_daily_data(n_symbols=12, n_days=100, seed=42)
    # Synthetic prices have adj_factor=1 throughout.
    prices["adj_open"] = prices["open"] * prices["adj_factor"]

    keys = ["trade_date", "symbol"]
    label_column = "next_open_return_5d"
    scores = compute_factor(prices, "reversal_5")
    labels = add_execution_returns(prices, periods=5)
    panel = scores.merge(labels[[*keys, label_column]], on=keys, validate="one_to_one")
    daily_ic = information_coefficient(panel, "factor", label_column)
    valid_ic = daily_ic.dropna()

    first_date = valid_ic.index[0]
    snapshot = panel.loc[
        panel["trade_date"].eq(first_date), ["symbol", "factor", label_column]
    ]
    snapshot = snapshot.sort_values("factor", ascending=False)

    print("Synthetic data | five-day reversal diagnostic")
    print(f"Rows: {len(panel)} | valid RankIC days: {len(valid_ic)}/{len(daily_ic)}")
    print(f"First signal date with valid RankIC: {first_date:%Y-%m-%d}")
    print(snapshot.to_string(index=False, float_format=lambda value: f"{value:+.4f}"))
    print(f"First valid RankIC: {valid_ic.iloc[0]:+.4f}")
    print(f"Mean daily RankIC: {valid_ic.mean():+.4f}")


if __name__ == "__main__":
    main()
