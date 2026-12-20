import numpy as np
import pandas as pd
import pytest

from quant_lab.models.overnight_ranking import (
    monthly_relevance,
    ranking_data,
    top_metrics,
)
from quant_lab.research.overnight_ml import FEATURES


def test_monthly_groups_are_contiguous_and_ignore_future_missing_labels():
    frame = pd.DataFrame({
        "trade_date": pd.to_datetime(["2022-01-31"] * 3 + ["2022-02-28"] * 2),
        "symbol": ["A", "B", "C", "A", "B"],
        "future_return": [0.01, 0.02, np.nan, -0.11, -0.22],
    })
    for name in FEATURES:
        frame[name] = np.arange(5)
    x, y, sizes = ranking_data(frame.sample(frac=1, random_state=1))
    assert list(x.iloc[:, 0]) == [0, 1, 3, 4]
    assert list(sizes) == [2, 2]
    assert list(y) == [0, 9, 9, 0]
    assert monthly_relevance(pd.Series([1., 1., 2.])).iloc[0] == 2


def test_missing_top_label_does_not_promote_lower_selection():
    frame = pd.DataFrame({"symbol": list("ABCD"), "score": [4, 3, 2, 1],
                          "future_return": [np.nan, 0.1, 0.0, -0.1]})
    result = top_metrics(frame, "score", 2)
    assert result["observed"] == 1
    assert result["top_return"] == pytest.approx(0.1)
    assert result["ndcg"] == pytest.approx(1.0)
    frame["score"] = [1, 1, 1, 1]
    assert top_metrics(frame.iloc[::-1], "score", 2) == result
