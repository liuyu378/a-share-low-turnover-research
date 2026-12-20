import numpy as np
import pandas as pd

from quant_lab.factors.overnight import FACTORS
from quant_lab.research.overnight_ml import FEATURES, monthly_panel, yearly_split


def test_split_purges_labels_and_preserves_unlabeled_predictions():
    dates = pd.date_range("2019-01-31", "2023-01-31", freq="ME")
    panel = pd.DataFrame({"trade_date": dates[:-1], "exit": dates[1:], "label": 0.1})
    panel.loc[panel.exit.dt.month.eq(5), "label"] = np.nan
    split = yearly_split(panel, 2022)
    assert split.train.exit.max() < split.validation.trade_date.min()
    assert split.validation.exit.max() < split.test.trade_date.min()
    assert split.test.trade_date.min() == pd.Timestamp("2021-12-31")
    assert len(split.test) == 12 and split.test.label.isna().sum() == 1
    assert split.train.label.notna().all() and split.validation.label.notna().all()


def test_future_marks_change_only_labels():
    dates = pd.DatetimeIndex(["2021-12-31", "2022-01-04", "2022-01-28"], name="trade_date")
    scores = pd.DataFrame({"trade_date": dates[0], "symbol": list("ABC"), "eligible": True})
    for column in FACTORS:
        scores[column] = [0.1, 0.2, 0.3]
    prices = pd.concat([scores[["symbol"]].assign(trade_date=d) for d in dates], ignore_index=True)
    prices = prices.assign(adj_open=10., adj_close=11., research_segment=1,
                           is_suspended_known=True, is_suspended=False)
    before = monthly_panel(scores, prices, dates)
    prices.loc[6, "adj_close"] = 12.
    prices.loc[7, "research_segment"] = 2
    prices.loc[5, "is_suspended"] = True
    after = monthly_panel(scores, prices, dates)
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
    assert len(after) == 3
    np.testing.assert_allclose(after.future_return, [0.2, np.nan, np.nan])
