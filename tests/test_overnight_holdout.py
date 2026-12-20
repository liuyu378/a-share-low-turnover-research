"""Guard the temporal boundaries of the fixed 2025 evaluation."""

import json

import pandas as pd
import pytest

from quant_lab.factors.overnight import FACTORS
from quant_lab.research import overnight_holdout as holdout
from quant_lab.research.overnight_holdout import holdout_dates, validate_forecasts
from quant_lab.research.overnight_ml import training_windows


def test_freeze_does_not_require_or_learn_from_test_rows():
    dates = pd.date_range("2019-01-31", "2025-12-31", freq="ME")
    panel = pd.DataFrame({"trade_date": dates[:-1], "exit": dates[1:], "label": 0.1})
    first = pd.Timestamp("2024-12-31")
    history = panel.loc[panel.exit <= first]
    train, val = training_windows(history, 2025, first)
    assert train.exit.max() == pd.Timestamp("2023-11-30")
    assert val.exit.max() == pd.Timestamp("2024-11-30")
    panel.loc[panel.exit >= first, "label"] = 0.99
    for actual, expected in zip(training_windows(panel, 2025, first), (train, val)):
        pd.testing.assert_frame_equal(actual, expected)


def test_calendar_keeps_december_signal_and_omits_incomplete_labels():
    dates = pd.bdate_range("2024-12-31", "2025-12-31")
    signals = holdout_dates(dates)
    assert len(signals) == 12
    assert signals[0] == dates[0] and signals[-1] == pd.Timestamp("2025-11-28")
    with pytest.raises(ValueError):
        holdout_dates(dates[dates.month != 5])
    with pytest.raises(ValueError):
        holdout_dates(dates[:-1])


def test_forecast_keys_and_missing_labels():
    dates = holdout_dates(pd.bdate_range("2024-12-31", "2025-12-31"))
    frame = pd.DataFrame({"trade_date": dates, "symbol": "A", "Base": 1.0, "All": 2.0})
    validate_forecasts(frame, dates)
    with pytest.raises(ValueError):
        validate_forecasts(frame.iloc[1:], dates)
    with pytest.raises(ValueError):
        validate_forecasts(pd.concat([frame, frame]), dates)
    with pytest.raises(ValueError):
        validate_forecasts(frame.assign(future_return=0.1), dates)


def test_monthly_evaluation_attaches_exit_dates_only_after_prediction(
    tmp_path, monkeypatch
):
    """The first forecast is made in December but belongs to the following return year."""
    starts = pd.date_range("2025-01-01", periods=12, freq="BMS")
    ends = pd.date_range("2024-12-31", periods=13, freq="BME")
    sessions = starts.union(ends)
    dates = holdout_dates(sessions)
    symbols = [f"{i:06d}.SZ" for i in range(1, 31)]
    rows = pd.MultiIndex.from_product([sessions, symbols], names=holdout.KEYS).to_frame(
        index=False
    )
    order = rows.groupby("trade_date").cumcount()
    prices = rows.assign(
        open=10 + order / 100,
        adj_open=10 + order / 100,
        close=10.0,
        adj_close=10.0,
        preclose=10.0,
        is_suspended=False,
        is_suspended_known=True,
        in_index=True,
        research_segment=1,
    )
    signals = rows.loc[rows.trade_date.isin(dates)].reset_index(drop=True)
    rank = signals.groupby("trade_date").cumcount()
    scores = signals.assign(eligible=True, **{name: rank for name in FACTORS})
    inputs = signals.assign(**{name: rank for name in holdout.FEATURE_SETS["All"]})
    pred = signals.assign(Base=rank, All=-rank)
    monkeypatch.setattr(
        holdout, "frozen_predictions", lambda *args: (pred, scores, inputs)
    )
    protocol = {"terms": {"top_n": 20, "rebalance_frequency": "M"}, "fees": {}}
    (tmp_path / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    summary = holdout.evaluate(prices, sessions, tmp_path, tmp_path)
    assert summary["months"] == 12
    assert summary["mean_rank_ic"]["All"] == pytest.approx(1.0)
    assert summary["mean_rank_ic"]["Base"] == pytest.approx(-1.0)
    assert set(pd.read_csv(tmp_path / "monthly_metrics.csv").year) == {2025}
    assert list(pd.read_parquet(tmp_path / "predictions.parquet")) == list(pred)
