"""The 2025 holdout. Fit on realized pre-2025 labels, score before joining outcomes."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from quant_lab.backtest.engine import BacktestConfig
from quant_lab.factors.overnight import build_month_end, overnight_pairs
from quant_lab.models.lightgbm_model import save_lightgbm_model
from quant_lab.research.overnight_evaluation import evaluate_predictions
from quant_lab.research.overnight_features import EXTRA
from quant_lab.research.overnight_ml import (
    KEYS,
    monthly_panel,
    signal_inputs,
    training_windows,
)
from quant_lab.research.overnight_portfolio import run_accounts
from quant_lab.research.overnight_training import (
    FEATURE_SETS,
    add_features,
    fit_regressor,
)
from quant_lab.research.service import file_digest
from quant_lab.utils.config import load_config

FIRST = pd.Timestamp("2024-12-31")
LAST = pd.Timestamp("2025-12-31")
MODELS = ["Base", "All"]


def holdout_dates(sessions):
    dates = sessions[(sessions >= FIRST) & (sessions <= LAST)]
    months = dates.to_series().groupby(dates.to_period("M")).max()
    if (
        not dates.is_unique
        or not dates.is_monotonic_increasing
        or not months.index.equals(pd.period_range(FIRST, LAST, freq="M"))
        or months.iloc[0] != FIRST
        or months.iloc[-1] != LAST
    ):
        raise ValueError(
            "Expected a complete calendar from December 2024 through December 2025"
        )
    return pd.DatetimeIndex(months.iloc[:-1])


def validate_forecasts(pred, dates):
    if list(pred) != KEYS + MODELS or pred.duplicated(KEYS).any():
        raise ValueError("Expected unique signal keys and only the two frozen scores")
    if not pd.DatetimeIndex(pred.trade_date.unique()).equals(dates) or not np.isfinite(
        pred[MODELS]
    ).all(axis=None):
        raise ValueError("Missing or invalid forecasts")


def freeze(root, market, sessions, output):
    if market.trade_date.max() != FIRST or sessions[-1] != FIRST:
        raise ValueError(
            "Freeze only accepts history ending at the first forecast close"
        )
    config = load_config(root / "configs/research.yaml")
    model = load_config(root / "configs/ml_research.yaml")["models"]
    params = dict(model["lightgbm"], n_jobs=2, deterministic=True)
    patience = params.pop("early_stopping_rounds")
    seed = config["project"]["random_seed"]
    fees = BacktestConfig(**config["backtest"])
    terms = {**config["portfolio"], "rebalance_frequency": "M"}
    if terms != {
        "top_n": 20,
        "exit_rank": 30,
        "max_weight": 0.05,
        "rebalance_frequency": "M",
    }:
        raise ValueError("Restore the predeclared 20/30 monthly strategy")
    dates = sessions[sessions.year >= 2019].to_series()
    ends = pd.DatetimeIndex(dates.groupby(dates.dt.to_period("M")).max())
    if len(ends) != 72:
        raise ValueError("Incomplete research history")
    pairs = overnight_pairs(market, sessions)
    scores = pd.concat(
        [build_month_end(pairs, date) for date in ends], ignore_index=True
    )
    del pairs
    panel = monthly_panel(scores, market, sessions[sessions >= ends[0]])
    inputs = add_features(signal_inputs(scores), market)
    work = panel.merge(inputs[KEYS + EXTRA], on=KEYS, validate="one_to_one")
    train, val = training_windows(work, 2025, FIRST)
    if not (train.exit.max() < val.trade_date.min() and val.exit.max() < FIRST):
        raise ValueError("Label boundary violation")
    fit = pd.concat([train, val], ignore_index=True)
    initial = inputs.loc[inputs.trade_date.eq(FIRST)]
    preview = initial[KEYS].copy()
    rules = {
        "test_year": 2025,
        "first_signal": str(FIRST.date()),
        "last_mark": str(LAST.date()),
        "primary": "All",
        "control": "Base",
        "pool": "000905.SH",
        "primary_checks": [
            "monthly RankIC All minus Base",
            "adjusted net calendar return All minus daily adjusted EW",
        ],
        "secondary_checks": [
            "Top20 excess vs eligible",
            "NDCG@20",
            "turnover",
            "drawdown",
            "raw and zero-cost controls",
        ],
        "training": "expanding, strictly purge before validation and first forecast, then refit",
        "target": "next-month adjusted first open to final close, centered cross-sectional percentile",
        "train_months": train.trade_date.nunique(),
        "validation_months": val.trade_date.nunique(),
        "train_last_label": str(train.exit.max().date()),
        "validation_first_signal": str(val.trade_date.min().date()),
        "validation_last_label": str(val.exit.max().date()),
        "fit_rows": len(fit),
        "fees": asdict(fees),
        "terms": terms,
        "parameters": params,
        "patience": patience,
        "seed": seed,
        "models": {},
    }
    for name in MODELS:
        features = FEATURE_SETS[name]
        tree, rounds = fit_regressor(train, val, fit, features, params, patience, seed)
        path = output / f"{name}.txt"
        save_lightgbm_model(tree, path)
        preview[name] = tree.predict(initial[features])
        rules["models"][name] = {
            "features": features,
            "rounds": rounds,
            "sha256": file_digest(path),
        }
    preview.to_parquet(output / "first_signal.parquet", index=False)
    rules["first_signal_sha256"] = file_digest(output / "first_signal.parquet")
    return rules


def frozen_predictions(market, sessions, dates, frozen, rules):
    import lightgbm as lgb

    # Do not pass the final December prices into feature construction.
    history = market.loc[market.trade_date.le(dates[-1])]
    pairs = overnight_pairs(history, sessions[sessions <= dates[-1]])
    scores = pd.concat(
        [build_month_end(pairs, date) for date in dates], ignore_index=True
    )
    del pairs
    inputs = add_features(signal_inputs(scores), history)
    predictions = inputs[KEYS].copy()
    for name in MODELS:
        meta = rules["models"][name]
        model_path = frozen / f"{name}.txt"
        if file_digest(model_path) != meta["sha256"]:
            raise ValueError("Frozen model checksum mismatch")
        tree = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
        if tree.feature_name() != meta["features"]:
            raise ValueError("Frozen feature order mismatch")
        predictions[name] = tree.predict(inputs[meta["features"]], num_threads=2)
    validate_forecasts(predictions, dates)
    path = frozen / "first_signal.parquet"
    if file_digest(path) != rules["first_signal_sha256"]:
        raise ValueError("First forecast checksum mismatch")
    pd.testing.assert_frame_equal(
        predictions.loc[predictions.trade_date.eq(FIRST)].reset_index(drop=True),
        pd.read_parquet(path).reset_index(drop=True),
        rtol=1e-10,
        atol=1e-12,
    )
    return predictions, scores, inputs


def evaluate(market, sessions, frozen, output):
    rules = json.loads((frozen / "protocol.json").read_text(encoding="utf-8"))
    dates = holdout_dates(sessions)
    pred, scores, inputs = frozen_predictions(market, sessions, dates, frozen, rules)
    pred.to_parquet(output / "predictions.parquet", index=False)
    inputs[KEYS + FEATURE_SETS["All"]].to_parquet(
        output / "features.parquet", index=False
    )
    test = market.loc[market.trade_date.between(FIRST, LAST)]
    calendar = sessions[(sessions >= FIRST) & (sessions <= LAST)]
    panel = monthly_panel(scores, test, calendar)
    pd.testing.assert_frame_equal(panel[KEYS], pred[KEYS])
    if (
        not panel.exit.dt.year.eq(2025).all()
        or not panel.entry.gt(panel.trade_date).all()
    ):
        raise ValueError("Unexpected holdout label dates")
    scored = pred.merge(panel[KEYS + ["exit"]], on=KEYS, validate="one_to_one")
    evaluation = evaluate_predictions(scored, panel, output)
    if evaluation.groupby("trade_date").future_return.count().lt(10).any():
        raise ValueError("Insufficient valid labels")
    nav, _, audits = run_accounts(
        pred,
        test,
        MODELS,
        rules["terms"],
        BacktestConfig(**rules["fees"]),
        output / "accounts",
        ml=True,
    )
    if not nav.index.equals(calendar):
        raise ValueError("Ledger does not cover the holdout calendar")
    for account in audits:
        targets = pd.read_parquet(output / "accounts" / account / "targets.parquet")
        counts = targets.groupby("trade_date").size()
        if (
            not counts.index.equals(dates)
            or not counts.eq(rules["terms"]["top_n"]).all()
        ):
            raise ValueError(f"Invalid holdout targets: {account}")
    monthly = (1 + nav.pct_change(fill_method=None).iloc[1:]).groupby(
        calendar[1:].to_period("M")
    ).prod() - 1
    monthly.to_csv(output / "monthly_returns.csv")
    np.testing.assert_allclose((1 + monthly).prod(), nav.iloc[-1], atol=1e-10)
    rank = pd.read_csv(output / "monthly_rank_ic.csv", index_col=0)
    if rank.shape != (12, 2) or not np.isfinite(rank).all(axis=None):
        raise ValueError("Incomplete holdout IC series")
    coverage = evaluation.groupby("trade_date").future_return.agg(["size", "count"])
    coverage["entry"] = panel.groupby("trade_date").entry.first()
    coverage["exit"] = panel.groupby("trade_date").exit.first()
    coverage.to_csv(output / "coverage.csv")
    returns = nav.iloc[-1] - 1
    return {
        "audits": audits,
        "months": len(monthly),
        "trading_days": len(calendar) - 1,
        "predictions": len(pred),
        "labels": int(coverage["count"].sum()),
        "mean_rank_ic": rank.mean().to_dict(),
        "calendar_return": returns.to_dict(),
        "rank_ic_delta": float((rank.All - rank.Base).mean()),
        "net_vs_ew": float(returns.All_adjusted - returns.EW_adjusted),
        "net_vs_base": float(returns.All_adjusted - returns.Base_adjusted),
        "months_above_ew": int((monthly.All_adjusted > monthly.EW_adjusted).sum()),
        "limitations": "12 months; weekly constituent snapshots; reference-price reinvestment approximates corporate actions.",
    }
