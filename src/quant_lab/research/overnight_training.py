"""Walk-forward regressors and month-grouped ranking for the overnight study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.evaluation.diagnostics import information_coefficient
from quant_lab.models.lightgbm_model import (
    fit_lightgbm_model,
    make_lightgbm_model,
    save_lightgbm_model,
)
from quant_lab.models.overnight_ranking import ranking_data
from quant_lab.models.ridge import RidgeRegressor
from quant_lab.research.overnight_features import BLOCKS, EXTRA, extra_features
from quant_lab.research.overnight_ml import FEATURES, KEYS, yearly_split

FEATURE_SETS = {
    "Base": FEATURES,
    **{name: FEATURES + cols for name, cols in BLOCKS.items()},
    "All": FEATURES + EXTRA,
}


def add_features(panel, market):
    dates = pd.DatetimeIndex(panel.trade_date.unique())
    extra = extra_features(market, dates)
    work = panel.merge(extra, on=KEYS, how="left", validate="one_to_one")
    cross = work.groupby("trade_date")[EXTRA]
    work[EXTRA] = (work[EXTRA] - cross.transform("mean")) / cross.transform(
        "std", ddof=0
    ).replace(0, np.nan)
    return work


def fit_ridge(fold, fit, alphas, year, path):
    trials = []
    for alpha in alphas:
        model = RidgeRegressor(alpha=alpha).fit(fold.train[FEATURES], fold.train.label)
        valid = fold.validation.assign(score=model.predict(fold.validation[FEATURES]))
        ic = information_coefficient(valid, "score", "future_return").mean()
        trials.append({"year": year, "alpha": alpha, "validation_ic": ic})
    valid_trials = [row for row in trials if np.isfinite(row["validation_ic"])]
    selected = max(valid_trials, key=lambda row: (row["validation_ic"], -row["alpha"]))
    model = RidgeRegressor(alpha=selected["alpha"]).fit(fit[FEATURES], fit.label)
    state = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in vars(model).items()
    }
    path.write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")
    return model, trials


def fit_ranker(fold, fit, params, patience, seed):
    import lightgbm as lgb

    def dataset(frame, reference=None):
        x, y, sizes = ranking_data(frame)
        return lgb.Dataset(x, label=y, group=sizes, reference=reference)

    settings = dict(
        params,
        objective="lambdarank",
        metric="ndcg",
        eval_at=[20],
        label_gain=list(range(10)),
        lambdarank_truncation_level=23,
        seed=seed,
    )
    limit = settings.pop("n_estimators")
    train = dataset(fold.train)
    valid = dataset(fold.validation, reference=train)
    early = lgb.train(
        settings,
        train,
        num_boost_round=limit,
        valid_sets=[valid],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(0)],
    )
    rounds = early.best_iteration
    if rounds < 1:
        raise ValueError("No valid LambdaRank iteration")
    model = lgb.train(settings, dataset(fit), num_boost_round=rounds)
    return model, early.best_score["validation"]["ndcg@20"]


def fit_regressor(train, val, fit, cols, params, patience, seed):
    """Select the tree count on past validation data, then refit once."""
    early = fit_lightgbm_model(
        train[cols], train.label, val[cols], val.label,
        random_state=seed, early_stopping_rounds=patience, **params,
    )
    rounds = int(early.best_iteration_)
    if rounds < 1:
        raise ValueError("No valid LightGBM iteration")
    tree = make_lightgbm_model(random_state=seed, **{**params, "n_estimators": rounds})
    tree.fit(fit[cols], fit.label)
    return tree, rounds


def rolling_predictions(panel, years, config, seed, output: Path):
    import lightgbm as lgb

    models = output / "models"
    models.mkdir()
    params = dict(config["lightgbm"], n_jobs=2, deterministic=True)
    patience = params.pop("early_stopping_rounds")
    results, trials, boundaries, gains = [], [], [], []
    for year in years:
        fold = yearly_split(panel, year)
        train, val, test = fold.train, fold.validation, fold.test
        if not (
            train.exit.max() < val.trade_date.min()
            and val.exit.max() < test.trade_date.min()
        ):
            raise ValueError("Training or validation labels cross a signal boundary")
        if test.trade_date.nunique() != 12:
            raise ValueError(f"Incomplete prediction year: {year}")
        fit = pd.concat([train, val], ignore_index=True)
        scores = test[KEYS + ["exit", "OLD", "NEW"]].copy()
        ridge, choices = fit_ridge(
            fold, fit, config["ridge"]["alphas"], year, models / f"{year}_Ridge.json"
        )
        scores["Ridge"] = ridge.predict(test[FEATURES])
        trials.extend(choices)
        info = {
            "year": year,
            "train_last_label": train.exit.max(),
            "validation_first": val.trade_date.min(),
            "validation_last_label": val.exit.max(),
            "test_first": test.trade_date.min(),
            "test_last_label": test.exit.max(),
            "ridge_alpha": ridge.alpha,
        }
        for name, cols in FEATURE_SETS.items():
            tree, rounds = fit_regressor(train, val, fit, cols, params, patience, seed)
            scores[name] = tree.predict(test[cols])
            info[name + "_rounds"] = rounds
            gain = tree.booster_.feature_importance(importance_type="gain")
            gains.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "model": name,
                        "feature": cols,
                        "gain_share": gain / gain.sum() if gain.sum() else np.nan,
                    }
                )
            )
            save_lightgbm_model(tree, models / f"{year}_{name}.txt")
        ranker, info["validation_ndcg"] = fit_ranker(fold, fit, params, patience, seed)
        info["LambdaRank_rounds"] = ranker.current_iteration()
        scores["LambdaRank"] = ranker.predict(test[FEATURES], num_threads=2)
        (models / f"{year}_LambdaRank.txt").write_text(
            ranker.model_to_string(), encoding="utf-8"
        )
        # Check serialized models before exposing any predictions.
        for name, cols in {**FEATURE_SETS, "LambdaRank": FEATURES}.items():
            text = (models / f"{year}_{name}.txt").read_text(encoding="utf-8")
            loaded = lgb.Booster(model_str=text)
            np.testing.assert_allclose(
                loaded.predict(test[cols], num_threads=2), scores[name], atol=1e-10
            )
        boundaries.append(info)
        results.append(scores)
        print(f"Walk-forward: {year} ({len(scores)} stock-months)", flush=True)

    predictions = (
        pd.concat(results, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    )
    if predictions.duplicated(KEYS).any() or not np.isfinite(
        predictions.drop(columns=KEYS + ["exit"])
    ).all(axis=None):
        raise ValueError("Invalid predictions")
    pd.DataFrame(boundaries).to_csv(output / "folds.csv", index=False)
    pd.DataFrame(trials).to_csv(output / "ridge_validation.csv", index=False)
    pd.concat(gains, ignore_index=True).to_csv(output / "importance.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    return predictions
