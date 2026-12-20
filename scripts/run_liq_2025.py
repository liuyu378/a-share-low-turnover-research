"""Exploratory 2025 Liq replay. Keep the original two-model holdout intact.

Start with fetch_ml_income.py inputs. If the event audit writes missing.csv,
pass those (symbol, year) pairs to download_terms with CACHE / 'bs' and rerun.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import run_04_income as cash
from fetch_ml_income import CACHE, HOLDOUT, REPORTS
from run_overnight import PRICES, RAW, load_market

from quant_lab.research.overnight_evaluation import evaluate_predictions
from quant_lab.research.overnight_holdout import (
    FIRST,
    LAST,
    frozen_predictions,
    holdout_dates,
)
from quant_lab.research.overnight_ml import (
    KEYS,
    monthly_panel,
    signal_inputs,
    training_windows,
)
from quant_lab.research.overnight_training import (
    FEATURE_SETS,
    add_features,
    fit_regressor,
)

FROZEN = HOLDOUT.parent / "frozen"
PREV = REPORTS / "overnight_ml_cash/20261218T125323910972Z/holdout"
OUT = (
    REPORTS
    / "exploratory_liq_2025"
    / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
)


def train(rules):
    market, dates = load_market(FIRST)
    ds = dates[dates.year >= 2019].to_series()
    ends = ds.groupby(ds.dt.to_period("M")).max()
    from quant_lab.factors.overnight import build_month_end, overnight_pairs

    pairs = overnight_pairs(market, dates)
    scores = pd.concat([build_month_end(pairs, d) for d in ends], ignore_index=True)
    del pairs
    cols = FEATURE_SETS["Liq"]
    panel = monthly_panel(scores, market, dates[dates >= ends.iloc[0]])
    inputs = add_features(signal_inputs(scores), market)
    work = panel.merge(
        inputs[KEYS + [x for x in cols if x not in panel]], on=KEYS, validate="1:1"
    )
    tr, va = training_windows(work, 2025, FIRST)
    assert (
        tr.exit.max() == pd.Timestamp(rules["train_last_label"]) < va.trade_date.min()
    )
    assert va.exit.max() == pd.Timestamp(rules["validation_last_label"]) < FIRST
    fit = pd.concat([tr, va], ignore_index=True)
    assert len(fit) == rules["fit_rows"]
    tree, rounds = fit_regressor(
        tr, va, fit, cols, rules["parameters"], rules["patience"], rules["seed"]
    )
    (OUT / "Liq.txt").write_text(tree.booster_.model_to_string(), encoding="utf8")
    print("fit", len(fit), cols, rounds, flush=True)
    return tree, rounds, tree.predict(inputs.loc[inputs.trade_date.eq(FIRST), cols])


def replay(pred, rules):
    market, sessions = cash.market_data(FIRST, LAST)
    events, em = cash.distributions(sessions, CACHE, OUT, full_precision=True)
    nav = cash.benchmarks(sessions, CACHE, OUT)
    names = []
    for model in ["Liq", "Base", "All"]:
        for mode in ["net", "zero"]:
            spec = cash.StrategySpec({model: 1.0}, **rules["terms"])
            cash.account(
                model,
                mode,
                pred.assign(in_universe=True),
                market,
                events,
                spec=spec,
                out=OUT,
            )
            names.append(f"{model}_{mode}")
    missing = set()
    for name in names:
        path = OUT / name
        pos = pd.read_csv(path / "positions.csv", parse_dates=["trade_date"])
        dist = pd.read_csv(path / "distributions.csv", parse_dates=["ex_date"])
        exp = pos.merge(
            em, left_on=["symbol", "trade_date"], right_on=["symbol", "record_date"]
        )
        missing.update(
            set(zip(exp.symbol, exp.ex_date)) - set(zip(dist.symbol, dist.ex_date))
        )
        issues = pd.read_csv(
            path / "execution_issues.csv", parse_dates=["trade_date"]
        ).query("side=='CORPORATE_ACTION'")
        missing.update(zip(issues.symbol, issues.trade_date))
    if missing:
        pd.DataFrame(
            sorted({(s, d.year) for s, d in missing}), columns=["symbol", "year"]
        ).to_csv(OUT / "missing.csv", index=False)
        raise ValueError(f"Check entitlements {sorted(missing)}")
    metrics, _ = cash.compare_accounts(sessions, em, nav, names, CACHE, OUT)
    prev = pd.read_csv(PREV / "daily_nav.csv", index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(prev, nav[prev.columns], rtol=1e-10, atol=1e-12)
    months = nav.groupby(nav.index.to_period("M")).last().pct_change().dropna()
    months.to_csv(OUT / "monthly.csv")
    metrics["vs_etf"] = metrics.total_return - metrics.at["510500", "total_return"]
    metrics["vs_tri"] = metrics.total_return - metrics.at["H00905", "total_return"]
    metrics["wins_vs_etf"] = months.gt(months["510500"], axis=0).sum()
    metrics.to_csv(OUT / "comparison.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for key, color in [
        ("Base_net", "#346394"),
        ("Liq_net", "#00846a"),
        ("All_net", "#bf672a"),
        ("510500", "#55535c"),
    ]:
        ax.plot(
            nav[key] - 1,
            color=color,
            lw=2.4 if key == "Liq_net" else 1.5,
            ls="--" if key == "510500" else "-",
            label=key.split("_")[0],
        )
    ax.axhline(0, lw=0.7, color="#878787")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)
    ax.set_title("2025   /   Cumulative return after costs", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, frameon=False, loc="upper left")
    fig.savefig(OUT / "returns.png", dpi=135)
    plt.close(fig)
    print(
        metrics[
            [
                "total_return",
                "vs_etf",
                "max_drawdown",
                "sharpe",
                "dividends",
                "wins_vs_etf",
            ]
        ].round(5)
    )


def main():
    OUT.mkdir(parents=True)
    print(OUT, flush=True)
    protocol = FROZEN / "protocol.json"
    rules = json.loads(protocol.read_text(encoding="utf8"))
    assert cash.digest(protocol) == (FROZEN / "protocol.sha256").read_text().strip()
    assert cash.digest(PRICES) == rules["inputs"]["market"]
    assert cash.digest(RAW / "trade_calendar.parquet") == rules["inputs"]["calendar"]
    assert cash.BacktestConfig(**rules["fees"]) == cash.BacktestConfig(
        **cash.META["fees"]["net"]
    )
    tree, rounds, preview = train(rules)
    market, dates = load_market(LAST)
    pred, scores, inputs = frozen_predictions(
        market, dates, holdout_dates(dates), FROZEN, rules
    )
    pd.testing.assert_frame_equal(
        pred, pd.read_parquet(HOLDOUT / "predictions.parquet")
    )
    pred["Liq"] = tree.predict(inputs[FEATURE_SETS["Liq"]])
    np.testing.assert_allclose(pred.loc[pred.trade_date.eq(FIRST), "Liq"], preview)
    assert np.isfinite(pred.Liq).all()
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    panel = monthly_panel(
        scores, market.loc[market.trade_date.ge(FIRST)], dates[dates >= FIRST]
    )
    evaluate_predictions(
        pred.merge(panel[KEYS + ["exit"]], on=KEYS, validate="1:1"), panel, OUT
    )
    del market
    print(pd.read_csv(OUT / "rank_summary.csv").round(5), flush=True)
    replay(pred, rules)
    meta = {
        "exploratory": True,
        "protocol": cash.digest(protocol),
        "fitted_rows": rules["fit_rows"],
        "features": FEATURE_SETS["Liq"],
        "iterations": rounds,
        "last_label": rules["validation_last_label"],
        "controls": PREV.parent.name,
        "sha256": {
            p.name: cash.digest(p)
            for p in [
                Path(__file__),
                OUT / "Liq.txt",
                OUT / "predictions.parquet",
                OUT / "events.csv",
                CACHE / "510500.json",
                CACHE / "H00905.json",
            ]
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
