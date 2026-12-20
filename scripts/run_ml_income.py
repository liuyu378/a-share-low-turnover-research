"""Replay saved model scores without touching training, labels or frozen artifacts."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import run_04_income as cash
from fetch_ml_income import CACHE, HOLDOUT, REPORTS, ROOT, STUDY

OUT = (
    REPORTS
    / "overnight_ml_cash"
    / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
)
WALK = ["OLD", "NEW", "Ridge", "LambdaRank", "Base", "Vol", "Liq", "PV", "All"]
TEST = ["Base", "All"]


def run(source, names, start, end, output):
    output.mkdir()
    pred = source / "predictions.parquet"
    scores = pd.read_parquet(pred, columns=["trade_date", "symbol", *names]).assign(
        in_universe=True
    )
    assert scores.trade_date.min() == pd.Timestamp(start)
    assert not scores.duplicated(["trade_date", "symbol"]).any()
    market, sessions = cash.market_data(start, end)
    before = pd.read_csv(
        source / "accounts/daily_nav.csv", index_col=0, parse_dates=True
    )
    assert before.index.equals(sessions)
    dates = sessions.to_series().groupby(sessions.to_period("M")).max().iloc[:-1]
    assert pd.DatetimeIndex(sorted(scores.trade_date.unique())).equals(
        pd.DatetimeIndex(dates)
    )
    events, em = cash.distributions(sessions, CACHE, output, full_precision=True)
    nav = cash.benchmarks(sessions, CACHE, output)
    metadata = json.loads((STUDY / "manifest.json").read_text(encoding="utf8"))
    assert cash.BacktestConfig(**metadata["costs"]) == cash.BacktestConfig(**cash.META["fees"]["net"])
    keys = []
    for mode in ["net", "zero"]:
        for name in names:
            spec = cash.StrategySpec({name: 1.0}, **metadata["portfolio"])
            cash.account(name, mode, scores, market, events, spec=spec, out=output)
            keys.append(f"{name}_{mode}")
    metrics, _ = cash.compare_accounts(sessions, em, nav, keys, CACHE, output)
    annualized = source == STUDY
    multiplier = 252 / (len(sessions) - 1) if annualized else 1.0
    table = metrics.copy()
    table["return"] = table.annual_return if annualized else table.total_return
    table["gap_vs_H00905"] = table["return"] - table.at["H00905", "return"]
    table["gap_vs_510500"] = table["return"] - table.at["510500", "return"]
    for name in names:
        for mode in ["net", "zero"]:
            key = f"{name}_{mode}"
            old = (
                name
                + ("_adjusted" if name + "_adjusted" in before else "_raw")
                + ("_zero" if mode == "zero" else "")
            )
            table.loc[key, "old_account"] = old
            table.loc[key, "previous_return"] = (
                before[old].iloc[-1] / before[old].iloc[0]
            ) ** multiplier - 1
            # Before any distribution the first rebalance must reproduce the original fills.
            prev = pd.read_parquet(source / "accounts" / old / "trades.parquet")
            current = pd.read_csv(
                output / key / "trades.csv", parse_dates=["trade_date"]
            )
            cols = ["symbol", "side", "shares", "price"]
            pd.testing.assert_frame_equal(
                prev.loc[prev.trade_date.eq(sessions[1]), cols].reset_index(drop=True),
                current.loc[current.trade_date.eq(sessions[1]), cols].reset_index(
                    drop=True
                ),
                check_dtype=False,
            )
            assert current.signal_date.nunique() == len(dates)
            table.loc[key, "trade_count"] = len(current)
    table.to_csv(output / "comparison.csv")
    print(
        table[
            [
                "return",
                "gap_vs_H00905",
                "gap_vs_510500",
                "max_drawdown",
                "dividends",
                "previous_return",
            ]
        ].round(5)
    )
    return nav


def main():
    OUT.mkdir(parents=True)
    print(OUT, flush=True)
    files = [
        STUDY / "predictions.parquet",
        HOLDOUT / "predictions.parquet",
        CACHE / "H00905.json",
        CACHE / "510500.json",
        ROOT / "data/processed/baostock_zz500_daily.parquet",
        Path(__file__).resolve(),
        Path(cash.__file__),
        ROOT / "src/quant_lab/backtest/engine.py",
        ROOT / "src/quant_lab/backtest/distributions.py",
    ]
    assert cash.digest(files[4]) == cash.META["market_sha256"]
    hashes = {str(p.relative_to(ROOT)): cash.digest(p) for p in files}
    walk = run(STUDY, WALK, "2021-12-31", "2024-12-31", OUT / "rolling")
    test = run(HOLDOUT, TEST, "2024-12-31", "2025-12-31", OUT / "holdout")
    plot(walk, test)
    for p in files[:2]:
        assert cash.digest(p) == hashes[str(p.relative_to(ROOT))]
    manifest = {
        "hashes": hashes,
        "fees": cash.META["fees"],
        "rolling": "2022-24 annualized 252 days",
        "holdout": "2025 calendar return, independent start, frozen scores",
        "benchmark": "H00905 total return; 510500 bought first open +5bp, commission 3bp minimum 5, 100 units; 2022 split, 2024/2025 payouts reinvest next open",
        "income": "Gross cash paid at close, available next rebalance. Bonus shares rounded. No rights subscriptions.",
        "sources": "CSI, Sina 510500, SSE ETF notices, Eastmoney and BaoStock dividends",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def plot(walk, test):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, frame, title in zip(
        axes, [walk, test], ["Rolling tests  |  2022 - 2024", "Frozen models  |  2025"]
    ):
        for key, color in [
            ("Base_net", "#c75c2e"),
            ("All_net", "#008675"),
            ("H00905", "#213150"),
            ("510500", "#9583d9"),
        ]:
            ax.plot(
                frame[key],
                color=color,
                ls="--" if key == "510500" else "-",
                lw=1.65,
                label=key.replace("_net", ""),
            )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.legend(ncol=2, frameon=False, loc="upper left")
    axes[0].set_ylabel("Net wealth (each period starts at 1)")
    fig.savefig(OUT / "wealth.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
