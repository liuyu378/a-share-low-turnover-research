"""Post-hoc study. Run with a new output directory and successive modes train, replay (provisional), fetch (BaoStock), verified, summary, report. Use only verified/ for results."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import run_04_income as cash
from fetch_ml_income import CACHE, REPORTS, STUDY
from run_liq_2025 import (
    FIRST,
    FROZEN,
    LAST,
    PREV,
    frozen_predictions,
    holdout_dates,
    load_market,
)

from quant_lab.research.overnight_evaluation import (
    evaluate_predictions,
    hac_mean_summary,
)
from quant_lab.research.overnight_ml import KEYS, monthly_panel, yearly_split
from quant_lab.research.overnight_training import (
    BLOCKS,
    EXTRA,
    FEATURE_SETS,
    fit_regressor,
)

MODELS = {k: FEATURE_SETS[k] for k in ["Base", "Liq", "All"]}
MODELS.update(OnlyLiq=BLOCKS["Liq"], OnlyExtra=EXTRA, OnlyP5=["part_5"])
SIZES = [20, 10, 30, 50, 80, 100, 150]
SAVED = REPORTS / "exploratory_liq_2025/20261218T130657732929Z"


def train(root):
    rules = json.loads((FROZEN / "protocol.json").read_text(encoding="utf8"))
    market, dates = load_market(LAST)
    _, scores, inputs = frozen_predictions(
        market, dates, holdout_dates(dates), FROZEN, rules
    )
    old = pd.read_parquet(STUDY / "factors.parquet")
    factors = pd.concat([old[old.trade_date < FIRST], scores], ignore_index=True)
    panel = monthly_panel(factors, market, dates[dates.year >= 2019])
    x = pd.concat(
        [
            pd.read_parquet(STUDY / "features.parquet"),
            inputs[KEYS + FEATURE_SETS["All"]],
        ],
        ignore_index=True,
    )
    work = panel.drop(columns=FEATURE_SETS["Base"]).merge(x, on=KEYS, validate="1:1")
    assert len(work) == len(panel)
    rows = []
    for period, years, source in [
        ("rolling", [2022, 2023, 2024], STUDY),
        ("seen2025", [2025], SAVED),
    ]:
        out = root / period
        out.mkdir()
        reference = pd.read_parquet(source / "predictions.parquet").set_index(KEYS)
        parts = []
        for year in years:
            fold = yearly_split(work, year)
            tr, va, te = fold.train, fold.validation, fold.test
            assert (
                tr.exit.max() < va.trade_date.min()
                and va.exit.max() < te.trade_date.min()
            )
            fit = pd.concat([tr, va], ignore_index=True)
            pred = te[KEYS + ["exit"]].copy()
            for name, cols in MODELS.items():
                model, n = fit_regressor(
                    tr,
                    va,
                    fit,
                    cols,
                    rules["parameters"],
                    rules["patience"],
                    rules["seed"],
                )
                pred[name] = model.predict(te[cols])
                rows.append([year, name, n, len(fit), tr.exit.max(), va.exit.max()])
                model.booster_.save_model(str(out / f"{year}_{name}.txt"))
            parts.append(pred)
            print(year, len(te))
        pred = pd.concat(parts, ignore_index=True)
        assert len(pred) == len(reference)
        for name in ["Base", "All", "Liq"]:
            np.testing.assert_allclose(
                pred[name],
                reference.loc[pd.MultiIndex.from_frame(pred[KEYS]), name],
                atol=1e-10,
            )
        pred.to_parquet(out / "predictions.parquet", index=False)
        evaluate_predictions(pred, panel, out)
        print(pd.read_csv(out / "rank_summary.csv").round(5))
    pd.DataFrame(
        rows, columns=["year", "model", "rounds", "fit_rows", "train_last", "val_last"]
    ).to_csv(root / "training.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "train":
        root.mkdir(parents=True)
        train(root)


def prepare(out):
    start = "2021-12-31" if out.name == "rolling" else "2024-12-31"
    end = "2024-12-31" if out.name == "rolling" else "2025-12-31"
    market, sessions = cash.market_data(start, end)
    events, em = cash.distributions(sessions, CACHE, out, full_precision=True)
    keys = ["symbol", "ex_date"]
    extra = em[
        em.ex_date.isin(sessions[1:]) & em.symbol.isin(market.symbol.unique())
    ].copy()
    extra = extra[
        ~pd.MultiIndex.from_frame(extra[keys]).isin(
            pd.MultiIndex.from_frame(events[keys])
        )
    ].copy()
    extra["pay_date"] = extra.ex_date
    extra["list_date"] = extra.ex_date
    delay = extra.symbol.str.endswith(".SH") & (extra.shares > 0)
    extra.loc[delay, "list_date"] = extra.loc[delay, "ex_date"].map(
        dict(itertools.pairwise(sessions))
    )
    extra = extra.rename(columns={"cash": "dividend", "shares": "bonus"})
    extra.dividend = extra.dividend.round(9)
    extra.to_csv(out / "estimated.csv", index=False)
    events = pd.concat([events, extra[events.columns]], ignore_index=True)
    events.to_csv(out / "ledger_events.csv", index=False)
    em.to_csv(out / "em.csv", index=False)
    return market, sessions


def worker(args):
    root, models = args
    for period in ["rolling", "seen2025"]:
        out = root / period
        scores = pd.read_parquet(out / "predictions.parquet").assign(in_universe=True)
        market, _ = cash.market_data(scores.trade_date.min(), scores.exit.max())
        events = pd.read_csv(
            out / "ledger_events.csv",
            parse_dates=["record_date", "ex_date", "list_date", "pay_date"],
        )
        for size in SIZES:
            for model in models:
                name = f"{model}_{size}"
                if (out / (name + "_net") / "targets.csv").exists():
                    continue
                spec = cash.StrategySpec(
                    {model: 1.0},
                    top_n=size,
                    exit_rank=size * 3 // 2,
                    max_weight=1 / size,
                )
                cash.account(name, "net", scores, market, events, spec=spec, out=out)


if __name__ == "__main__" and sys.argv[2] == "replay":
    from concurrent.futures import ProcessPoolExecutor

    for p in ["rolling", "seen2025"]:
        prepare(root / p)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, [(root, list(MODELS)[i::3]) for i in range(3)]))

if __name__ == "__main__" and sys.argv[2] == "fetch":
    from fetch_04_income import download_terms

    keys = set()
    for file in root.glob("*/*_net/distributions.csv"):
        d = pd.read_csv(file)
        keys.update(zip(d.symbol, d.ex_date.str[:4]))
        d = pd.read_csv(file.parent / "execution_issues.csv").query(
            "side=='CORPORATE_ACTION'"
        )
        keys.update(zip(d.symbol, d.trade_date.str[:4]))
    download_terms(keys, CACHE / "bs")

SUPPLEMENTS = [
    (
        "002508.SZ",
        "2024-01-10",
        0.50,
        "https://static.cninfo.com.cn/finalpage/2024-01-03/1218790856.PDF",
    ),
    (
        "000728.SZ",
        "2025-01-21",
        0.06,
        "https://paper.cnstock.com/html/2025-01/14/content_2017855.htm",
    ),
    (
        "601966.SH",
        "2025-10-23",
        0.11,
        "https://static.cninfo.com.cn/finalpage/2025-10-16/1224713535.PDF",
    ),
]

if __name__ == "__main__" and sys.argv[2] == "verified":
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    final = root / "verified"
    for p in ["rolling", "seen2025"]:
        out = final / p
        out.mkdir(parents=True, exist_ok=True)
        for f in (root / p).glob("*"):
            if f.name in [
                "predictions.parquet",
                "monthly_metrics.csv",
                "rank_summary.csv",
                "annual_metrics.csv",
                "monthly_rank_ic.csv",
                "paired_deltas.csv",
            ]:
                shutil.copyfile(f, out / f.name)
        _, sessions = cash.market_data(
            "2021-12-31" if p == "rolling" else FIRST, FIRST if p == "rolling" else LAST
        )
        events, em = cash.distributions(sessions, CACHE, out, full_precision=True)
        for symbol, date, value, url in SUPPLEMENTS:
            d = pd.Timestamp(date)
            if d in sessions:
                assert not ((events.symbol == symbol) & (events.ex_date == d)).any()
                events.loc[events.index.max() + 1] = {
                    "symbol": symbol,
                    "ex_date": d,
                    "record_date": sessions[sessions.get_loc(d) - 1],
                    "pay_date": d,
                    "list_date": pd.NaT,
                    "dividend": value,
                    "bonus": 0.0,
                }
        events.to_csv(out / "ledger_events.csv", index=False)
        em.to_csv(out / "em.csv", index=False)
        cash.benchmarks(sessions, CACHE, out).to_csv(out / "bench.csv")
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, [(final, list(MODELS)[i::3]) for i in range(3)]))


def summary(out):
    from quant_lab.backtest.audit import audit_ledger

    nav = pd.read_csv(out / "bench.csv", index_col=0, parse_dates=True)
    em = pd.read_csv(out / "em.csv", parse_dates=["record_date", "ex_date"])
    monthly = pd.read_csv(out / "monthly_metrics.csv")
    tests = []
    for metric in ["rank_ic", "top_excess", "neutral_excess"]:
        v = monthly.pivot(index="trade_date", columns="model", values=metric)
        for a, b in [
            ("All", "OnlyExtra"),
            ("Liq", "OnlyLiq"),
            ("Base", "OnlyP5"),
            ("All", "Base"),
        ]:
            tests.append(
                dict(metric=metric, a=a, b=b, **hac_mean_summary(v[a] - v[b], lags=3))
            )
    pd.DataFrame(tests).to_csv(out / "paired_ablation.csv", index=False)
    old = pd.read_csv(
        (PREV.parent / "rolling" if out.name == "rolling" else SAVED) / "daily_nav.csv",
        index_col=0,
        parse_dates=True,
    )
    stats = []
    for name in MODELS:
        for n in SIZES:
            key = f"{name}_{n}_net"
            path = out / key

            def read(table, dates=("trade_date",), path=path):
                return pd.read_csv(path / (table + ".csv"), parse_dates=list(dates))

            eq = read("equity")
            tr = read("trades")
            pos = read("positions")
            flows = read("distributions", ["ex_date", "pay_date", "record_date"])
            audit = audit_ledger(eq, tr, pos, 1e6, distributions=flows)
            assert (
                audit["passed"]
                and eq.cash.min() >= -1e-6
                and eq.receivable.min() >= -1e-6
            ), key
            assert pd.DatetimeIndex(eq.trade_date).equals(nav.index)
            exp = pos.merge(
                em, left_on=["symbol", "trade_date"], right_on=["symbol", "record_date"]
            )
            check = exp.merge(flows, on=["symbol", "ex_date"], validate="1:1")
            assert len(exp) == len(check), (
                key,
                exp[~exp.symbol.isin(check.symbol)].symbol.unique(),
            )
            np.testing.assert_allclose(
                check.cash_delta, check.cash * check.prior_shares, atol=0.0051, rtol=0
            )
            np.testing.assert_allclose(
                check.share_delta,
                check.shares_y * check.prior_shares,
                atol=0.5001,
                rtol=0,
            )
            issues = read("execution_issues")
            actions = issues.query("side=='CORPORATE_ACTION'")
            assert not issues.side.eq("VALUATION").any()
            assert set(
                zip(
                    actions.symbol,
                    pd.to_datetime(actions.trade_date).dt.strftime("%Y-%m-%d"),
                )
            ) <= {
                ("002948.SZ", "2022-01-13"),
                ("000970.SZ", "2022-02-24"),
                ("601016.SH", "2022-11-28"),
            }, actions
            (path / "audit.json").write_text(
                json.dumps(audit, indent=2, default=str), encoding="utf8"
            )
            nav[key] = eq.equity.to_numpy() / 1e6
            if n == 20 and name in ["Base", "All", "Liq"]:
                np.testing.assert_allclose(
                    nav[key], old[name + "_net"], atol=1e-10, rtol=1e-10
                )
            active = nav[key].pct_change() - nav.H00905.pct_change()
            m = cash.performance_metrics(eq[["trade_date", "equity"]])
            years = (len(nav) - 1) / 252 if out.name == "rolling" else 1
            ret = nav[key].iloc[-1] ** (1 / years) - 1
            bench = nav.H00905.iloc[-1] ** (1 / years) - 1
            slip = np.where(tr.side.eq("BUY"), 1.0005, 0.9995)
            cost = tr.fee + tr.tax + tr.gross / slip * 0.0005
            daily = (
                tr.assign(cost=cost)
                .groupby("trade_date")[["gross", "cost"]]
                .sum()
                .div(
                    eq.set_index("trade_date")
                    .equity.shift()
                    .reindex(tr.trade_date.unique()),
                    axis=0,
                )
            )
            stats.append(
                dict(
                    model=name,
                    n=n,
                    ret=ret,
                    benchmark=bench,
                    gap=ret - bench,
                    ir=active.mean() / active.std() * np.sqrt(252),
                    turnover=daily.gross.sum() / 2 / years,
                    cost=daily.cost.sum() / years,
                    invested=(eq.market_value / eq.equity).iloc[1:].mean(),
                    avg_names=len(pos) / (len(eq) - 1),
                    rights=len(actions),
                    **m,
                )
            )
    df = pd.DataFrame(stats)
    df.to_csv(out / "summary.csv", index=False)
    nav.to_csv(out / "daily_nav.csv")
    (nav.pct_change() + 1).groupby(nav.index.year).prod().sub(1).iloc[1:].T.to_csv(
        out / "annual.csv"
    )
    print(df.pivot(index="n", columns="model", values="ret").mul(100).round(2))


if __name__ == "__main__" and sys.argv[2] == "summary":
    for p in ["rolling", "seen2025"]:
        summary(root / "verified" / p)


def report(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), layout="constrained")
    for ax, p, title in zip(
        axes, ["rolling", "seen2025"], ["2022—2024 年化收益", "2025 全年收益（已观察）"]
    ):
        out = folder / p
        nav = pd.read_csv(out / "daily_nav.csv", index_col=0, parse_dates=True)
        monthly = nav.groupby(nav.index.to_period("M")).last().pct_change().dropna()
        pairs = []
        for a, b in [("All", "OnlyExtra"), ("Liq", "OnlyLiq"), ("Base", "OnlyP5")]:
            for n in SIZES:
                diff = monthly[f"{a}_{n}_net"] - monthly[f"{b}_{n}_net"]
                pairs.append(
                    dict(
                        a=a,
                        b=b,
                        n=n,
                        wins=(diff > 0).sum(),
                        **hac_mean_summary(diff, lags=3),
                    )
                )
        pd.DataFrame(pairs).to_csv(out / "account_pairs.csv", index=False)
        d = pd.read_csv(out / "summary.csv")
        tab = d.pivot(index="model", columns="n", values="ret").loc[list(MODELS)] * 100
        gap = tab - d.benchmark.iloc[0] * 100
        ax.imshow(gap, cmap="RdBu", vmin=-32, vmax=32, aspect="auto")
        for i, row in enumerate(tab.values):
            for j, x in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{x:.2f}%",
                    ha="center",
                    va="center",
                    color="white" if abs(gap.iloc[i, j]) > 17 else "#152037",
                )
        ax.set_xticks(range(len(tab.columns)), [f"{n} 只" for n in tab.columns])
        ax.set_yticks(range(len(tab)), tab.index)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.set_title(
            f"{title}    |    中证500全收益 {d.benchmark.iloc[0]:.2%}",
            loc="left",
            pad=10,
        )
    fig.suptitle("含成本组合收益    ·    蓝色跑赢指数，红色跑输指数", fontsize=15)
    fig.savefig(folder / "returns.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__" and sys.argv[2] == "report":
    report(root / "verified")
