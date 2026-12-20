"""Simple and same-input linear controls. Run prepare, replay, optionally fetch and verified, then report."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml
from run_ablation_sizes import (
    FEATURE_SETS,
    FIRST,
    FROZEN,
    KEYS,
    LAST,
    REPORTS,
    STUDY,
    frozen_predictions,
    hac_mean_summary,
    holdout_dates,
    load_market,
    monthly_panel,
    yearly_split,
)
from study_neutral import OUT as PREV
from study_neutral import PERIODS, ROOT, SRC, cash, nav

from quant_lab.backtest.audit import audit_ledger
from quant_lab.research.overnight_training import (
    RidgeRegressor,
    information_coefficient,
)

OUT = REPORTS / "simple_controls_v1"
RULES = ["LowVol", "LowBeta", "LowTurn", "EqualRank"]
LINEAR = ["RidgeAll", "RidgeLiq"]
ML = ["All", "Liq", "Base", "OnlyLiq"]
ALL = RULES + LINEAR + ML


def prepare():
    rules = json.loads((FROZEN / "protocol.json").read_text(encoding="utf8"))
    market, dates = load_market(LAST)
    _check, scores, inputs = frozen_predictions(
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
    alphas = yaml.safe_load(
        (ROOT / "configs/ml_research.yaml").read_text(encoding="utf8")
    )["models"]["ridge"]["alphas"]
    trials = []
    for p, years in zip(PERIODS, [[2022, 2023, 2024], [2025]]):
        out = OUT / p
        out.mkdir(parents=True, exist_ok=True)
        data = pd.read_parquet(
            PREV / p / "panel.parquet", columns=KEYS + ["beta", "exit", "future"] + ML
        )
        parts = []
        for year in years:
            fold = yearly_split(work, year)
            tr, va, te = fold.train, fold.validation, fold.test
            assert (
                tr.exit.max() < va.trade_date.min()
                and va.exit.max() < te.trade_date.min()
            )
            fit = pd.concat([tr, va], ignore_index=True)
            pred = te[
                KEYS + ["volatility_20", "turnover_mean_20", "future_return"]
            ].copy()
            for name in LINEAR:
                cols = FEATURE_SETS[name[5:]]
                choices = []
                for alpha in alphas:
                    ridge = RidgeRegressor(alpha=alpha).fit(tr[cols], tr.label)
                    v = va.assign(pred=ridge.predict(va[cols]))
                    score = information_coefficient(v, "pred", "future_return").mean()
                    assert np.isfinite(score)
                    choices.append((alpha, score))
                selected = max(choices, key=lambda item: (item[1], -item[0]))[0]
                trials.extend(
                    [year, name, a, s, a == selected, tr.exit.max(), va.exit.max()]
                    for a, s in choices
                )
                pred[name] = (
                    RidgeRegressor(alpha=selected)
                    .fit(fit[cols], fit.label)
                    .predict(te[cols])
                )
            parts.append(pred)
        merged = data.merge(pd.concat(parts), on=KEYS, validate="1:1")
        assert len(data) == len(merged)
        np.testing.assert_allclose(merged.future, merged.future_return, equal_nan=True)
        for field, name in [
            ("volatility_20", "LowVol"),
            ("turnover_mean_20", "LowTurn"),
        ]:
            print(p, field, "missing", merged[field].isna().sum())
            merged[name] = (
                -merged.groupby("trade_date")[field].rank(pct=True).fillna(0.5)
            )
        merged["LowBeta"] = -merged.beta
        merged["EqualRank"] = merged[RULES[:3]].mean(axis=1)
        assert np.isfinite(merged[ALL]).all().all()
        merged[KEYS + ["exit", "future"] + ALL].to_parquet(
            out / "scores.parquet", index=False
        )
        print(p, len(merged), flush=True)
    pd.DataFrame(
        trials,
        columns=[
            "year",
            "model",
            "alpha",
            "val_ic",
            "selected",
            "last_train",
            "last_val",
        ],
    ).to_csv(OUT / "validation.csv", index=False)


def worker(args):
    names, phase = args
    for p in PERIODS:
        out = OUT / phase / p
        out.mkdir(parents=True, exist_ok=True)
        data = pd.read_parquet(OUT / p / "scores.parquet", columns=KEYS + names).assign(
            in_universe=True
        )
        dates = nav(SRC / p / "bench.csv").index
        market, ds = cash.market_data(dates[0], dates[-1])
        assert ds.equals(dates)
        # One economic security, new ticker has continuous historical marks.
        if p == "seen2025":
            data = data.replace({"symbol": {"300114.SZ": "302132.SZ"}})
            assert not data.duplicated(KEYS).any()
        path = PREV / "verified" / p if phase == "replay" else out
        events = pd.read_csv(
            path / "ledger_events.csv",
            parse_dates=["ex_date", "record_date", "pay_date", "list_date"],
        )
        for name in names:
            if (out / (name + "_net") / "targets.csv").exists():
                continue
            spec = cash.StrategySpec(
                {name: 1.0}, top_n=20, exit_rank=30, max_weight=0.05
            )
            cash.account(name, "net", data, market, events, spec=spec, out=out)


def run(phase):
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, [(ALL[i::3], phase) for i in range(3)]))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    if sys.argv[1] == "replay":
        run("replay")


def fetch():
    from fetch_ml_income import CACHE, download_terms

    keys = set()
    for p in PERIODS:
        em = pd.read_csv(SRC / p / "em.csv")
        for path in (OUT / "replay" / p).glob("*_net"):
            issues = pd.read_csv(path / "execution_issues.csv").query(
                "side=='CORPORATE_ACTION'"
            )
            keys.update(zip(issues.symbol, issues.trade_date.str[:4]))
            pos = pd.read_csv(path / "positions.csv")
            exp = pos.merge(
                em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
            )
            keys.update(zip(exp.symbol, exp.ex_date.str[:4]))
    download_terms(keys, CACHE / "bs")


def verified():
    from fetch_ml_income import CACHE

    for p in PERIODS:
        out = OUT / "verified" / p
        out.mkdir(parents=True, exist_ok=True)
        dates = nav(SRC / p / "bench.csv").index
        new, _ = cash.distributions(dates, CACHE, out, full_precision=True)
        old = pd.read_csv(
            PREV / "verified" / p / "ledger_events.csv",
            parse_dates=["record_date", "ex_date", "list_date", "pay_date"],
        )
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(
            ["symbol", "ex_date"]
        )
        merged.to_csv(out / "ledger_events.csv", index=False)
        known = set(zip(merged.symbol, merged.ex_date.dt.strftime("%Y-%m-%d")))
        holes = set()
        for file in (OUT / "replay" / p).glob("*_net/execution_issues.csv"):
            issues = pd.read_csv(file).query("side=='CORPORATE_ACTION'")
            holes.update(set(zip(issues.symbol, issues.trade_date)) - known)
        print(p, len(merged) - len(old), holes)
    run("verified")


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    if sys.argv[1] == "verified":
        verified()


def ledger(path, dates, em):
    def read(file, dates=("trade_date",)):
        return pd.read_csv(path / (file + ".csv"), parse_dates=list(dates))

    eq = read("equity")
    pos = read("positions")
    tr = read("trades")
    flows = read("distributions", ["ex_date", "pay_date", "record_date"])
    issues = read("execution_issues")
    audit = audit_ledger(eq, tr, pos, 1e6, distributions=flows)
    assert audit["passed"] and eq.cash.min() >= -1e-6 and eq.receivable.min() >= -1e-6
    assert pd.DatetimeIndex(eq.trade_date).equals(dates)
    assert not issues.side.eq("VALUATION").any()
    actions = issues.query("side=='CORPORATE_ACTION'")
    # Qingdao Bank rights issue (2022-008), no subscription per project policy.
    assert set(zip(actions.symbol, actions.trade_date)) <= {
        ("002948.SZ", pd.Timestamp("2022-01-13"))
    }
    audit["unsubscribed_rights"] = len(actions)
    exp = pos.merge(
        em, left_on=["symbol", "trade_date"], right_on=["symbol", "record_date"]
    )
    cross = exp.merge(flows, on=["symbol", "ex_date"], validate="1:1")
    assert len(cross) == len(exp), path
    np.testing.assert_allclose(
        cross.cash_delta, cross.cash * cross.prior_shares, atol=0.0051, rtol=0
    )
    np.testing.assert_allclose(
        cross.share_delta, cross.shares_y * cross.prior_shares, atol=0.5001, rtol=0
    )
    (path / "audit.json").write_text(
        json.dumps(audit, indent=2, default=str), encoding="utf8"
    )
    equity = eq.set_index("trade_date").equity
    costs = (
        tr.fee + tr.tax + 0.0005 * tr.gross / np.where(tr.side == "BUY", 1.0005, 0.9995)
    )
    byday = (
        tr.assign(cost=costs)
        .groupby("trade_date")[["gross", "cost"]]
        .sum()
        .reindex(dates, fill_value=0)
        .div(equity.shift(), axis=0)
    )
    return equity / 1e6, read("targets"), byday, tr


def report():
    root = OUT / "verified"
    stats = []
    pairs = []
    months = []
    relations = []
    sensitivity = []
    for p in PERIODS:
        out = root / p
        data = pd.read_parquet(OUT / p / "scores.parquet")
        old = nav(SRC / p / "daily_nav.csv")
        result = old[["H00905"]].copy()
        em = pd.read_csv(SRC / p / "em.csv", parse_dates=["record_date", "ex_date"])
        targets = {}
        costs = {}
        for m in ALL:
            result[m], tar, costs[m], tr = ledger(out / (m + "_net"), old.index, em)
            targets[m] = tar.groupby("trade_date").symbol.agg(set)
            if m in ML:
                np.testing.assert_allclose(
                    result[m], old[m + "_20_net"], atol=1e-10, rtol=0
                )
            if p == "rolling":
                sell = tr[
                    (tr.trade_date == "2024-11-01")
                    & (tr.symbol == "000958.SZ")
                    & (tr.side == "SELL")
                ]
                actual = (sell.gross - sell.fee - sell.tax).sum()
                early = sell.shares.sum() * 4.50 * 0.9995
                diff = (
                    actual - (early * 0.99949 - max(5, early * 0.0003))
                    if len(sell)
                    else 0
                )
                v = result[m]
                annual = (v.iloc[-1] - diff / 1e6) / v.loc["2023-12-29"] - 1
                sensitivity.append(
                    [
                        m,
                        sell.shares.sum(),
                        diff,
                        annual,
                        (v.iloc[-1] - diff / 1e6) ** (252 / (len(v) - 1)) - 1,
                    ]
                )
        result.to_csv(out / "daily_nav.csv")
        monthly = (
            result.groupby(result.index.to_period("M")).last().pct_change().iloc[1:]
        )
        assert len(monthly) == data.trade_date.nunique()
        for date, g in data.groupby("trade_date"):
            month = g.exit.iloc[0].to_period("M")
            ranks = g[ALL + ["future"]].dropna().rank()
            corr = ranks.corr()
            x = np.column_stack([np.ones(len(ranks)), ranks[RULES[:3]]])
            y = ranks[ML + LINEAR + ["future"]].to_numpy()
            resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
            partial = dict(zip(ML + LINEAR, np.corrcoef(resid, rowvar=False)[:-1, -1]))
            for m in ALL:
                selected = g.sort_values([m, "symbol"], ascending=[False, True]).iloc[
                    :20
                ]
                months.append(
                    {
                        "period": p,
                        "month": str(month),
                        "year": month.year,
                        "model": m,
                        "net": monthly.at[month, m],
                        "ic": corr.at[m, "future"],
                        "partial": partial.get(m),
                        "top_excess": selected.future.mean() - g.future.mean(),
                        "observed": selected.future.count(),
                    }
                )
            for m in ["All", "Liq"]:
                for other in RULES + ["Ridge" + m]:
                    relations.append(
                        {
                            "period": p,
                            "month": str(month),
                            "model": m,
                            "control": other,
                            "rho": corr.at[m, other],
                            "overlap": len(targets[m][date] & targets[other][date]),
                        }
                    )
        sample = pd.DataFrame(months).query("period==@p")
        for label, frame in [(p, sample), *sample.groupby("year")]:
            daily = result.pct_change().iloc[1:]
            if label != p:
                daily = daily[daily.index.year == label]
            y = (len(daily) / 252) if label == "rolling" else 1
            growth = (1 + daily).cumprod()
            total = growth.iloc[-1] ** (1 / y) - 1
            for m in ["H00905"] + ALL:
                met = frame[frame.model == m]
                active = daily[m] - daily.H00905
                if m != "H00905":
                    np.testing.assert_allclose((1 + met.net).prod(), growth[m].iloc[-1])
                stats.append(
                    {
                        "period": label,
                        "model": m,
                        "ret": total[m],
                        "gap": total[m] - total.H00905,
                        "dd": (growth[m] / growth[m].cummax().clip(lower=1) - 1).min(),
                        "ir": active.mean() / active.std() * np.sqrt(252)
                        if active.std()
                        else np.nan,
                        "ic": met.ic.mean(),
                        "top_excess": met.top_excess.mean(),
                        "turnover": costs[m].loc[daily.index, "gross"].sum() / 2 / y
                        if m in ALL
                        else np.nan,
                        "cost": costs[m].loc[daily.index, "cost"].sum() / y
                        if m in ALL
                        else np.nan,
                    }
                )
        for m in ["All", "Liq"]:
            a = sample[sample.model == m].set_index("month")
            pairs.append(
                dict(
                    period=p,
                    model=m,
                    control="3 ranks",
                    metric="partial",
                    **hac_mean_summary(a.partial, lags=3),
                )
            )
            for other in RULES + ["Ridge" + m]:
                b = sample[sample.model == other].set_index("month")
                for metric in ["net", "ic", "top_excess"]:
                    diff = a[metric] - b[metric]
                    pairs.append(
                        dict(
                            period=p,
                            model=m,
                            control=other,
                            metric=metric,
                            wins=(diff > 0).sum(),
                            **hac_mean_summary(diff, lags=3),
                        )
                    )
    pd.DataFrame(
        sensitivity,
        columns=["model", "shares", "difference_cny", "static_2024", "static_annual"],
    ).to_csv(root / "event.csv", index=False)
    for file, rows in [
        ("summary", stats),
        ("monthly", months),
        ("paired", pairs),
        ("relations", relations),
    ]:
        pd.DataFrame(rows).to_csv(root / (file + ".csv"), index=False)
    df = pd.DataFrame(stats)
    print(df[df.period.isin(PERIODS)].round(4).to_string(index=False))
    print(df.pivot(index="model", columns="period", values="ret").round(4))


if __name__ == "__main__" and sys.argv[1] == "report":
    report()


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    root = OUT / "verified"
    df = pd.read_csv(root / "summary.csv")
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
            "text.color": "#20364a",
            "axes.labelcolor": "#20364a",
            "xtick.color": "#354961",
            "ytick.color": "#354961",
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    names = RULES + ["All", "Liq", "H00905"]
    labels = [
        "低波动",
        "低 Beta",
        "低换手率",
        "三项排名等权",
        "All",
        "Liq",
        "中证500全收益",
    ]
    for a, p, title in zip(
        [ax, bx], PERIODS, ["2022—2024  |  含成本年化收益", "2025  |  含成本全年收益"]
    ):
        values = df[df.period == p].set_index("model").loc[names, "ret"]
        a.axvline(0, color="#a7b6c3", lw=1, zorder=0)
        bars = a.barh(
            range(len(names)),
            values,
            color=["#157e71"] * 4 + ["#c45e31"] * 2 + ["#71829b"],
            height=0.6,
        )
        a.bar_label(bars, labels=[f"{x:.2%}" for x in values], padding=4, fontsize=10)
        a.set_yticks(range(len(labels)), labels)
        a.invert_yaxis()
        a.set_xlim(*((-0.107, 0.128) if p == "rolling" else (-0.095, 0.431)))
        a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        a.set_title(title, loc="left", pad=14, weight="bold", fontsize=13)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
    fig.savefig(root / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__" and sys.argv[1] == "plot":
    plot()
