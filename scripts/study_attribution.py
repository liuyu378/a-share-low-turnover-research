"""Ex-post analysis of verified accounts. No selection or refitting."""

import numpy as np
import pandas as pd
from run_ablation_sizes import MODELS, REPORTS, hac_mean_summary

BASE = REPORTS / "ablation_sizes_v1/verified"
ROOT = REPORTS.parents[1]
OUT = REPORTS / "attribution_20_v1"
OUT.mkdir(exist_ok=True)
pairs = [
    ("Base", "OnlyLiq"),
    ("Base", "Liq"),
    ("Base", "All"),
    ("All", "OnlyExtra"),
    ("Liq", "OnlyLiq"),
]
assets = list(MODELS)


def read(out, model, file):
    return pd.read_csv(out / (model + "_20_net") / (file + ".csv"))


def accounts():
    series = []
    pnls = []
    overlaps = []
    targets = []
    forecasts = []
    for period in ["rolling", "seen2025"]:
        out = BASE / period
        nav = pd.read_csv(out / "daily_nav.csv", index_col=0, parse_dates=True)
        nav = nav[["H00905"] + [x + "_20_net" for x in assets]]
        nav.columns = ["H00905"] + assets
        last = nav.groupby(nav.index.to_period("M")).last()
        series.append(last.pct_change().iloc[1:])
        pred = pd.read_parquet(out / "predictions.parquet")
        pred["month"] = pred.trade_date.dt.to_period("M") + 1
        forecasts.append(pred)
        holdings = {}
        for m in assets:
            tar = read(out, m, "targets")
            tar["month"] = pd.to_datetime(tar.trade_date).dt.to_period("M") + 1
            targets.append(tar.assign(model=m))
            holdings[m] = tar.groupby("month").symbol.agg(set)
            pos = read(out, m, "positions").pivot(
                index="trade_date", columns="symbol", values="market_value"
            )
            pos.index = pd.to_datetime(pos.index)
            mv = (
                pos.reindex(nav.index)
                .fillna(0)
                .groupby(nav.index.to_period("M"))
                .last()
            )
            t = read(out, m, "trades")
            t["net"] = t.gross.where(t.side == "SELL", -t.gross) - t.fee - t.tax
            d = read(out, m, "distributions")

            def monthly(df, date, field):
                return (
                    df.groupby([pd.to_datetime(df[date]).dt.to_period("M"), df.symbol])[
                        field
                    ]
                    .sum()
                    .unstack(fill_value=0)
                )

            pnl = (
                mv.diff()
                .iloc[1:]
                .add(monthly(t, "trade_date", "net"), fill_value=0)
                .add(monthly(d, "ex_date", "cash_delta"), fill_value=0)
            )
            np.testing.assert_allclose(
                pnl.sum(axis=1), last[m].diff().iloc[1:] * 1e6, atol=1e-5
            )
            start = last[m].shift().groupby(last.index.year).transform("first")
            contrib = (
                pnl.div(start * 1e6, axis=0)
                .rename_axis(index="month", columns="symbol")
                .stack()
            )
            pnls.append(
                contrib[contrib != 0]
                .rename("contribution")
                .reset_index()
                .assign(model=m)
            )
        for a, b in pairs:
            for month, h in holdings[a].items():
                x = pred.loc[pred.month == month, [a, b]]
                overlaps.append(
                    [
                        month,
                        a,
                        b,
                        len(h & holdings[b][month]),
                        x.corr(method="spearman").iloc[0, 1],
                    ]
                )
    scores = pd.concat(forecasts)
    target = pd.concat(targets)
    ret = pd.concat(series)
    ov = pd.DataFrame(overlaps, columns=["month", "a", "b", "overlap", "rho"])
    ov.to_csv(OUT / "monthly_overlap.csv", index=False)
    pnl = pd.concat(pnls)
    pnl["year"] = pnl.month.dt.year
    pnl.to_csv(OUT / "stock_month.csv", index=False)
    y = pnl.groupby(["year", "model", "symbol"]).contribution.sum().reset_index()
    y.sort_values("contribution", ascending=False).to_csv(
        OUT / "stock_year.csv", index=False
    )
    ret["mix"] = 0.5 * (ret.Base + ret.OnlyLiq)
    ret.index.name = "month"
    ret.to_csv(OUT / "monthly_returns.csv")
    excess = ret.sub(ret.H00905, axis=0)
    results = []
    stats = []
    for label, r in [
        ("2022-24", ret.iloc[:36]),
        ("2022-25", ret),
        *ret.groupby(ret.index.year),
    ]:
        active = excess.loc[r.index]
        for a, b in pairs:
            part = ov[(ov.a == a) & (ov.b == b) & ov.month.isin(r.index)]
            results.append(
                [
                    label,
                    a,
                    b,
                    part.overlap.mean(),
                    part.rho.mean(),
                    active[a].corr(active[b]),
                    r[a].corr(r[b]),
                    ((active[a] * active[b]) < 0).sum(),
                ]
            )
        for m in r:
            w = pd.Series([1.0, *(1 + r[m]).cumprod()])
            stats.append(
                [
                    label,
                    m,
                    w.iloc[-1] ** (12 / len(r)) - 1,
                    (w / w.cummax() - 1).min(),
                    active[m].std() * np.sqrt(12),
                    active[m].mean() * 12,
                    (active[m] > 0).sum(),
                ]
            )
    pd.DataFrame(
        results,
        columns=[
            "period",
            "a",
            "b",
            "overlap",
            "rho",
            "active_corr",
            "corr",
            "opposite",
        ],
    ).to_csv(OUT / "pairs.csv", index=False)
    pd.DataFrame(
        stats,
        columns=[
            "period",
            "model",
            "return",
            "month_dd",
            "te",
            "arithmetic_active",
            "wins",
        ],
    ).to_csv(OUT / "mix.csv", index=False)
    for year, r in ret.groupby(ret.index.year):
        c = r.add(1).cumprod().shift(fill_value=1).mul(r)
        np.testing.assert_allclose(
            c[assets].sum(),
            y[y.year == year].groupby("model").contribution.sum().reindex(assets),
        )
    for a, b in [
        ("All", "H00905"),
        ("Base", "H00905"),
        ("All", "OnlyExtra"),
        ("Base", "OnlyLiq"),
    ]:

        def linked(r, a=a, b=b):
            return (
                (r[a] - r[b])
                * (1 + r[a]).cumprod().shift(fill_value=1)
                * (1 + r[b])[::-1].cumprod().shift(fill_value=1)[::-1]
            )

        data = pd.concat([linked(r) for _, r in ret.groupby(ret.index.year)])
        for year, r in ret.groupby(ret.index.year):
            np.testing.assert_allclose(
                data[data.index.year == year].sum(),
                (1 + r[a]).prod() - (1 + r[b]).prod(),
            )
        excess[a + "-vs-" + b] = data
    excess.filter(like="-vs-").to_csv(OUT / "linked_gap.csv")
    return scores, target


if __name__ == "__main__":
    scores, target = accounts()


def attribution(scores, target):
    ind = []
    for file in (ROOT / "data/raw/attribution_industry").glob("*.parquet"):
        x = pd.read_parquet(file)
        assert x.updateDate.max() <= file.stem
        x["year"] = int(file.stem[:4]) + 1
        x["symbol"] = x.code.str[3:] + "." + x.code.str[:2].str.upper()
        ind.append(x[["year", "symbol", "industry", "code_name"]])
    industry = pd.concat(ind)
    industry.industry = industry.industry.replace("", "Unknown")

    def attach(df):
        return df.merge(
            industry, on=["year", "symbol"], how="left", validate="m:1"
        ).fillna({"industry": "Unknown"})

    sy = attach(pd.read_csv(OUT / "stock_year.csv").query("year>=2024"))
    sy.to_csv(OUT / "stocks.csv", index=False)
    sy.groupby(
        ["year", "model", "industry"]
    ).contribution.sum().reset_index().sort_values(
        "contribution", ascending=False
    ).to_csv(OUT / "industry_pnl.csv", index=False)
    nav = pd.read_csv(OUT / "monthly_returns.csv", index_col=0)
    nav.index = pd.PeriodIndex(nav.index, freq="M")
    data = pd.read_parquet(
        ROOT / "data/processed/baostock_zz500_daily.parquet",
        filters=[("trade_date", ">=", pd.Timestamp("2023-05-01"))],
        columns=[
            "trade_date",
            "symbol",
            "adj_close",
            "adj_open",
            "volume",
            "turnover_rate",
            "amount",
            "close",
            "is_suspended",
            "research_segment",
            "is_suspended_known",
        ],
    )

    def wide(c):
        return data.pivot(index="trade_date", columns="symbol", values=c)

    cl = wide("adj_close")
    op = wide("adj_open")
    valid = wide("is_suspended_known").eq(True) & wide("is_suspended").eq(False)
    seg = wide("research_segment")
    daily = cl.pct_change(fill_method=None).where(valid & seg.eq(seg.shift()))
    bench = pd.concat(
        [
            pd.read_csv(BASE / p / "daily_nav.csv", index_col=0, parse_dates=True)
            .H00905.pct_change()
            .iloc[1:]
            for p in ["rolling", "seen2025"]
        ]
    )
    turn = wide("turnover_rate")
    cap = (wide("volume") * wide("close") / turn.where(turn > 0)).ffill(limit=5)
    amount = wide("amount")
    styles = ["beta", "size", "turnover", "illiquidity", "volatility", "momentum"]
    rows = []
    details = []
    bridge = []
    sectors = []
    for m, part in scores[scores.month.dt.year >= 2024].groupby("month"):
        date = part.trade_date.iloc[0]
        sessions = cl.index[cl.index.to_period("M") == m]
        s, e = sessions[0], sessions[-1]
        idx = part.symbol
        trailing = daily.loc[:date, idx].tail(120)
        b = bench.loc[trailing.index]
        r = trailing.tail(20)
        x = pd.DataFrame(
            {
                "beta": trailing.apply(lambda y, b=b: y.cov(b, min_periods=80))
                / b.var(),
                "size": cap.loc[date, idx],
                "turnover": turn.loc[r.index, idx].mean(),
                "illiquidity": (
                    r.abs() / amount.loc[r.index, idx].replace(0, np.nan)
                ).mean(),
                "volatility": r.std(),
                "momentum": cl.loc[date, idx] / cl.loc[:date, idx].iloc[-61] - 1,
            }
        )
        x = x.replace([np.inf, -np.inf], np.nan)
        f = x.rank(pct=True).fillna(0.5)
        f["ret"] = (cl.loc[e] / op.loc[s] - 1).where(
            valid.loc[e]
            & valid.loc[s]
            & seg.loc[s].eq(seg.loc[date])
            & seg.loc[e].eq(seg.loc[date])
        )
        f = attach(f.reset_index().assign(year=m.year)).set_index("symbol")
        f = f.dropna(subset=["ret"])
        # Industry means first. Fit style slopes to within-industry deviations.
        indmean = f.groupby("industry")
        z = f[styles] - indmean[styles].transform("mean")
        y = f.ret - indmean.ret.transform("mean")
        coefs = np.linalg.lstsq(z, y, rcond=None)[0]
        comp = z * coefs
        comp["industry_effect"] = f.ret - y - f.ret.mean()
        comp["residual"] = y - z @ coefs
        for model in assets:
            h = target.loc[(target.month == m) & (target.model == model), "symbol"]
            i = f.index.intersection(h)
            a = comp.loc[i].mean()
            ideal = f.ret.loc[i].mean()
            assert np.isclose(a.sum(), ideal - f.ret.mean())
            w = (
                1 + nav.loc[(nav.index.year == m.year) & (nav.index < m), model]
            ).prod() * (
                1 + nav.loc[(nav.index.year == m.year) & (nav.index > m), "H00905"]
            ).prod()
            close_mean = (cl.loc[e, f.index] / cl.loc[date, f.index] - 1).mean()
            values = dict(
                pool=close_mean - nav.at[m, "H00905"],
                **a.to_dict(),
                timing=nav.at[m, model] - ideal + f.ret.mean() - close_mean,
            )
            weights = (
                f.loc[i]
                .industry.value_counts(normalize=True)
                .reindex(indmean.size().index, fill_value=0)
            )
            impact = (
                (weights - indmean.size() / len(f))
                * (indmean.ret.mean() - f.ret.mean())
                * w
            )
            assert np.isclose(impact.sum(), w * a.industry_effect)
            sectors.append(
                impact.rename("impact")
                .reset_index()
                .assign(year=m.year, month=m, model=model)
            )
            bridge.append(
                dict(
                    month=m,
                    model=model,
                    year=m.year,
                    **{k: v * w for k, v in values.items()},
                )
            )
            rows.append(
                dict(
                    month=m,
                    year=m.year,
                    model=model,
                    n=len(i),
                    pool_n=len(f),
                    beta_raw=x.loc[i, "beta"].mean(),
                    **f.loc[i, styles].mean().to_dict(),
                )
            )
            details.append(f.loc[i].assign(month=m, model=model))
    pd.concat(sectors).groupby(
        ["year", "model", "industry"]
    ).impact.sum().reset_index().sort_values("impact", ascending=False).to_csv(
        OUT / "industry_effects.csv", index=False
    )
    pd.concat(details).to_csv(OUT / "target_details.csv")
    ex = pd.DataFrame(rows)
    ex.to_csv(OUT / "exposures.csv", index=False)
    ex.groupby(["year", "model"]).mean(numeric_only=True).to_csv(OUT / "styles.csv")
    df = pd.DataFrame(bridge)
    df.to_csv(OUT / "bridge_month.csv", index=False)
    annual = df.groupby(["year", "model"]).sum(numeric_only=True)
    annual["total"] = annual.sum(axis=1)
    for (year, m), row in annual.iterrows():
        sub = nav[nav.index.year == year]
        assert np.isclose(row.total, (1 + sub[m]).prod() - (1 + sub.H00905).prod())
    annual.to_csv(OUT / "bridge.csv")
    print(annual.mul(100).round(1).to_string())
    print(pd.read_csv(OUT / "styles.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    attribution(scores, target)


def retry():
    period = BASE / "rolling"
    prices = pd.read_parquet(
        ROOT / "data/processed/baostock_zz500_daily.parquet",
        filters=[
            ("symbol", "==", "000958.SZ"),
            ("trade_date", ">=", pd.Timestamp("2024-10-08")),
        ],
    ).sort_values("trade_date")
    first = prices[~prices.is_suspended & ~prices.is_limit_down].iloc[0]
    assert first.trade_date == pd.Timestamp("2024-10-21") and first.volume > 0
    results = []
    for m in assets:
        issues = read(period, m, "execution_issues")
        if not (
            (issues.symbol == "000958.SZ")
            & (issues.trade_date == "2024-10-08")
            & (issues.side == "SELL")
        ).any():
            continue
        tr = read(period, m, "trades")
        sell = tr[
            (tr.symbol == "000958.SZ")
            & (tr.trade_date == "2024-11-01")
            & (tr.side == "SELL")
        ].iloc[0]
        eq = read(period, m, "equity").set_index("trade_date").equity
        initial = eq.loc["2023-12-29"]
        original = sell.gross - sell.fee - sell.tax
        gross = first.open * 0.9995 * sell.shares
        early = gross - max(5, 0.0003 * gross) - 0.00051 * gross
        diff = (original - early) / initial
        results.append(
            [m, sell.shares, original, early, diff, eq.iloc[-1] / initial - 1 - diff]
        )
    table = pd.DataFrame(
        results,
        columns=[
            "model",
            "shares",
            "original_net",
            "early_net",
            "difference",
            "static_return",
        ],
    )
    table.to_csv(OUT / "retry.csv", index=False)
    print(table)


if __name__ == "__main__":
    retry()


def partial():
    rows = []
    for period in ["rolling", "seen2025"]:
        out = BASE / period
        pred = pd.read_parquet(out / "predictions.parquet")
        data = pd.read_parquet(
            ROOT / "data/processed/baostock_zz500_daily.parquet",
            columns=[
                "trade_date",
                "symbol",
                "adj_close",
                "adj_open",
                "research_segment",
                "is_suspended",
                "is_suspended_known",
            ],
        )
        prices = data.set_index(["trade_date", "symbol"])
        for date, x in pred.groupby("trade_date"):
            end = x.exit.iloc[0]
            start = data.loc[data.trade_date > date, "trade_date"].min()
            s = prices.loc[start].reindex(x.symbol)
            e = prices.loc[end].reindex(x.symbol)
            ok = (
                s.is_suspended_known
                & e.is_suspended_known
                & s.is_suspended.eq(False)
                & e.is_suspended.eq(False)
                & s.research_segment.eq(e.research_segment)
                & s.research_segment.eq(
                    prices.loc[date].reindex(x.symbol).research_segment
                )
            )
            v = (
                x.set_index("symbol")[assets]
                .assign(y=(e.adj_close / s.adj_open - 1).where(ok))
                .dropna()
                .rank()
                .corr()
            )
            for a, b in [
                ("Base", "OnlyExtra"),
                ("Base", "OnlyLiq"),
                ("OnlyExtra", "Base"),
                ("All", "OnlyExtra"),
                ("Liq", "OnlyLiq"),
            ]:
                corr = (v.at[a, "y"] - v.at[b, "y"] * v.at[a, b]) / np.sqrt(
                    (1 - v.at[a, b] ** 2) * (1 - v.at[b, "y"] ** 2)
                )
                rows.append([end, a, b, v.at[a, "y"], corr])
    z = pd.DataFrame(rows, columns=["month", "model", "control", "raw", "partial"])
    z.to_csv(OUT / "partial_month.csv", index=False)
    summary = []
    for label, frame in [
        ("2022-24", z[z.month.dt.year < 2025]),
        ("2025", z[z.month.dt.year == 2025]),
        ("2022-25", z),
    ]:
        for (a, b), x in frame.groupby(["model", "control"]):
            summary.append(
                dict(
                    period=label,
                    model=a,
                    control=b,
                    raw=x.raw.mean(),
                    **hac_mean_summary(x.partial, lags=3),
                )
            )
    t = pd.DataFrame(summary)
    t.to_csv(OUT / "partial.csv", index=False)
    print(
        t[
            [
                "period",
                "model",
                "control",
                "raw",
                "hac_mean",
                "hac_ci_low",
                "hac_ci_high",
            ]
        ].round(4)
    )


if __name__ == "__main__":
    partial()


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.sans-serif": ["Microsoft YaHei", "SimHei"], "axes.unicode_minus": False}
    )
    df = pd.read_csv(OUT / "bridge.csv").query("model=='All'").set_index("year")
    df["other"] = df[["size", "turnover", "illiquidity", "momentum", "beta"]].sum(
        axis=1
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    tab = (
        df[["industry_effect", "volatility", "other", "residual", "pool", "timing"]]
        * 100
    )
    ticks = np.arange(6)
    for year, offset, color in [(2024, -0.18, "#10796b"), (2025, 0.18, "#c35f30")]:
        bars = ax.barh(
            ticks + offset, tab.loc[year], height=0.34, label=str(year), color=color
        )
        ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=9)
    ax.set_yticks(
        ticks,
        [
            "行业配置",
            "波动率",
            "其他五项风格",
            "行业与风格外残差",
            "候选池与指数差",
            "时点及执行等",
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(-11, 20)
    ax.axvline(0, c="#777777", lw=0.7)
    ax.set_title("All 相对指数的年度收益差分解（百分点）", loc="left")
    ax.legend(frameon=False)
    d = pd.read_csv(OUT / "monthly_returns.csv")
    for year, c in zip(range(2022, 2026), ["#8997a9", "#7653a2", "#10796b", "#c35f30"]):
        sub = d[d.month.str.startswith(str(year))]
        bx.scatter(
            (sub.Base - sub.H00905) * 100,
            (sub.OnlyLiq - sub.H00905) * 100,
            color=c,
            label=str(year),
            s=35,
            alpha=0.84,
        )
    bx.axvline(0, c="#777777", lw=0.7)
    bx.axhline(0, c="#777777", lw=0.7)
    bx.set_title("两种模型的月度主动收益（百分点）", loc="left")
    bx.set_xlabel("Base 隔夜模型")
    bx.set_ylabel("OnlyLiq 纯流动性模型")
    bx.legend(frameon=False, ncol=2, fontsize=9)
    for a in [ax, bx]:
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
    fig.savefig(OUT / "attribution.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()
