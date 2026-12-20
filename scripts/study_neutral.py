"""Frozen scores. Run prepare, replay (preliminary), fetch, verified, report, partial, plot.

Use only verified/ for results. Run fetch_neutral_industry.py for earlier snapshots.
Use a fresh OUT for a changed specification. Completed accounts are cached.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import run_04_income as cash
from run_ablation_sizes import MODELS, REPORTS, hac_mean_summary

from quant_lab.backtest.audit import audit_ledger

ROOT = REPORTS.parents[1]
SRC = REPORTS / "ablation_sizes_v1/verified"
OUT = REPORTS / "neutral_20_v1"
PERIODS = ["rolling", "seen2025"]
STEPS = ["raw", "industry", "size", "beta", "vol"]
STYLES = ["size", "beta", "vol"]
NAMES = list(MODELS)


def nav(p):
    return pd.read_csv(p, index_col=0, parse_dates=True)


def industries():
    frames = {}
    for year, d in enumerate(
        ["2021-12-31", "2022-12-30", "2023-12-29", "2024-12-31"], 2022
    ):
        path = (
            ROOT
            / "data/raw"
            / ("neutral_industry" if year < 2024 else "attribution_industry")
            / (d + ".parquet")
        )
        x = pd.read_parquet(path)
        assert x.updateDate.max() <= d
        x.index = x.code.str[3:] + "." + x.code.str[:2].str.upper()
        frames[year] = x.industry.replace("", np.nan)
    return frames


def residual(x, y):
    r = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert np.max(abs(x.T @ r)) < 1e-7
    return r


def prepare():
    ind = industries()
    prev = nav(
        REPORTS / "overnight_cash04/20261218T113036703948Z/daily_nav.csv"
    ).H00905.pct_change()
    idx = pd.concat(
        [
            prev.loc[:"2021-12-31"],
            *[nav(SRC / p / "bench.csv").H00905.pct_change().iloc[1:] for p in PERIODS],
        ]
    )
    assert idx.index.is_unique
    market = pd.read_parquet(
        ROOT / "data/processed/baostock_zz500_daily.parquet",
        filters=[("trade_date", ">=", pd.Timestamp("2021-05-01"))],
        columns=[
            "symbol",
            "trade_date",
            "volume",
            "turnover_rate",
            "close",
            "adj_close",
            "adj_open",
            "is_suspended",
            "is_suspended_known",
            "research_segment",
        ],
    )

    def wide(k):
        return market.pivot(index="trade_date", columns="symbol", values=k)

    cl = wide("adj_close")
    op = wide("adj_open")
    ok = wide("is_suspended_known").eq(True) & wide("is_suspended").eq(False)
    seg = wide("research_segment")
    ret = cl.pct_change(fill_method=None).where(ok & seg.eq(seg.shift()))
    turn = wide("turnover_rate")
    cap = (wide("volume") * wide("close") / turn.where(turn > 0)).ffill(limit=5)
    for p in PERIODS:
        out = OUT / p
        out.mkdir(parents=True, exist_ok=True)
        pred = pd.read_parquet(SRC / p / "predictions.parquet")
        parts = []
        quality = []
        for date, group in pred.groupby("trade_date"):
            end = group.exit.iloc[0]
            start = cl.index[cl.index > date][0]
            g = group.set_index("symbol").copy()
            i = g.index
            daily = ret.loc[:date, i].tail(120)
            b = idx.loc[daily.index]
            assert b.notna().all() and len(b) == 120
            # Pairwise valid daily windows, excluding earlier listing segments.
            daily = daily.where(seg.loc[daily.index, i].eq(seg.loc[date, i], axis=1))
            xm = daily - daily.mean()
            bm = daily.notna().mul(b, axis=0).where(daily.notna())
            bm = bm - bm.mean()
            beta = (xm * bm).sum() / bm.pow(2).sum()
            beta = beta.where(daily.count() >= 80)
            vol = daily.tail(20).std().where(daily.tail(20).count() >= 15)
            style = pd.DataFrame({"size": cap.loc[date, i], "beta": beta, "vol": vol})
            industry = ind[end.year].reindex(i)
            quality.append([date, len(i), industry.isna().sum(), *style.isna().sum()])
            g["sector"] = industry.fillna("Unknown")
            g[STYLES] = style.rank(pct=True).fillna(0.5)
            g["beta_raw"] = beta
            y = g[NAMES].to_numpy()
            dummies = pd.get_dummies(g.sector, dtype=float).to_numpy()
            for n, level in enumerate(STEPS):
                design = np.column_stack(
                    [dummies, g[STYLES[: max(n - 1, 0)]].to_numpy()]
                )
                scores = y if n == 0 else residual(design, y)
                g[[m + "_" + level for m in NAMES]] = scores
            # Outcomes are available only for evaluation, never used for scores.
            valid = (
                ok.loc[start, i]
                & ok.loc[end, i]
                & seg.loc[date, i].eq(seg.loc[start, i])
                & seg.loc[date, i].eq(seg.loc[end, i])
            )
            g["future"] = (cl.loc[end, i] / op.loc[start, i] - 1).where(valid)
            observed = g.future.notna().to_numpy()
            g["industry_ret"] = g.groupby("sector").future.transform("mean")
            g.loc[observed, "unexplained"] = residual(
                design[observed], g.future.to_numpy()[observed]
            )
            parts.append(g.reset_index())
        all_data = pd.concat(parts, ignore_index=True)
        all_data.to_parquet(out / "panel.parquet", index=False)
        q = pd.DataFrame(quality, columns=["date", "N", "missing_industry", *STYLES])
        q.to_csv(out / "coverage.csv", index=False)
        print(p, q.sum(numeric_only=True))
        for m in NAMES:
            actual = all_data.groupby("trade_date").apply(
                lambda x, m=m: x[m].corr(x.future, method="spearman"),
                include_groups=False,
            )
            ref = nav(SRC / p / "monthly_rank_ic.csv")[m]
            np.testing.assert_allclose(actual, ref, atol=1e-10)


def worker(models):
    for p in PERIODS:
        dest = OUT / "verified" if sys.argv[1] == "verified" else OUT
        out = dest / p
        names = [m + "_" + l for l in STEPS for m in models]
        data = pd.read_parquet(
            OUT / p / "panel.parquet", columns=["trade_date", "symbol", "exit", *names]
        ).assign(in_universe=True)
        market, _ = cash.market_data(data.trade_date.min(), data.exit.max())
        event_path = out if dest != OUT else SRC / p
        events = pd.read_csv(
            event_path / "ledger_events.csv",
            parse_dates=["record_date", "ex_date", "list_date", "pay_date"],
        )
        for name in names:
            dest = account_root(out, name)
            if (dest / (name + "_net") / "targets.csv").exists():
                continue
            spec = cash.StrategySpec(
                {name: 1.0}, top_n=20, exit_rank=30, max_weight=0.05
            )
            if dest != out:
                # CNInfo 2025-028, effective 2025-02-17. Local feed has prices
                # under both identifiers before that date. Keep the current ID.
                dest.mkdir(exist_ok=True)
                mapped = data.replace({"symbol": {"300114.SZ": "302132.SZ"}})
                assert not mapped.duplicated(["trade_date", "symbol"]).any()
                old = market[
                    market.symbol.eq("300114.SZ") & market.trade_date.lt("2025-02-17")
                ]
                new = market[market.symbol.eq("302132.SZ")].set_index("trade_date")
                np.testing.assert_allclose(
                    old[["open", "close"]], new.loc[old.trade_date, ["open", "close"]]
                )
                cash.account(name, "net", mapped, market, events, spec=spec, out=dest)
            else:
                cash.account(name, "net", data, market, events, spec=spec, out=out)


def account_root(out, name):
    return (
        out / "id_linked"
        if out.name == "seen2025"
        and name == "Base_vol"
        and out.parent.name == "verified"
        else out
    )


if __name__ == "__main__" and sys.argv[1] == "prepare":
    prepare()
if __name__ == "__main__" and sys.argv[1] == "replay":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, [NAMES[i::3] for i in range(3)]))


def fetch():
    from fetch_ml_income import CACHE, download_terms

    keys = set()
    for p in PERIODS:
        em = pd.read_csv(SRC / p / "em.csv")
        for folder in (OUT / p).glob("*_net"):
            issues = pd.read_csv(folder / "execution_issues.csv").query(
                "side=='CORPORATE_ACTION'"
            )
            keys.update(zip(issues.symbol, issues.trade_date.str[:4]))
            pos = pd.read_csv(folder / "positions.csv")
            known = pos.merge(
                em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
            )
            keys.update(zip(known.symbol, known.ex_date.str[:4]))
    download_terms(keys, CACHE / "bs")


if __name__ == "__main__" and sys.argv[1] == "fetch":
    fetch()


def updated_events():
    from fetch_ml_income import CACHE

    for p in PERIODS:
        out = OUT / "verified" / p
        out.mkdir(parents=True, exist_ok=True)
        dates = nav(SRC / p / "bench.csv").index
        new, _ = cash.distributions(dates, CACHE, out, full_precision=True)
        old = pd.read_csv(
            SRC / p / "ledger_events.csv",
            parse_dates=["record_date", "ex_date", "list_date", "pay_date"],
        )
        keys = ["symbol", "ex_date"]
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(keys)
        merged.to_csv(out / "ledger_events.csv", index=False)
        print(p, len(merged) - len(old))
        known = set(zip(merged.symbol, merged.ex_date.dt.strftime("%Y-%m-%d")))
        holes = set()
        for file in (OUT / p).glob("*_net/execution_issues.csv"):
            issues = pd.read_csv(file).query("side=='CORPORATE_ACTION'")
            holes.update(set(zip(issues.symbol, issues.trade_date)) - known)
        print("Missing", holes)


if __name__ == "__main__" and sys.argv[1] == "verified":
    updated_events()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, [NAMES[i::3] for i in range(3)]))


def check(folder, em, dates):
    def read(name, cols=("trade_date",)):
        return pd.read_csv(folder / (name + ".csv"), parse_dates=list(cols))

    eq = read("equity")
    pos = read("positions")
    tr = read("trades")
    flows = read("distributions", ["ex_date", "pay_date", "record_date"])
    issues = read("execution_issues")
    audit = audit_ledger(eq, tr, pos, 1e6, distributions=flows)
    assert audit["passed"] and eq.cash.min() >= -1e-6 and eq.receivable.min() >= -1e-6
    assert pd.DatetimeIndex(eq.trade_date).equals(dates)
    assert not issues.side.isin(["CORPORATE_ACTION", "VALUATION"]).any()
    exp = pos.merge(
        em, left_on=["symbol", "trade_date"], right_on=["symbol", "record_date"]
    )
    cross = exp.merge(flows, on=["symbol", "ex_date"], validate="1:1")
    assert len(cross) == len(exp), folder
    np.testing.assert_allclose(
        cross.cash_delta, cross.cash * cross.prior_shares, atol=0.0051, rtol=0
    )
    np.testing.assert_allclose(
        cross.share_delta, cross.shares_y * cross.prior_shares, atol=0.5001, rtol=0
    )
    (folder / "audit.json").write_text(
        json.dumps(audit, indent=2, default=str), encoding="utf8"
    )
    equity = eq.set_index("trade_date").equity
    turnover = tr.groupby("trade_date").gross.sum().div(equity.shift()).fillna(0) * 0.5
    return equity / 1e6, pos, read("targets"), turnover


def report():
    folder = OUT / "verified"
    rows = []
    stats = []
    tests = []
    matched = []
    for p in PERIODS:
        base = SRC / p
        out = folder / p
        data = pd.read_parquet(OUT / p / "panel.parquet")
        old = nav(base / "daily_nav.csv")
        result = old[["H00905"]].copy()
        em = pd.read_csv(base / "em.csv", parse_dates=["record_date", "ex_date"])
        colnames = [m + "_" + level for m in NAMES for level in STEPS]
        groups = {}
        for date, part in data.groupby("trade_date"):
            x = part.set_index("symbol")
            observed = x.loc[x.future.notna()]
            ic = observed[colnames].rank().corrwith(observed.future.rank())
            share = x.sector.value_counts(normalize=True)
            groups[date] = x, ic, share
        for m in NAMES:
            for level in STEPS:
                name = m + "_" + level
                path = account_root(out, name) / (name + "_net")
                series, pos, tar, turnover = check(path, em, old.index)
                if path.parent != out:
                    for frame in [pos, tar]:
                        frame.loc[
                            frame.trade_date.lt("2025-02-17")
                            & frame.symbol.eq("302132.SZ"),
                            "symbol",
                        ] = "300114.SZ"
                result[name] = series
                if level == "raw":
                    np.testing.assert_allclose(
                        series, old[m + "_20_net"], rtol=0, atol=1e-10
                    )
                for date, (x, ic, share) in groups.items():
                    start = old.index[old.index.get_loc(date) + 1]
                    end = x.exit.iloc[0]
                    assert end.year == start.year
                    selected = tar.loc[tar.trade_date == date, "symbol"]
                    actual = (
                        pos[pos.trade_date == start].set_index("symbol").market_value
                    )
                    w = actual / actual.sum()
                    sectors = x.sector.reindex(w.index).fillna("Outside")
                    weights = w.groupby(sectors).sum()
                    gap = weights.sub(share, fill_value=0)
                    aligned = w.reindex(x.index).fillna(0)
                    valid_w = aligned / aligned.sum()
                    h = x.loc[selected]
                    score = x[name]
                    future = h.future.mean() - x.future.mean()
                    within = (h.future - h.industry_ret).mean()
                    ind_effect = future - within
                    unexplained = h.unexplained.mean()
                    style = within - unexplained
                    exposure = {k: (valid_w * x[k]).sum() for k in STYLES}
                    record = dict(
                        period=p,
                        year=end.year,
                        month=str(end.to_period("M")),
                        model=m,
                        level=level,
                        rank_ic=ic[name],
                        target_count=len(h),
                        observed=h.future.count(),
                        target_excess=future,
                        industry_effect=ind_effect,
                        style_effect=style,
                        stock_resid=unexplained,
                        industry_distance=gap.abs().sum() * 0.5,
                        max_industry=weights.max(),
                        beta_est=valid_w.dot(x.beta_raw.fillna(x.beta_raw.median())),
                        covered=aligned.sum(),
                        invested=actual.sum() / (series[start] * 1e6),
                        **exposure,
                        variance_removed=1 - score.var() / x[m].var(),
                        net=series[end] / series[date] - 1,
                        bench=old.H00905[end] / old.H00905[date] - 1,
                        turnover=turnover.loc[start:end].sum(),
                        held_958=int("000958.SZ" in w.index),
                    )
                    rows.append(record)
        result.to_csv(out / "daily_nav.csv")
        sample = pd.DataFrame(rows).query("period==@p")
        for m in NAMES:
            part = sample[sample.model == m]
            reference = part[part.level == "raw"].set_index("month")
            for level in STEPS:
                name = m + "_" + level
                z = part[part.level == level].set_index("month")
                for col in ["rank_ic", "net", "target_excess", "stock_resid"]:
                    metrics = {"level": z[col]}
                    if level != "raw":
                        metrics["change"] = z[col] - reference[col]
                    for kind, v in metrics.items():
                        tests.append(
                            dict(
                                period=p,
                                model=m,
                                level=level,
                                metric=col,
                                kind=kind,
                                **hac_mean_summary(v, lags=3),
                            )
                        )
                for label, sel in [(p, z), *z.groupby("year")]:
                    daily = result[[name, "H00905"]].pct_change().dropna()
                    if label != p:
                        daily = daily[daily.index.year == label]
                    growth = (1 + daily).cumprod()
                    power = 252 / len(daily) if label == "rolling" else 1
                    total = growth.iloc[-1] ** power - 1
                    active = daily[name] - daily.H00905
                    metrics = sel.mean(numeric_only=True).drop("year").to_dict()
                    stats.append(
                        dict(
                            period=label,
                            model=m,
                            level=level,
                            ret=total[name],
                            index_ret=total.H00905,
                            excess=total[name] - total.H00905,
                            dd=(
                                growth[name] / growth[name].cummax().clip(lower=1) - 1
                            ).min(),
                            ir=active.mean() / active.std() * np.sqrt(252),
                            **metrics,
                        )
                    )
                    np.testing.assert_allclose(
                        (1 + sel.net).prod(), growth[name].iloc[-1]
                    )
                    factor = (1 + sel.net).cumprod().shift(fill_value=1) * (
                        1 + sel.bench
                    )[::-1].cumprod().shift(fill_value=1)[::-1]
                    vals = (
                        sel[["industry_effect", "style_effect", "stock_resid"]]
                        .mul(factor, axis=0)
                        .sum()
                        .to_dict()
                    )
                    vals["other"] = (
                        (sel.net - sel.bench - sel.target_excess) * factor
                    ).sum()
                    np.testing.assert_allclose(
                        sum(vals.values()),
                        growth[name].iloc[-1] - growth.H00905.iloc[-1],
                    )
                    matched.append(
                        dict(
                            period=label,
                            model=m,
                            level=level,
                            **vals,
                            total=sum(vals.values()),
                        )
                    )
    for file, items in [
        ("monthly", rows),
        ("summary", stats),
        ("paired", tests),
        ("attribution", matched),
    ]:
        pd.DataFrame(items).to_csv(folder / (file + ".csv"), index=False)


if __name__ == "__main__" and sys.argv[1] == "report":
    report()


def robustness():
    root = OUT / "verified"
    rows = []
    for p in PERIODS:
        data = pd.read_parquet(OUT / p / "panel.parquet")
        for date, g in data.groupby("trade_date"):
            v = g.dropna(subset=["future"])
            sectors = pd.get_dummies(v.sector, dtype=float).to_numpy()
            ranks = v[NAMES + ["future"]].rank().to_numpy()
            for j, step in enumerate(
                STEPS + ["nonlinear", "no_industry", "no_size", "no_beta", "vol_only"]
            ):
                controls = v[STYLES[: max(0, j - 1)]].to_numpy()
                design = (
                    np.ones((len(v), 1))
                    if j == 0
                    else np.column_stack([sectors, controls])
                )
                if step == "nonlinear":
                    buckets = [
                        pd.get_dummies(
                            np.minimum(np.floor(v[col] * 5), 4), dtype=float
                        ).to_numpy()
                        for col in STYLES
                    ]
                    design = np.column_stack([design, *buckets])
                if step == "no_industry":
                    design = np.column_stack([np.ones(len(v)), controls])
                if step in ["no_size", "no_beta"]:
                    design = np.column_stack(
                        [sectors, v[[k for k in STYLES if k != step[3:]]]]
                    )
                if step == "vol_only":
                    design = np.column_stack([np.ones(len(v)), v.vol])
                matrix = residual(design, ranks)
                cor = np.corrcoef(matrix, rowvar=False)[:-1, -1]
                rows.extend(
                    [p, date, v.exit.iloc[0].year, m, step, score]
                    for m, score in zip(NAMES, cor)
                )
    frame = pd.DataFrame(
        rows, columns=["period", "date", "year", "model", "level", "partial"]
    )
    frame.to_csv(root / "partial_monthly.csv", index=False)
    rows = []
    for (m, step), g in frame.groupby(["model", "level"]):
        for label, v in [*g.groupby("period"), *g.groupby("year")]:
            rows.append(
                dict(
                    period=label,
                    model=m,
                    level=step,
                    **hac_mean_summary(v.partial, lags=3),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(root / "partial.csv", index=False)
    print(
        table[table.model == "All"]
        .pivot(index="level", columns="period", values="hac_mean")
        .round(4)
    )
    print(
        table[table.level == "vol"]
        .pivot(index="model", columns="period", values="hac_mean")
        .round(4)
    )


if __name__ == "__main__" and sys.argv[1] == "partial":
    robustness()


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
            "text.color": "#182c40",
            "axes.labelcolor": "#182c40",
            "xtick.color": "#354961",
            "ytick.color": "#354961",
        }
    )
    root = OUT / "verified"
    st = pd.read_csv(root / "summary.csv").query("model=='All'")
    pt = (
        pd.read_csv(root / "partial.csv")
        .query("model=='All' and period=='rolling'")
        .set_index("level")
        .loc[["raw", "industry", "vol_only", "vol"]]
    )
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.5, 4.1), layout="constrained", width_ratios=[1, 1.18]
    )
    ax.set_title("排序能力  |  2022—2024", loc="left", pad=16, weight="bold")
    ax.axvline(0, color="#8c9cac", lw=1)
    for i, row in enumerate(pt.itertuples()):
        c = "#147970" if i < 2 else "#ae5125"
        ax.errorbar(
            row.hac_mean,
            i,
            xerr=row.hac_mean - row.hac_ci_low,
            capsize=4,
            color=c,
            marker="o",
            ms=7,
            lw=2,
        )
        ax.text(
            row.hac_mean,
            i - 0.18,
            f"{row.hac_mean:.4f}",
            ha="center",
            color=c,
            weight="bold",
        )
    ax.set_yticks(range(4), ["原始", "仅控制行业", "仅控制波动率", "四项都控制"])
    ax.set_ylim(3.5, -0.6)
    ax.set_xlim(-0.025, 0.12)
    ax.set_xlabel("月均秩相关系数及 95% HAC 区间")
    bx.set_title(
        "重新取前 20 名后，持仓偏向哪一端？", loc="left", pad=16, weight="bold"
    )
    bx.axhline(0.5, color="#8c9cac", lw=1, ls="--")
    for label, color, offset in [("2024", "#147970", -0.18), ("2025", "#ae5125", 0.18)]:
        values = st[st.period == label].set_index("level").loc[STEPS, "vol"]
        bars = bx.bar(
            np.arange(5) + offset, values, width=0.34, color=color, label=label
        )
        bx.bar_label(bars, labels=[f"{x:.0%}" for x in values], padding=3, fontsize=9)
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.set_ylim(0, 0.95)
    bx.set_xticks(range(5), ["原始", "行业", "+ 市值", "+ Beta", "+ 波动率"])
    bx.set_xlabel("调仓首日收盘持仓的加权平均波动率百分位")
    bx.legend(ncol=2, loc="upper left", frameon=False)
    for a in [ax, bx]:
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
    fig.savefig(root / "comparison.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__" and sys.argv[1] == "plot":
    plot()
