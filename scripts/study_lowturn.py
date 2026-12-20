"""Long-horizon turnover tests. See the accompanying README for stages."""

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import study_long_controls as old
from study_long_controls import (
    DATA,
    KEYS,
    RAW,
    ROOT,
    audit_ledger,
    hac_mean_summary,
)

BASE = old.OUT
DEST = ROOT / "reports/generated/lowturn_v1"
DEST.mkdir(exist_ok=True)
W = [5, 10, 20, 40, 60, 120]
RULES = [f"T{n}" for n in W]
FULL = [f"N{n}" for n in W]
EXTRA = ["Industry", "IndustrySize", "Size", "Vol"]
ALL = RULES + FULL + EXTRA


def raw():
    src = pd.read_parquet(
        BASE / "scores.parquet",
        columns=KEYS + ["exit", "future_return", "LowTurn", "LowVol"],
    )
    prices = pd.concat(
        [
            pd.read_parquet(
                DATA / f"{y}.parquet",
                columns=KEYS
                + [
                    "amount",
                    "turnover_rate",
                    "research_segment",
                    "is_suspended",
                    "amount_outside_price_range",
                ],
            )
            for y in range(2009, 2026)
        ],
        ignore_index=True,
    )

    def wide(k):
        return prices.pivot(index="trade_date", columns="symbol", values=k)

    prices.loc[
        prices.is_suspended | prices.amount_outside_price_range, "turnover_rate"
    ] = np.nan
    turn, segment, amount = map(wide, ["turnover_rate", "research_segment", "amount"])
    cap = (amount / turn.where(turn > 0)).ffill(limit=5)
    prices = None
    parts = []
    for date, g in src.groupby("trade_date"):
        x = g.set_index("symbol").copy()
        values = turn.loc[:date, x.index].tail(120)
        seg = segment.loc[values.index, x.index]
        # The earlier raw file and later price panel restart segment IDs in 2018.
        if date.year == 2018 and values.index[0].year == 2017:
            a, b = (
                seg[seg.index.year == 2017].iloc[-1],
                seg[seg.index.year == 2018].iloc[0],
            )
            seg.loc[seg.index.year == 2017] = seg.loc[seg.index.year == 2017] + (b - a)
        values = values.where(seg.eq(seg.iloc[-1], axis=1))
        for n, key in zip(W, RULES):
            sample = values.tail(n)
            metric = sample.mean().where(sample.count() >= int(np.ceil(0.75 * n)))
            x["mean" + str(n)] = metric
            x[key] = -metric.rank(pct=True).fillna(0.5)
        assert (x.T20 - x.LowTurn).abs().max() <= 2 / len(x)
        x["T20"] = x.LowTurn
        x["size"] = cap.loc[date, x.index].rank(pct=True).fillna(0.5)
        x["vol"] = -x.LowVol
        parts.append(x.reset_index())
    data = pd.concat(parts, ignore_index=True)
    data.to_parquet(DEST / "windows.parquet", index=False)
    data[KEYS + RULES].to_parquet(DEST / "scores.parquet", index=False)
    print(data[["mean" + str(n) for n in W]].isna().sum(), flush=True)
    for name in ["seed.csv", "em.csv"]:
        shutil.copyfile(BASE / name, DEST / name)
    shutil.copyfile(BASE / "final/events.csv", DEST / "full_events.csv")
    cache = DEST / "prior"
    cache.mkdir(exist_ok=True)
    shutil.copyfile(BASE / "preliminary/issues.csv", cache / "issues.csv")

    tmp = DEST / "old"
    tmp.mkdir(exist_ok=True)
    shutil.copyfile(BASE / "verified/issues.csv", tmp / "issues.csv")


def worker(args):
    old.OUT = DEST
    old.replay_worker(args)


def launch(names, stage):
    path = DEST / stage
    path.mkdir(exist_ok=True)
    shutil.copyfile(DEST / "full_events.csv", path / "events.csv")
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, [(names[i::2], stage) for i in range(2)]))
    collect(stage)


def collect(stage):
    path = DEST / stage
    issues = []
    for file in path.glob("*_net/execution_issues.csv"):
        x = pd.read_csv(file)
        issues.append(
            x[x.side.isin(["CORPORATE_ACTION", "VALUATION"])].assign(
                model=file.parent.name
            )
        )
    a = pd.concat(issues)
    a.to_csv(
        path / ("issues_pending.csv" if stage == "trial" else "issues.csv"), index=False
    )
    print(a.groupby(["side", "symbol"]).size().to_string()[:1000])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "raw":
        raw()
    if cmd == "windows":
        launch(RULES, "trial")
    if cmd == "controls":
        launch(FULL + EXTRA, "trial")
    if cmd == "final":
        launch(ALL, "final")


def residual(x, y):
    a = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert np.max(abs(x.T @ a)) < 1e-7
    return a


def prepare():
    d = pd.read_parquet(DEST / "windows.parquet")
    ind = {}
    for folder in ["lowturn_industry", "neutral_industry", "attribution_industry"]:
        for file in (ROOT / "data/raw" / folder).glob("*.parquet"):
            x = pd.read_parquet(file)
            assert x.updateDate.max() <= file.stem
            x.index = x.code.str[3:] + "." + x.code.str[:2].str.upper()
            if "300114.SZ" in x.index and "302132.SZ" not in x.index:
                x.loc["302132.SZ"] = x.loc["300114.SZ"]
            sector = x.industry.replace("", np.nan)
            if file.stem[:4] <= "2012":
                sector = sector.str.split("-").str[:2].str.join("-")
            ind[int(file.stem[:4]) + 1] = (sector, x.updateDate.max())
    parts = []
    quality = []
    diagnostics = []
    for date, g in d.groupby("trade_date"):
        x = g.set_index("symbol").copy()
        industries, stamp = ind[x.exit.iloc[0].year]
        assert pd.Timestamp(stamp) <= date
        x["sector"] = industries.reindex(x.index).fillna("Unknown")
        quality.append(
            [date, stamp, len(x), x.sector.nunique(), x.sector.eq("Unknown").sum()]
        )
        sectors = pd.get_dummies(x.sector, dtype=float).to_numpy()
        intercept = np.ones((len(x), 1))
        size = x["size"].to_numpy()[:, None]
        vol = x.vol.to_numpy()[:, None]
        design = np.column_stack([sectors, size, vol])
        raw = x[RULES].to_numpy()
        x[FULL] = residual(design, raw)
        for key, z in zip(
            EXTRA,
            [
                sectors,
                np.column_stack([sectors, size]),
                np.column_stack([intercept, size]),
                np.column_stack([intercept, vol]),
            ],
        ):
            x[key] = residual(z, x.T20.to_numpy())
        # Only after scores are fixed, estimate ex-post industry and style returns.
        ok = x.future_return.notna().to_numpy()
        y = x.future_return.to_numpy()[ok]
        r0 = y - y.mean()
        r1 = residual(sectors[ok], y)
        r2 = residual(np.column_stack([sectors, size])[ok], y)
        r3 = residual(design[ok], y)
        x.loc[ok, ["industry_ret", "size_ret", "vol_ret", "residual"]] = (
            np.column_stack([r0 - r1, r1 - r2, r2 - r3, r3])
        )
        complete = x[["mean" + str(w) for w in W]].notna().all(axis=1)
        common = x[complete].copy()
        common[RULES] = -common[["mean" + str(w) for w in W]].rank(pct=True).to_numpy()
        for sample, frame in [("standard", x), ("common", common)]:
            v = frame[frame.future_return.notna()]
            ranks = v[RULES + ["future_return"]].rank().to_numpy()
            mat = np.column_stack(
                [pd.get_dummies(v.sector, dtype=float), v[["size", "vol"]]]
            )
            rr = residual(mat, ranks)
            orig = np.corrcoef(ranks, rowvar=False)[:-1, -1]
            partial = np.corrcoef(rr, rowvar=False)[:-1, -1]
            for j, name in enumerate(RULES):
                top = (
                    frame.nlargest(20, name).future_return.mean()
                    - v.future_return.mean()
                )
                diagnostics.append(
                    [date, sample, name, len(frame), orig[j], partial[j], top]
                )
        parts.append(x.reset_index())
    frame = pd.concat(parts, ignore_index=True)
    assert np.isfinite(frame[ALL]).all().all()
    frame.to_parquet(DEST / "panel.parquet", index=False)
    frame[KEYS + ALL].to_parquet(DEST / "scores.parquet", index=False)
    quality = pd.DataFrame(
        quality, columns=["date", "snapshot", "n", "industries", "unknown"]
    )
    quality.to_csv(DEST / "coverage.csv", index=False)
    print(quality.groupby(quality.date.dt.year).unknown.sum())
    diag = pd.DataFrame(
        diagnostics, columns=["date", "sample", "name", "n", "ic", "partial", "top"]
    )
    diag.to_csv(DEST / "diagnostics.csv", index=False)
    print(diag.groupby(["sample", "name"]).mean(numeric_only=True).round(4))


def supplement(stage):
    from fetch_long_controls import BaoStockDownloader, _with_retry, symbol_to_baostock

    folder = RAW / "tails"
    path = DEST / stage
    file = path / ("issues_pending.csv" if stage == "trial" else "issues.csv")
    missing = (
        pd.read_csv(file).query("side=='VALUATION'").groupby("symbol").trade_date.min()
    )
    if not missing.empty:
        with BaoStockDownloader() as client:
            for s, date in missing.items():
                tail = folder / (s + ".parquet")
                if tail.exists():
                    continue
                year = int(date[:4])
                bars = _with_retry(
                    client,
                    lambda s=s, year=year: client.daily_history(
                        symbol_to_baostock(s),
                        f"{year - 1}-11-01",
                        f"{year + 1}-12-31",
                        include_adjustment_factors=False,
                    ),
                )
                assert not bars.empty
                bars.to_parquet(tail, index=False)
                print(s, len(bars))
    if stage == "trial":
        shutil.copyfile(file, path / "issues.csv")
    old.OUT = DEST
    old.fetch_income(stage)


if __name__ == "__main__":
    if cmd == "prepare":
        prepare()
    if cmd == "supplement":
        supplement(sys.argv[2])
    if cmd == "terms":
        old.OUT = DEST
        old.full_events()


def read(file, dates=("trade_date",)):
    return pd.read_csv(file, parse_dates=list(dates))


def analyse(stage):
    out = DEST / stage
    panel = pd.read_parquet(DEST / "panel.parquet")
    previous = read(BASE / "final/daily_nav.csv").set_index("trade_date")
    levels = previous[["H00905"]].copy()
    events = read(out / "events.csv", ["record_date", "ex_date"])
    em = read(DEST / "em.csv", ["record_date", "ex_date"])
    blocks = pd.read_csv(BASE / "final/cycles.csv")
    modes = dict(
        zip(
            pd.period_range("2010-01", "2025-12", freq="M"),
            np.repeat(blocks.state, blocks.months),
        )
    )
    samples = []
    checks = []
    diagnoses = []
    warnings = []
    peers = []
    sectors = []
    groups = {}
    for date, g in panel.groupby("trade_date"):
        x = g.set_index("symbol").copy()
        if "300114.SZ" in x.index:
            x = x.rename(index={"300114.SZ": "302132.SZ"})
        assert x.index.is_unique
        z = x[x.future_return.notna()]
        ranks = z[ALL + ["future_return"]].rank()
        ic = ranks[ALL].corrwith(ranks.future_return)
        ctrl = pd.get_dummies(z.sector, dtype=float).to_numpy()
        y = ranks[["T20", "future_return"]].to_numpy()
        for label, features in [
            ("raw", []),
            ("industry", []),
            ("size", ["size"]),
            ("vol", ["vol"]),
            ("sector_size", ["size"]),
            ("full", ["size", "vol"]),
            ("nonlinear", ["size", "vol"]),
        ]:
            matrix = (
                ctrl
                if label in ["industry", "sector_size", "full", "nonlinear"]
                else np.ones((len(z), 1))
            )
            matrix = np.column_stack([matrix, z[features].to_numpy()])
            if label == "nonlinear":
                buckets = [
                    pd.get_dummies(
                        np.minimum(np.floor(z[k] * 5), 4), dtype=float
                    ).to_numpy()
                    for k in features
                ]
                matrix = np.column_stack([matrix, *buckets])
            r = residual(matrix, y)
            diagnoses.append([date, label, np.corrcoef(r, rowvar=False)[0, 1]])
        for field in ["T20", "N20"]:
            buckets = pd.qcut(x[field].rank(method="first"), 5, labels=False)
            for q, h in x.groupby(buckets):
                peers.append(
                    [
                        date,
                        field,
                        q + 1,
                        h.future_return.mean() - x.future_return.mean(),
                        h.residual.mean(),
                    ]
                )
        groups[date] = (x, ic, x.sector.value_counts(normalize=True))
    for name in ALL:
        path = out / (name + "_net")
        eq = read(path / "equity.csv")
        pos = read(path / "positions.csv")
        tr = read(path / "trades.csv")
        tar = read(path / "targets.csv")
        flows = read(
            path / "distributions.csv",
            ["record_date", "ex_date", "pay_date", "list_date"],
        )
        issues = read(path / "execution_issues.csv")
        audit = audit_ledger(eq, tr, pos, 1e6, distributions=flows)
        assert (
            audit["passed"] and eq.cash.min() >= -1e-6 and eq.receivable.min() >= -1e-6
        )
        assert pd.DatetimeIndex(eq.trade_date).equals(levels.index)
        assert (
            tar.trade_date.nunique() == 192
            and tar.groupby("trade_date").size().eq(20).all()
        )
        act = issues[issues.side.isin(["VALUATION", "CORPORATE_ACTION"])].copy()
        warnings.append(act.assign(name=name))
        exp = pos.merge(
            em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
        )
        cross = exp.merge(flows, on=["symbol", "ex_date"], validate="1:1")
        assert len(exp) == len(cross), name
        np.testing.assert_allclose(
            cross.cash_delta, cross.prior_shares * cross.dividend, rtol=0, atol=0.0051
        )
        np.testing.assert_allclose(
            cross.share_delta, cross.prior_shares * cross.bonus, rtol=0, atol=0.5001
        )
        attributed = flows.merge(events, on=["symbol", "ex_date"], validate="1:1")
        assert len(attributed) == len(flows)
        if stage == "final":
            verified = read(
                DEST / "full_events.csv",
                ["record_date", "ex_date", "pay_date", "list_date"],
            )
            verified = flows.merge(verified, on=["symbol", "ex_date"], validate="1:1")
            assert (
                len(verified) == len(flows)
                and not verified.source.eq("provisional").any()
            )
            assert verified.record_date_x.eq(verified.record_date_y).all()
            assert (
                verified.pay_date_x.eq(verified.pay_date_y) | verified.dividend.eq(0)
            ).all()
            assert (
                verified.list_date_x.eq(verified.list_date_y) | verified.bonus.eq(0)
            ).all()
            np.testing.assert_allclose(
                verified.cash_delta,
                verified.dividend * verified.prior_shares,
                rtol=0,
                atol=0.0051,
            )
            np.testing.assert_allclose(
                verified.share_delta,
                verified.bonus * verified.prior_shares,
                rtol=0,
                atol=0.5001,
            )
            attributed = verified
            assert not act.side.eq("VALUATION").any()
            for ev in act.itertuples():
                if (ev.symbol, str(ev.trade_date.date())) in {
                    ("600436.SH", "2013-07-01"),
                    ("600743.SH", "2016-07-21"),
                }:
                    continue
                ex = {
                    "000617.SZ": "2010-08-24",
                    "000950.SZ": "2011-04-15",
                    "600315.SH": "2011-04-29",
                }[ev.symbol]
                hit = verified[(verified.symbol == ev.symbol) & verified.ex_date.eq(ex)]
                assert len(hit) == 1 and np.isclose(
                    ev.previous_close - ev.exchange_preclose, hit.dividend.iloc[0]
                )
        attributed.to_csv(path / "flow_sources.csv", index=False)
        (path / "audit.json").write_text(
            json.dumps(audit, indent=2, default=str), encoding="utf8"
        )
        checks.append(
            dict(
                name=name,
                trades=len(tr),
                stale=(act.side == "VALUATION").sum(),
                actions=(act.side == "CORPORATE_ACTION").sum(),
                **attributed.source.value_counts().to_dict(),
            )
        )
        levels[name] = eq.equity.to_numpy() / 1e6
        if name == "T20":
            np.testing.assert_allclose(
                levels[name], previous.LowTurn, atol=1e-10, rtol=0
            )
        actual_groups = dict(list(pos.groupby("trade_date")))
        targets = tar.groupby("trade_date").symbol.agg(list)
        slip = tr.gross / np.where(tr.side.eq("BUY"), 1.0005, 0.9995) * 0.0005
        daily = (
            tr.assign(cost=slip + tr.fee + tr.tax)
            .groupby("trade_date")[["gross", "cost"]]
            .sum()
            .reindex(levels.index, fill_value=0)
            .div(levels[name].shift() * 1e6, axis=0)
        )
        for date, (x, ic, share) in groups.items():
            h = x.loc[targets[date]]
            start = levels.index[levels.index.get_loc(date) + 1]
            end = x.exit.iloc[0]
            month = end.to_period("M")
            actual = actual_groups[start].set_index("symbol").market_value
            w = actual / actual.sum()
            weights = w.groupby(x.sector.reindex(w.index).fillna("Out")).sum()
            gap = weights.sub(share, fill_value=0)
            aligned = w.reindex(x.index).fillna(0)
            ws = aligned / aligned.sum()
            net = levels.at[end, name] / levels.at[date, name] - 1
            bench = levels.at[end, "H00905"] / levels.at[date, "H00905"] - 1
            top = h.future_return.mean() - x.future_return.mean()
            contributions = h[
                ["industry_ret", "size_ret", "vol_ret", "residual"]
            ].mean()
            assert np.isclose(contributions.sum(), top)
            if name == "T20":
                delta = (
                    h.dropna(subset=["future_return"])
                    .sector.value_counts(normalize=True)
                    .sub(
                        x.dropna(subset=["future_return"]).sector.value_counts(
                            normalize=True
                        ),
                        fill_value=0,
                    )
                )
                effect = delta * (
                    x.groupby("sector").future_return.mean() - x.future_return.mean()
                )
                assert np.isclose(effect.sum(), contributions.industry_ret)
                sectors.extend(
                    [str(month), stock, v] for stock, v in effect.dropna().items()
                )
            trades = daily.loc[start:end].sum()
            samples.append(
                dict(
                    name=name,
                    month=str(month),
                    year=end.year,
                    regime=modes[month],
                    net=net,
                    bench=bench,
                    ic=ic[name],
                    top=top,
                    other=net - bench - top,
                    excess=net - bench,
                    turnover=trades.gross / 2,
                    cost=trades.cost,
                    industry_distance=gap.abs().sum() / 2,
                    vol=ws.dot(x.vol),
                    size=ws.dot(x["size"]),
                    coverage=aligned.sum(),
                    n_obs=h.future_return.count(),
                    **contributions.to_dict(),
                )
            )
    levels.to_csv(out / "daily_nav.csv")
    pd.concat(warnings).to_csv(out / "issues.csv", index=False)
    check = pd.DataFrame(checks).fillna(0)
    check.to_csv(out / "audit.csv", index=False)
    print(check.to_string(index=False))
    diag = pd.DataFrame(diagnoses, columns=["date", "control", "partial"])
    diag.to_csv(out / "partial_month.csv", index=False)
    pd.DataFrame(
        [
            dict(control=k, **hac_mean_summary(v.partial, lags=3))
            for k, v in diag.groupby("control")
        ]
    ).to_csv(out / "partial.csv", index=False)
    pd.DataFrame(
        peers, columns=["date", "name", "quintile", "excess", "residual"]
    ).to_csv(out / "quintiles.csv", index=False)
    pd.DataFrame(sectors, columns=["month", "sector", "contribution"]).to_csv(
        out / "sectors.csv", index=False
    )
    frame = pd.DataFrame(samples)
    frame.to_csv(out / "monthly.csv", index=False)
    measures(out, levels, frame)


def measures(out, levels, frame):
    metrics = []
    pairs = []
    attr = []
    rets = levels.pct_change().iloc[1:]
    annual = (1 + rets).groupby(rets.index.year).prod() - 1
    annual.to_csv(out / "annual.csv")
    monthly = levels.groupby(levels.index.to_period("M")).last().pct_change().iloc[1:]
    monthly.to_csv(out / "returns.csv")
    win = (1 + monthly).rolling(36).apply(np.prod, raw=True).dropna()
    win.to_csv(out / "rolling_growth.csv")
    for label, lo, hi in [
        ("full", 2010, 2025),
        ("early", 2010, 2015),
        ("middle", 2016, 2021),
        ("late", 2022, 2025),
        ("since2013", 2013, 2025),
        ("since2014", 2014, 2025),
    ]:
        months = monthly[(monthly.index.year >= lo) & (monthly.index.year <= hi)]
        daily = rets[(rets.index.year >= lo) & (rets.index.year <= hi)]
        growth = (1 + daily).cumprod()
        total = growth.iloc[-1] ** (1 / (hi - lo + 1)) - 1
        for name in ALL:
            active = daily[name] - daily.H00905
            v = frame[frame.name.eq(name) & frame.year.between(lo, hi)]
            np.testing.assert_allclose(v.net, months[name], atol=1e-11)
            stats = (
                v[
                    [
                        "industry_distance",
                        "size",
                        "vol",
                        "coverage",
                        "ic",
                        "top",
                        "residual",
                        "cost",
                        "turnover",
                    ]
                ]
                .mean()
                .to_dict()
            )
            metrics.append(
                dict(
                    period=label,
                    name=name,
                    cagr=total[name],
                    gap=total[name] - total.H00905,
                    dd=(growth[name] / growth[name].cummax().clip(lower=1) - 1).min(),
                    ir=active.mean() / active.std() * np.sqrt(252),
                    wins=sum(annual.loc[lo:hi, name] > annual.loc[lo:hi, "H00905"]),
                    **stats,
                )
            )
            diff = months[name] - months.T20
            if name != "T20":
                pairs.append(
                    dict(
                        period=label,
                        name=name,
                        comparison="T20",
                        delta=total[name] - total.T20,
                        wins=(diff > 0).sum(),
                        **hac_mean_summary(diff, lags=3),
                    )
                )
            for col in ["ic", "top", "residual", "excess"]:
                pairs.append(
                    dict(
                        period=label,
                        name=name,
                        comparison=col,
                        **hac_mean_summary(v[col], lags=3),
                    )
                )

            # Annual arithmetic contributions, with compounding within each calendar year.
            for year, y in v.groupby("year") if label == "full" else []:
                link = (1 + y.net).cumprod().shift(fill_value=1) * (1 + y.bench).iloc[
                    ::-1
                ].cumprod().shift(fill_value=1).iloc[::-1]
                vals = (
                    y[["industry_ret", "size_ret", "vol_ret", "residual", "other"]]
                    .mul(link, axis=0)
                    .sum()
                )
                np.testing.assert_allclose(
                    vals.sum(),
                    annual.at[year, name] - annual.at[year, "H00905"],
                    atol=1e-9,
                )
                attr.append(
                    dict(year=year, name=name, total=vals.sum(), **vals.to_dict())
                )
    pd.DataFrame(attr).to_csv(out / "attribution.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
    tab = pd.DataFrame(metrics)
    tab.to_csv(out / "summary.csv", index=False)
    print(
        tab[tab.period == "full"][
            ["name", "cagr", "dd", "ic", "ir", "size", "vol", "industry_distance"]
        ]
        .round(4)
        .to_string(index=False)
    )
    frame.groupby(["name", "regime"])[
        ["excess", "industry_ret", "size_ret", "vol_ret", "residual", "other", "ic"]
    ].mean().to_csv(out / "regimes.csv")


if __name__ == "__main__" and cmd == "report":
    analyse(sys.argv[2])
