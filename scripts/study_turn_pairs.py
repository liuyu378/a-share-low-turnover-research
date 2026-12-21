"""Exploratory deciles, matching and blocked randomization for the frozen T20 study."""

from pathlib import Path

import numpy as np
import pandas as pd
from check_lowturn_inference import hac
from scipy.optimize import linear_sum_assignment

R = Path(__file__).resolve().parents[1] / "reports/generated"
L = R / "lowturn_v1"
F = R / "turn_fund_v1"
O = R / "turn_decile_match"
O.mkdir(exist_ok=True)
keys = ["trade_date", "symbol"]
cols = ["bp", "ep", "roe", "cashgap", "roe_ttm", "dy"]
names = ["size", "vol"] + cols


def study():
    d = pd.read_parquet(L / "panel.parquet").merge(
        pd.read_parquet(F / "features.parquet"), on=keys, validate="1:1"
    )
    assert len(d) == 87187
    tar = pd.read_csv(L / "final/T20_net/targets.csv", parse_dates=["trade_date"])
    groups = tar.groupby("trade_date")
    rows = []
    pair = []
    controls = []
    rng = np.random.default_rng(20261221)
    draws = np.zeros((10000, 2))
    count = 0
    for date, x in d.groupby("trade_date"):
        x = x.sort_values("symbol").reset_index(drop=True)
        x.symbol = x.symbol.replace({"300114.SZ": "302132.SZ"})
        t = groups.get_group(date).copy()
        a = pd.Index(x.symbol).get_indexer(t.symbol)
        assert len(a) == 20 and min(a) >= 0 and x.symbol.is_unique
        b = np.setdiff1d(np.arange(len(x)), a)
        z = x[["size", "vol"]].join(x[cols].rank(pct=True).fillna(0.5))
        dec = pd.qcut(x.T20.rank(ascending=False, method="first"), 10, labels=False) + 1
        same = (x.sector.values[a, None] == x.sector.values[b]) & (
            x.sector.values[a, None] != "Unknown"
        )
        diff = z.values[a, None, :] - z.values[b]
        dist = diff**2
        fund = dist[:, :, 2:].mean(axis=2)
        for limit in [0.10, 0.15, 0.20]:
            eligible = (
                same & (abs(diff[:, :, :2]).max(axis=2) <= limit) & (fund <= 0.25**2)
            )
            cost = dist[:, :, :2].sum(axis=2) + fund
            i, j = linear_sum_assignment(
                np.c_[np.where(eligible, cost, 100.0), np.full((20, 20), 10.0)]
            )
            use = j < len(b)
            left = a[i[use]]
            right = b[j[use]]
            if limit == 0.15:
                t.loc[t.index[i[use]], "symbol"] = x.symbol.values[right]
                assert t.symbol.is_unique
                controls.append(t)
            pair.append((date, limit, left, right, z.values[left] - z.values[right]))
        valid = x.future_return.notna()
        y = x.future_return.values
        X = np.column_stack([pd.get_dummies(x.sector, dtype=float), z])
        res = y - X @ np.linalg.lstsq(X[valid], y[valid], rcond=None)[0]
        x["adjusted"] = res
        # Pairwise random portfolios: keep unmatched slots and use a persistent
        # coin per original stock for six months. Missing pairs cancel on both sides.
        if (len(controls) - 1) % 6 == 0:
            coins = {}
        _, _, u, v, _ = pair[-2]
        use = valid.values[u] & valid.values[v]
        u, v = u[use], v[use]
        if len(u):
            for sym in x.symbol.values[u]:
                if sym not in coins:
                    coins[sym] = rng.integers(0, 2, 10000)
            flip = np.column_stack([coins[sym] for sym in x.symbol.values[u]])
            delta = np.column_stack((y[u] - y[v], res[u] - res[v]))
            draws += flip @ delta / len(u)
            count += 1
        x["relative"] = y - np.nanmean(y)
        for k, g in x.groupby(dec):
            rows.append(
                [
                    date,
                    str(x.exit.iloc[0].to_period("M")),
                    k,
                    len(g),
                    g.future_return.count(),
                    g.future_return.mean(),
                    g.relative.mean(),
                    g.adjusted.mean(),
                ]
            )
        for n in range(-3, 0):
            _, lim, l, r, gaps = pair[n]
            ok = valid.values[l] & valid.values[r]
            pair[n] = dict(
                date=date,
                limit=lim,
                matched=len(l),
                valid=ok.sum(),
                **{
                    k: np.nanmean(x[k].values[l[ok]] - x[k].values[r[ok]])
                    if ok.any()
                    else np.nan
                    for k in ["future_return", "adjusted", "T20"]
                },
                **{k: gaps[:, j].sum() for j, k in enumerate(names)},
            )
    pd.concat(controls).to_csv(O / "control.csv", index=False)
    g = pd.DataFrame(
        rows,
        columns=[
            "date",
            "month",
            "decile",
            "n",
            "valid",
            "raw",
            "relative",
            "adjusted",
        ],
    )
    g.to_csv(O / "groups.csv", index=False)
    q = pd.DataFrame(pair)
    q.to_csv(O / "pairs.csv", index=False)
    print(g.groupby("decile")[["raw", "relative", "adjusted"]].mean().mul(100).round(3))
    out = {}
    for k in ["relative", "adjusted"]:
        v = g.pivot(index="date", columns="decile", values=k)
        out[k + "_low"] = v[1]
        out[k + "_high_drag"] = -v[10]
        out[k + "_spread"] = v[1] - v[10]
        out[k + "_low_minus_drag"] = v[1] + v[10]
    for limit, frame in q.groupby("limit"):
        print(
            limit,
            frame.matched.sum(),
            frame.valid.sum(),
            (frame[names].sum() / frame.matched.sum()).round(3).values,
        )
        for k in ["future_return", "adjusted"]:
            out[f"{limit}_{k}"] = frame.set_index("date")[k]
    stats(pd.DataFrame(out), "diagnostics")
    pd.DataFrame(draws / count, columns=["gross_gap", "residual_gap"]).to_csv(
        O / "random_gaps.csv", index=False
    )


def stats(x, name):
    rng = np.random.default_rng(20261220)
    results = []
    for period, d in [("full", x), ("early", x.iloc[:96]), ("late", x.iloc[96:])]:
        for block in [3, 6, 12]:
            # One swap for all pairs within each block preserves market co-movement.
            sign = rng.choice([-1.0, 1.0], size=(10000, len(d) // block))
            sums = np.nansum(d.values.reshape(-1, block, len(d.columns)), axis=1)
            sim = sign @ sums / d.count().values
            for j, k in enumerate(d):
                mean, _se, lo, hi, t, p = hac(d[k])
                prob = (1 + np.sum(abs(sim[:, j]) >= abs(mean) - 1e-14)) / 10001
                results.append(
                    [period, block, k, d[k].count(), mean, lo, hi, t, p, prob]
                )
    table = pd.DataFrame(
        results,
        columns=[
            "period",
            "block",
            "metric",
            "months",
            "mean",
            "lo",
            "hi",
            "t",
            "p",
            "swap_p",
        ],
    )
    table.to_csv(O / (name + ".csv"), index=False)
    print(table.query("period=='full' and block==6").round(5).to_string(index=False))


def replay():
    import study_long_controls as old

    old.OUT = L
    control = pd.read_csv(O / "control.csv", parse_dates=["trade_date"])
    needed = control.groupby("symbol").trade_date.agg(["min", "max"])
    ds = old.dates()
    ds = ds[ds >= old.START]
    chunks = []
    for year in range(2009, 2026):
        df = pd.read_parquet(old.DATA / f"{year}.parquet", columns=old.FIELDS)
        if year >= 2018:
            switch = df.trade_date < "2025-02-17"
            df = df[
                ~(
                    (df.symbol == "302132.SZ") & switch
                    | (df.symbol == "300114.SZ") & ~switch
                )
            ].copy()
            df.loc[df.symbol == "300114.SZ", "symbol"] = "302132.SZ"
        keep = df.trade_date.ge(df.symbol.map(needed["min"]))
        chunks.append(df[keep & (df.trade_date >= old.START)])
    market = old.extend_marks(pd.concat(chunks, ignore_index=True), ds)
    market = market[market.trade_date >= old.START]
    events = pd.read_csv(
        O / "events.csv" if (O / "events.csv").exists() else F / "full_events.csv",
        parse_dates=["record_date", "ex_date", "pay_date", "list_date"],
    )
    sim = old.cash.run_backtest(
        market,
        control,
        old.cash.BacktestConfig(**old.cash.META["fees"]["net"]),
        distributions=events,
    )
    for k in ["equity", "positions", "trades", "execution_issues", "distributions"]:
        getattr(sim, k).to_csv(O / (k + ".csv"), index=False)
    assert old.audit_ledger(
        sim.equity, sim.trades, sim.positions, 1e6, distributions=sim.distributions
    )["passed"]
    issues = sim.execution_issues
    print(
        issues[issues.side.isin(["CORPORATE_ACTION", "VALUATION"])]
        .groupby(["side", "symbol"])
        .size()
        .head(20)
    )
    src = sim.distributions.merge(events, on=["ex_date", "symbol"], validate="1:1")
    print(src.source.value_counts())
    levels = pd.read_csv(L / "final/daily_nav.csv", index_col=0, parse_dates=True)[
        ["T20", "H00905"]
    ]
    levels["control"] = sim.equity.set_index("trade_date").equity / 1e6
    assert levels.notna().all().all()
    levels.to_csv(O / "nav.csv")
    print(levels.iloc[-1] ** (1 / 16) - 1)
    m = levels.groupby(levels.index.to_period("M")).last().pct_change().iloc[1:]
    stats(pd.DataFrame({"net": m.T20 - m.control}), "net")


def terms():
    """Update the local distribution cache for matched holdings before final replay."""
    import shutil

    import study_long_controls as old
    from fetch_04_income import download_terms

    old.OUT = O
    shutil.copyfile(L / "seed.csv", O / "seed.csv")
    d = pd.read_csv(O / "distributions.csv")
    i = pd.read_csv(O / "execution_issues.csv").query("side=='CORPORATE_ACTION'")
    download_terms(
        set(zip(d.symbol, d.ex_date.str[:4]))
        | set(zip(i.symbol, i.trade_date.str[:4])),
        old.RAW / "bs",
    )
    old.full_events()
    shutil.copyfile(O / "full_events.csv", O / "events.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["study", "replay", "terms"])
    {"study": study, "replay": replay, "terms": terms}[parser.parse_args().stage]()
