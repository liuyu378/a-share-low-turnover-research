"""Expanding selection over previously walk-forward-scored candidates."""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports/generated"
A = R / "long_controls_v1"
L = R / "lowturn_v1"
H = R / "t20_holdout"
OUT = R / "nested_v1"
OUT.mkdir(exist_ok=True)
WINDOWS = ["T5", "T10", "T20", "T40", "T60", "T120"]


def select():
    folds = pd.read_csv(A / "folds.csv")
    assert folds.year.tolist() == list(range(2010, 2026))
    assert (folds.validation_last < folds.first_signal).all() and (
        folds.train_last < folds.validation_last
    ).all()

    def read(folder):
        return pd.read_csv(
            folder / "final/daily_nav.csv", index_col=0, parse_dates=True
        )

    a, l = read(A), read(L)
    assert a.index.equals(l.index)
    np.testing.assert_allclose(a.LowTurn, l.T20)
    np.testing.assert_allclose(a.H00905, l.H00905)
    nav = a.drop(columns="LowTurn").join(l[WINDOWS])
    monthly = (
        nav.groupby(nav.index.to_period("M"))
        .last()
        .pct_change(fill_method=None)
        .iloc[1:]
    )
    excess = monthly.drop(columns="H00905").sub(monthly.H00905, axis=0)
    assert excess.shape == (192, 15) and excess.notna().all().all()
    rows = []
    for year in range(2016, 2027):
        hist = excess[excess.index < pd.Period(f"{year - 1}-12")]
        assert len(hist) == (year - 2010) * 12 - 1
        ir = hist.mean() / hist.std() * np.sqrt(12)
        name = ir.sort_index().idxmax()
        rows.append(
            dict(
                year=year,
                last=str(hist.index[-1]),
                months=len(hist),
                winner=name,
                **ir.to_dict(),
            )
        )
    plan = pd.DataFrame(rows).set_index("year")
    plan.to_csv(OUT / "selection.csv")
    print(plan.winner.to_dict())
    return plan, nav


def extension():
    scores = pd.read_parquet(H / "scores.parquet")
    data = pd.concat(
        [
            pd.read_parquet(
                f,
                columns=[
                    "symbol",
                    "trade_date",
                    "amount",
                    "volume",
                    "turnover_rate",
                    "is_suspended",
                    "high",
                    "low",
                ],
            )
            for f in sorted((H / "daily").glob("*.parquet"))
        ],
        ignore_index=True,
    )
    avg = data.amount / data.volume.where(data.volume > 0)
    data.loc[
        data.is_suspended | (avg < data.low - 0.011) | (avg > data.high + 0.011),
        "turnover_rate",
    ] = np.nan
    wide = data.pivot(index="trade_date", columns="symbol", values="turnover_rate")
    for w in (20, 40):
        avg = wide.rolling(w, min_periods=int(w * 0.75)).mean()
        v = avg.stack(future_stack=True).reindex(
            pd.MultiIndex.from_frame(scores[["trade_date", "symbol"]])
        )
        rank = -v.groupby(level=0).rank(pct=True).fillna(0.5).to_numpy()
        if w == 20:
            np.testing.assert_allclose(rank, scores.T20, atol=0.005)
        else:
            scores["T40"] = rank
    return scores


def supplement():
    from fetch_04_income import download_terms
    from fetch_turn_holdout import bars

    missing = set()
    for name in ("RidgeLiq", "LowTurn"):
        pos = pd.read_csv(A / "final" / f"{name}_net/positions.csv")
        missing.update(pos[pos.trade_date == "2025-12-31"].symbol)
    missing = {s for s in missing if not (H / "daily" / f"{s}.parquet").exists()}
    x = extension()
    stocks = set(
        x[x.groupby("trade_date").T40.rank(ascending=False, method="min") <= 31].symbol
    )
    print("tails", missing, flush=True)
    bars(sorted(missing))
    download_terms({(s, "2026") for s in stocks | missing}, H / "bs")


def replay(plan, nav):
    import study_long_controls as old
    import study_turn_holdout as ext
    from check_lowturn_inference import hac

    keys = old.KEYS
    x = pd.read_parquet(A / "scores.parquet").merge(
        pd.read_parquet(L / "scores.parquet", columns=keys + WINDOWS),
        on=keys,
        validate="1:1",
    )
    x = x[x.exit.dt.year >= 2016].copy()
    y = extension()
    assert plan.loc[2026, "winner"] == "T40"
    y["Nested"] = y.T40
    x["Nested"] = np.nan
    for year, r in plan.loc[:2025].iterrows():
        mask = x.exit.dt.year == year
        x.loc[mask, "Nested"] = x.loc[mask, r.winner]
    cols = keys + ["T20", "Nested"]
    scores = (
        pd.concat([x[cols], y[cols]], ignore_index=True)
        .replace({"symbol": {"300114.SZ": "302132.SZ"}})
        .assign(in_universe=True)
    )
    assert (
        not scores.duplicated(keys).any()
        and scores.notna().all().all()
        and scores.trade_date.nunique() == 131
    )
    start = scores.trade_date.min()
    names = ["T20", "Nested"]
    needed = scores[
        scores.groupby("trade_date")[names]
        .rank(ascending=False, method="min")
        .min(axis=1)
        <= 31
    ].symbol.unique()
    ds = nav.index[nav.index >= start]
    chunks = []
    for yr in range(2015, 2026):
        df = pd.read_parquet(old.DATA / f"{yr}.parquet", columns=old.FIELDS)
        if yr >= 2018:
            switch = df.trade_date < "2025-02-17"
            df = df[
                ~(
                    (df.symbol == "302132.SZ") & switch
                    | (df.symbol == "300114.SZ") & ~switch
                )
            ].copy()
            df.loc[df.symbol == "300114.SZ", "symbol"] = "302132.SZ"
        chunks.append(
            df[
                (df.trade_date >= start)
                & (df.symbol.isin(needed) | df.trade_date.isin(scores.trade_date))
            ]
        )
    old.OUT = L
    market = old.extend_marks(pd.concat(chunks, ignore_index=True), ds)
    market = market[market.trade_date >= start]
    m = pd.read_parquet(H / "market.parquet")
    extra = set(needed) - set(m.symbol)
    for s in sorted(extra):
        f = H / "daily" / f"{s}.parquet"
        if f.exists():
            raw = pd.read_parquet(f)
            tmp = old.prepare_price_panel(
                raw,
                pd.DatetimeIndex(
                    pd.read_parquet(H / "cal.parquet")
                    .query("is_trading_day")
                    .trade_date
                ),
                pd.read_parquet(H / "basic.parquet"),
            )
            tmp["is_usable_market_data"] = ~tmp.amount_outside_price_range
            m = pd.concat([m, tmp[old.FIELDS]])
    market = pd.concat([market, m[m.trade_date > ext.start]], ignore_index=True)
    bs, em = ext.events()
    dates = ["ex_date", "record_date", "pay_date", "list_date"]
    events = pd.concat(
        [pd.read_csv(R / "turn_fund_v1/full_events.csv", parse_dates=dates), bs],
        ignore_index=True,
    )
    em = pd.concat([pd.read_csv(L / "em.csv", parse_dates=dates[:2]), em])
    level = pd.concat(
        [
            nav.H00905.loc[start:] / nav.H00905.loc[start],
            (ext.idx / ext.idx.iloc[0]).iloc[1:]
            * (nav.H00905.iloc[-1] / nav.H00905.loc[start]),
        ]
    )
    assert level.index.equals(pd.DatetimeIndex(sorted(market.trade_date.unique())))
    path = OUT / pd.Timestamp.now().strftime("run_%Y%m%d_%H%M%S")
    path.mkdir()
    print(path.name, flush=True)
    levels = level.to_frame("H00905")
    for name in names:
        spec = old.cash.StrategySpec(
            {name: 1.0}, top_n=20, exit_rank=30, max_weight=0.05
        )
        old.cash.account(name, "net", scores, market, events, spec=spec, out=path)
        folder = path / (name + "_net")

        def read(k, folder=folder):
            return pd.read_csv(folder / (k + ".csv"), parse_dates=["trade_date"])

        eq, tr, pos, tar, issues = [
            read(k)
            for k in ["equity", "trades", "positions", "targets", "execution_issues"]
        ]
        flows = pd.read_csv(folder / "distributions.csv", parse_dates=dates)
        assert (
            old.audit_ledger(eq, tr, pos, 1e6, distributions=flows)["passed"]
            and eq.cash.min() >= -1e-6
        )
        assert (
            tar.trade_date.nunique() == 131
            and tar.groupby("trade_date").size().eq(20).all()
        )
        assert not issues.side.eq("VALUATION").any()
        cross = pos.merge(
            em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
        )
        check = cross.merge(flows, on=["symbol", "ex_date"], validate="1:1")
        print("em,checked,flows", len(cross), len(check), len(flows))
        assert len(check) == len(cross)
        np.testing.assert_allclose(
            check.cash_delta, check.prior_shares * check.dividend, atol=0.0051, rtol=0
        )
        np.testing.assert_allclose(
            check.share_delta, check.prior_shares * check.bonus, atol=0.5001, rtol=0
        )
        levels[name] = eq.set_index("trade_date").equity / 1e6
    assert levels.notna().all().all()
    levels.to_csv(path / "nav.csv")
    monthly = levels.groupby(levels.index.to_period("M")).last().pct_change().iloc[1:]
    monthly.to_csv(path / "monthly.csv")
    annual = (1 + monthly).groupby(monthly.index.year).prod() - 1
    annual = annual.join(plan.winner)
    annual.to_csv(path / "annual.csv")
    print(annual.round(4))
    for n in [120, 131]:
        v = levels.loc[: monthly.index[n - 1].end_time]
        ret = monthly.iloc[:n]
        print(
            n,
            "cagr,dd",
            pd.concat(
                [v.iloc[-1] ** (12 / n) - 1, (v / v.cummax() - 1).min()], axis=1
            ).round(5),
        )
        for k in ["H00905", "T20"]:
            print(k, np.round(hac(ret.Nested - ret[k]), 5))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "supplement", "replay"])
    stage = parser.parse_args().stage
    if stage == "select":
        select()
    elif stage == "supplement":
        supplement()
    else:
        replay(*select())
