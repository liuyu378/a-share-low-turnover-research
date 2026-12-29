"""Expanded walk-forward controls. Each output tree is separate from frozen studies."""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml
from fetch_long_controls import OLD, RAW, ROOT, members
from run_ablation_sizes import (
    FEATURE_SETS,
    FROZEN,
    KEYS,
    MODELS,
    REPORTS,
    cash,
    fit_regressor,
    hac_mean_summary,
    monthly_panel,
    yearly_split,
)
from study_simple_controls import (
    ALL,
    LINEAR,
    ML,
    RULES,
    RidgeRegressor,
    information_coefficient,
)

from quant_lab.backtest.audit import audit_ledger
from quant_lab.data.research_prices import prepare_price_panel
from quant_lab.factors.overnight import build_month_end, overnight_pairs
from quant_lab.research.overnight_training import add_features

OUT = ROOT / "reports/generated/long_controls_v1"
DATA = ROOT / "data/processed/long_controls"
LATER = ROOT / "data/processed/baostock_zz500_daily.parquet"
START = pd.Timestamp("2009-12-31")
LAST = pd.Timestamp("2025-12-31")
FIELDS = [
    "trade_date",
    "symbol",
    "open",
    "close",
    "preclose",
    "is_st",
    "listing_age_sessions",
    "is_st_known",
    "is_suspended",
    "is_suspended_known",
    "is_limit_up",
    "is_limit_down",
    "limit_status_known",
    "is_usable_market_data",
    "up_limit",
    "down_limit",
]
RESEARCH = FIELDS + [
    "adj_open",
    "adj_close",
    "in_zz500",
    "amount_outside_price_range",
    "research_segment",
    "turnover_rate",
    "amount",
]
for folder in [OUT, DATA]:
    folder.mkdir(parents=True, exist_ok=True)


def dates():
    both = pd.concat(
        [
            pd.read_parquet(f)
            for f in [RAW / "calendar.parquet", OLD / "trade_calendar.parquet"]
        ]
    )
    return pd.DatetimeIndex(both.loc[both.is_trading_day, "trade_date"]).sort_values()


def tri():
    idx = dates()
    early = pd.read_csv(RAW / "benchmark/tri.csv", index_col=0, parse_dates=True).close
    late = pd.DataFrame(
        json.loads(
            (ROOT / "data/raw/overnight_ml_income/H00905.json").read_text(
                encoding="utf8"
            )
        )["data"]
    )
    middle = pd.DataFrame(
        json.loads(
            (ROOT / "data/raw/overnight04_income/H00905.json").read_text(
                encoding="utf8"
            )
        )["data"]
    )

    def series(df):
        return (
            df.set_index(pd.to_datetime(df.tradeDate, format="%Y%m%d"))
            .close.astype(float)
            .sort_index()
        )

    levels = early
    for other in [series(middle), series(late)]:
        overlap = levels.index.intersection(other.index)
        assert len(overlap) > 100
        np.testing.assert_allclose(
            levels.loc[overlap], other.loc[overlap], rtol=0.00001
        )
        levels = levels.combine_first(other)
    levels = levels.loc[idx]
    assert levels.gt(0).all() and levels.index.is_unique and levels.index.equals(idx)
    levels.to_csv(OUT / "H00905.csv")
    return levels


def raw_daily(file):
    d = pd.read_parquet(file).rename(
        columns={"date": "trade_date", "turn": "turnover_rate"}
    )
    d["trade_date"] = pd.to_datetime(d.trade_date)
    d["symbol"] = file.stem
    for k in [
        "open",
        "high",
        "low",
        "close",
        "preclose",
        "volume",
        "amount",
        "turnover_rate",
    ]:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    for name, key, value in [
        ("is_suspended", "tradestatus", "0"),
        ("is_st", "isST", "1"),
    ]:
        d[name] = d[key].eq(value)
        d[name + "_known"] = d[key].isin(["0", "1"])
    return d.drop(columns=["isST", "tradestatus"])


def build():
    calendar = dates()
    hist = members()
    files = sorted((RAW / "daily").glob("*.parquet"))
    missing = set(hist.symbol) - {f.stem for f in files}
    print("missing", sorted(missing))
    basics = pd.read_parquet(OLD / "stock_basic.parquet")
    ids = pd.MultiIndex.from_frame(hist[["signal", "symbol"]])
    assert hist.signal.nunique() == 130 and ids.is_unique
    parts = []
    for low in range(0, len(files), 125):
        batch = pd.concat(
            [raw_daily(f) for f in files[low : low + 125]], ignore_index=True
        )
        batch = batch.loc[batch.trade_date < "2018-01-01"].assign(
            up_limit=np.nan, down_limit=np.nan
        )
        px = prepare_price_panel(batch, calendar, basics)
        px["in_zz500"] = pd.MultiIndex.from_frame(px[KEYS]).isin(ids)
        px["is_usable_market_data"] = ~px.amount_outside_price_range
        parts.append(px[RESEARCH])
        print(low, len(px))
    df = pd.concat(parts, ignore_index=True)
    del parts
    observed = df[df.in_zz500]
    gaps = hist[~ids.isin(pd.MultiIndex.from_frame(observed[KEYS]))]
    gaps.to_csv(OUT / "membership_gaps.csv", index=False)
    print("gaps", len(gaps), gaps.symbol.unique()[:40])
    assert not df.duplicated(KEYS).any()
    for y, part in df.groupby(df.trade_date.dt.year):
        part.sort_values(KEYS).to_parquet(DATA / f"{y}.parquet", index=False)


def recent():
    for year in range(2018, 2026):
        market = pd.read_parquet(
            LATER,
            columns=RESEARCH,
            filters=[
                ("trade_date", ">=", pd.Timestamp(year, 1, 1)),
                ("trade_date", "<=", pd.Timestamp(year, 12, 31)),
            ],
        )
        receipt = market.symbol.str.startswith("689")
        if receipt.any():
            fix = cash.derive_open_limit_flags(market.loc[receipt])
            for col in [
                "up_limit",
                "down_limit",
                "is_limit_up",
                "is_limit_down",
                "limit_status_known",
            ]:
                market.loc[receipt, col] = fix[col]
        market.to_parquet(DATA / f"{year}.parquet", index=False)


def sample(year, benchmark):
    sessions = dates()
    months = sessions.to_series().groupby(sessions.to_period("M")).max()
    ends = months[
        (months.dt.year == year) & (months >= "2007-03-01") & (months < "2025-12-01")
    ]
    stop = months[ends.index[-1] + 1]
    begin = sessions[max(0, sessions.get_loc(ends.iloc[0]) - 145)]
    window = sessions[(sessions >= begin) & (sessions <= stop)]
    market = pd.concat(
        [
            pd.read_parquet(
                DATA / f"{y}.parquet",
                filters=[("trade_date", ">=", begin), ("trade_date", "<=", stop)],
            )
            for y in range(begin.year, stop.year + 1)
        ],
        ignore_index=True,
    )
    if begin.year <= 2017 <= stop.year and stop.year >= 2018:
        # Adjusted prices have arbitrary starting units. Align only continuous histories.
        last = sessions[sessions.year == 2017][-1]
        first = sessions[sessions.year == 2018][0]
        a = market[market.trade_date == last].set_index("symbol")
        b = market[market.trade_date == first].set_index("symbol")
        scale = a.adj_close / b.preclose
        scale = scale[(scale > 0) & np.isfinite(scale)]
        mask = market.trade_date.ge(first)
        for col in ["adj_open", "adj_close"]:
            market.loc[mask, col] *= market.loc[mask, "symbol"].map(scale).fillna(1)
        shift = (
            a.research_segment.where(a.index.isin(scale.index), a.research_segment + 1)
            - 1
        )
        market.loc[mask, "research_segment"] += (
            market.loc[mask, "symbol"].map(shift).fillna(0).astype(int)
        )
    assert pd.DatetimeIndex(sorted(market.trade_date.unique())).equals(window)
    pairs = overnight_pairs(market, window)
    factors = pd.concat(
        [build_month_end(pairs, date) for date in ends], ignore_index=True
    )
    del pairs
    panel = monthly_panel(factors, market, window[window >= ends.iloc[0]])
    work = add_features(panel, market)
    cl = market.pivot(index="trade_date", columns="symbol", values="adj_close")
    seg = market.pivot(index="trade_date", columns="symbol", values="research_segment")
    ok = market.assign(ok=market.is_suspended_known & ~market.is_suspended).pivot(
        index="trade_date", columns="symbol", values="ok"
    )
    ret = cl.pct_change(fill_method=None).where(ok.eq(True) & seg.eq(seg.shift()))
    work["beta"] = np.nan
    for date, group in work.groupby("trade_date"):
        i = group.symbol
        daily = ret.loc[:date, i].tail(120)
        daily = daily.where(seg.loc[daily.index, i].eq(seg.loc[date, i], axis=1))
        b = benchmark.loc[daily.index]
        xm = daily - daily.mean()
        bm = daily.notna().mul(b, axis=0).where(daily.notna())
        bm = bm - bm.mean()
        beta = ((xm * bm).sum() / bm.pow(2).sum()).where(daily.count() >= 80)
        work.loc[group.index, "beta"] = beta.to_numpy()
    work.to_parquet(DATA / f"sample_{year}.parquet", index=False)
    print(
        year,
        len(work),
        work.future_return.isna().sum(),
        work.groupby("trade_date").size().min(),
        flush=True,
    )


def samples(first, last):
    bench = tri().pct_change()
    for y in range(first, last + 1):
        sample(y, bench)


if __name__ == "__main__":
    if sys.argv[1] == "recent":
        recent()
        samples(2019, 2025)
    if sys.argv[1] == "build":
        build()
        samples(2007, 2018)


def train():
    work = pd.concat(
        [pd.read_parquet(DATA / f"sample_{y}.parquet") for y in range(2007, 2026)],
        ignore_index=True,
    )
    protocol = json.loads((FROZEN / "protocol.json").read_text(encoding="utf8"))
    alphas = yaml.safe_load(
        (ROOT / "configs/ml_research.yaml").read_text(encoding="utf8")
    )["models"]["ridge"]["alphas"]
    scores = []
    meta = []
    for year in range(2010, 2026):
        fold = yearly_split(work, year)
        tr, va, te = fold.train, fold.validation, fold.test
        assert (
            tr.exit.max() < va.trade_date.min() and va.exit.max() < te.trade_date.min()
        )
        assert te.trade_date.nunique() == 12
        fit = pd.concat([tr, va], ignore_index=True)
        row = {
            "year": year,
            "train_months": tr.trade_date.nunique(),
            "train_last": tr.exit.max(),
            "validation_months": va.trade_date.nunique(),
            "validation_last": va.exit.max(),
            "fit_rows": len(fit),
            "test_rows": len(te),
            "first_signal": te.trade_date.min(),
        }
        pred = te[KEYS + ["entry", "exit", "future_return"]].copy()
        for col, name in zip(["volatility_20", "beta", "turnover_mean_20"], RULES):
            pred[name] = -te.groupby("trade_date")[col].rank(pct=True).fillna(0.5)
            row[name + "_missing"] = te[col].isna().sum()
        pred["EqualRank"] = pred[RULES[:3]].mean(axis=1)
        for name in ML:
            cols = MODELS[name]
            model, n = fit_regressor(
                tr,
                va,
                fit,
                cols,
                protocol["parameters"],
                protocol["patience"],
                protocol["seed"],
            )
            pred[name] = model.predict(te[cols])
            row[name + "_trees"] = n
        for name in LINEAR:
            cols = FEATURE_SETS[name[5:]]
            choices = []
            for alpha in alphas:
                ridge = RidgeRegressor(alpha=alpha).fit(tr[cols], tr.label)
                v = va.assign(pred=ridge.predict(va[cols]))
                ic = information_coefficient(v, "pred", "future_return").mean()
                assert np.isfinite(ic)
                choices.append((alpha, ic))
            best = max(choices, key=lambda x: (x[1], -x[0]))[0]
            row[name + "_alpha"] = best
            pred[name] = (
                RidgeRegressor(alpha=best).fit(fit[cols], fit.label).predict(te[cols])
            )
        scores.append(pred)
        meta.append(row)
        print("fit", year, len(fit), len(te), flush=True)
    pd.DataFrame(meta).to_csv(OUT / "folds.csv", index=False)
    frame = pd.concat(scores, ignore_index=True)
    assert not frame.duplicated(KEYS).any() and np.isfinite(frame[ALL]).all().all()
    assert (
        frame.trade_date.nunique() == 192
        and frame.trade_date.min() == START
        and frame.exit.max() == LAST
    )
    frame.to_parquet(OUT / "scores.parquet", index=False)
    original = pd.concat(
        [
            pd.read_parquet(REPORTS / "simple_controls_v1" / p / "scores.parquet")
            for p in ["rolling", "seen2025"]
        ]
    )
    comp = original.merge(frame, on=KEYS, validate="1:1", suffixes=("_prior", ""))
    assert len(original) == len(comp) == len(frame[frame.exit.dt.year >= 2022])
    np.testing.assert_allclose(comp.future, comp.future_return, equal_nan=True)
    for name in RULES:
        changes = 0
        for _, g in comp.groupby("trade_date"):
            a = set(g.nlargest(20, name).symbol)
            b = set(g.nlargest(20, name + "_prior").symbol)
            changes += len(a - b)
        print("prior top20 changes", name, changes)
    ic = frame.groupby("trade_date").apply(
        lambda z: (
            z[ALL + ["future_return"]].dropna().rank().corr()["future_return"][ALL]
        ),
        include_groups=False,
    )
    ic.index = pd.DatetimeIndex(frame.groupby("trade_date").exit.first())
    ic.to_csv(OUT / "monthly_ic.csv")
    print(ic.mean().round(4))


if __name__ == "__main__" and sys.argv[1] == "train":
    train()


def seed_events():
    old = REPORTS / "simple_controls_v1/verified"
    em = pd.DataFrame(
        [
            r
            for file in (RAW / "income").glob("events*.json")
            for r in json.loads(file.read_text(encoding="utf8"))["result"]["data"]
        ]
    )
    em = em.rename(
        columns={
            "SECUCODE": "symbol",
            "EX_DIVIDEND_DATE": "ex_date",
            "EQUITY_RECORD_DATE": "record_date",
        }
    )
    for col in ["record_date", "ex_date"]:
        em[col] = pd.to_datetime(em[col])
    em["dividend"] = em.PRETAX_BONUS_RMB.fillna(0) / 10
    em["bonus"] = em.BONUS_IT_RATIO.fillna(0) / 10
    keys = ["symbol", "ex_date", "record_date"]
    em = (
        em.drop_duplicates(keys + ["REPORT_DATE"])
        .groupby(keys, as_index=False)[["dividend", "bonus"]]
        .sum()
    )
    current = pd.read_csv(
        REPORTS / "ablation_sizes_v1/verified/rolling/em.csv",
        parse_dates=["ex_date", "record_date"],
    ).rename(columns={"cash": "dividend", "shares": "bonus"})
    em = pd.concat([em, current], ignore_index=True).drop_duplicates(keys)
    ds = dates()
    ds = ds[ds >= START]
    em = em[em.ex_date.isin(ds[1:]) & em.symbol.str.endswith((".SH", ".SZ"))].copy()
    ok = em.ex_date.map(dict(zip(ds[1:], ds[:-1]))).eq(em.record_date)
    print("unusual EM record dates", (~ok).sum())
    em[~ok].to_csv(OUT / "unusual_dates.csv", index=False)
    em = em[ok].copy()
    em.dividend = em.dividend.round(9)
    em.to_csv(OUT / "em.csv", index=False)
    em["pay_date"] = em.ex_date
    em["list_date"] = em.ex_date
    delay = em.symbol.str.endswith(".SH") & em.bonus.gt(0)
    em.loc[delay, "list_date"] = em.loc[delay, "ex_date"].map(
        dict(itertools.pairwise(ds))
    )
    extra = pd.concat(
        [
            pd.read_csv(
                old / p / "ledger_events.csv",
                parse_dates=["ex_date", "record_date", "pay_date", "list_date"],
            )
            for p in ["rolling", "seen2025"]
        ]
    )
    table = pd.concat(
        [extra.assign(source="verified"), em.assign(source="provisional")],
        ignore_index=True,
    ).drop_duplicates(keys[:2])
    table.to_csv(OUT / "seed.csv", index=False)
    from quant_lab.backtest.distributions import DistributionBook

    DistributionBook(table, ds)
    print(len(table), table.source.value_counts())


SWAPS = {
    "600102.SH": ("600022.SH", "2012-03-19", 2.43),
    "600263.SH": ("601800.SH", "2012-03-09", 2.69),
    "600991.SH": ("601238.SH", "2012-03-29", 1.6),
    "600270.SH": ("601598.SH", "2019-01-18", 3.8225),
}


def extend_marks(market, ds):
    # Retain the old identifier until the next liquidation. Price per original
    # share = conversion ratio x successor price, ignoring fractional rounding.
    extra = []
    stops = (
        pd.concat([pd.read_csv(f) for f in OUT.glob("*/issues.csv")])
        .query("side=='VALUATION'")
        .groupby("symbol")
        .trade_date.min()
    )
    for symbol, start in stops.items():
        successor, listing, ratio = SWAPS.get(symbol, (symbol, start, 1.0))
        df = pd.read_parquet(RAW / "tails" / f"{successor}.parquet")
        df = df.loc[df.trade_date >= listing].copy()
        df["listing_age_sessions"] = 999999
        df["is_usable_market_data"] = True
        df["symbol"] = symbol
        if symbol in SWAPS:
            before = market.loc[
                (market.symbol == symbol) & (market.trade_date < start)
            ].sort_values("trade_date")
            if before.empty:
                continue
            prior = before.iloc[-1]
            assert df.trade_date.min() == pd.Timestamp(listing)
            for col in ["open", "close", "preclose", "up_limit", "down_limit"]:
                df[col] *= ratio
            df.loc[df.trade_date.eq(listing), "preclose"] = prior.close
            frozen = ds[(ds >= start) & (ds < listing)]
            if len(frozen):
                pause = pd.DataFrame([prior.to_dict() for _ in frozen])
                pause["trade_date"] = frozen
                pause["is_suspended"] = True
                pause["preclose"] = pause["open"] = pause["close"]
                extra.append(pause[FIELDS])
        extra.append(df[FIELDS])
    tail = pd.concat(extra, ignore_index=True)
    assert not tail.duplicated(KEYS).any()
    return pd.concat([market, tail], ignore_index=True).drop_duplicates(KEYS)


def replay_worker(args, *, mode="net", destination=None):
    names, stage = args
    scores = pd.read_parquet(OUT / "scores.parquet", columns=KEYS + names).assign(
        in_universe=True
    )
    scores = scores.replace({"symbol": {"300114.SZ": "302132.SZ"}})
    assert not scores.duplicated(KEYS).any()
    ds = dates()
    ds = ds[ds >= START]
    out = OUT / stage
    events = pd.read_csv(
        out / "events.csv",
        parse_dates=["record_date", "ex_date", "pay_date", "list_date"],
    )
    if destination is not None:
        out = destination
        out.mkdir(parents=True, exist_ok=True)
    # Keep signal rows and daily bars for every stock that can enter/retain a slot.
    # Rank-only selection never needs a stock ranked below 30 on its first buy.
    ranks = scores.groupby("trade_date")[names].rank(ascending=False, method="min")
    needed = (
        scores[ranks.min(axis=1) <= 31].groupby("symbol").trade_date.agg(["min", "max"])
    )
    chunks = []
    for y in range(2009, 2026):
        price = pd.read_parquet(DATA / f"{y}.parquet", columns=FIELDS)
        price = price[price.trade_date >= START]
        if y >= 2018:
            # The backfilled series and original code overlap. Preserve pre-switch marks.
            orig = (price.symbol == "300114.SZ") & (price.trade_date < "2025-02-17")
            if orig.any():
                price = price[
                    ~((price.symbol == "302132.SZ") & (price.trade_date < "2025-02-17"))
                    & ~(
                        (price.symbol == "300114.SZ")
                        & (price.trade_date >= "2025-02-17")
                    )
                ].copy()
                price.loc[price.symbol == "300114.SZ", "symbol"] = "302132.SZ"
        keep = price.trade_date.ge(price.symbol.map(needed["min"]))
        monthend = price.trade_date.isin(scores.trade_date.unique())
        chunks.append(price[keep | monthend])
    market = pd.concat(chunks, ignore_index=True)
    del chunks
    if stage != "preliminary":
        market = extend_marks(market, ds)
    assert pd.DatetimeIndex(sorted(market.trade_date.unique())).equals(ds)
    for name in names:
        if (out / f"{name}_{mode}" / "targets.csv").exists():
            continue
        spec = cash.StrategySpec({name: 1.0}, top_n=20, exit_rank=30, max_weight=0.05)
        cash.account(name, mode, scores, market, events, spec=spec, out=out)


def run(stage):
    dest = OUT / stage
    dest.mkdir(exist_ok=True)
    price = OUT / ("seed.csv" if stage == "preliminary" else "full_events.csv")
    import shutil

    shutil.copyfile(price, dest / "events.csv")
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(replay_worker, [(ALL[i::2], stage) for i in range(2)]))
    issues = []
    flows = []
    for m in ALL:
        base = dest / (m + "_net")
        issue = pd.read_csv(base / "execution_issues.csv")
        issues.append(
            issue[issue.side.isin(["CORPORATE_ACTION", "VALUATION"])].assign(model=m)
        )
        flows.append(pd.read_csv(base / "distributions.csv").assign(model=m))
    actions = pd.concat(issues)
    actions.to_csv(dest / "issues.csv", index=False)
    pd.concat(flows).to_csv(dest / "flows.csv", index=False)
    print(actions.groupby(["side", "symbol"]).size().to_string()[:1100])


if __name__ == "__main__":
    if sys.argv[1] == "events":
        seed_events()
    if sys.argv[1] in ["preliminary", "verified", "final"]:
        run(sys.argv[1])


def fetch_income(stage):
    import shutil

    from fetch_04_income import download_terms
    from fetch_ml_income import CACHE, PREV

    dest = RAW / "bs"
    dest.mkdir(exist_ok=True)
    keys = set()
    for file in (OUT / stage).glob("*_net/positions.csv"):
        d = pd.read_csv(file)
        em = pd.read_csv(OUT / "seed.csv")
        exp = d.merge(
            em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
        )
        keys.update(zip(exp.symbol, exp.ex_date.str[:4]))
        issues = pd.read_csv(file.parent / "execution_issues.csv").query(
            "side=='CORPORATE_ACTION'"
        )
        keys.update(zip(issues.symbol, issues.trade_date.str[:4]))
    for s, y in keys:
        for folder in [CACHE, PREV]:
            path = folder / "bs" / f"{s}_{y}.csv"
            if path.exists() and not (dest / path.name).exists():
                shutil.copyfile(path, dest / path.name)
    download_terms(keys, dest)


def full_events():
    dates_cols = ["record_date", "ex_date", "pay_date", "list_date"]
    seed = pd.read_csv(OUT / "seed.csv", parse_dates=dates_cols)
    bs = pd.concat(
        [pd.read_csv(p) for p in (RAW / "bs").glob("*.csv") if p.stat().st_size > 2],
        ignore_index=True,
    )
    bs["symbol"] = bs.code.str[3:] + "." + bs.code.str[:2].str.upper()
    bs["dividend"] = pd.to_numeric(bs.dividCashPsBeforeTax, errors="coerce").fillna(0)
    bs["bonus"] = bs.dividStocksPs.fillna(0) + bs.dividReserveToStockPs.fillna(0)
    for col, field in zip(
        dates_cols,
        ["dividRegistDate", "dividOperateDate", "dividPayDate", "dividStockMarketDate"],
    ):
        bs[col] = pd.to_datetime(bs[field])
    keys = ["symbol", "ex_date"]
    bs = bs[bs.ex_date.between("2010-01-01", LAST)]
    bs = bs.drop_duplicates(
        keys + ["record_date", "pay_date", "list_date", "dividend", "bonus"]
    )
    # The second record matches the final per-ten-share amount from Eastmoney.
    bs = bs[
        ~(
            bs.symbol.eq("002601.SZ")
            & bs.ex_date.eq("2018-10-25")
            & bs.dividend.eq(0.65)
        )
    ]
    bs = bs.groupby(keys, as_index=False).agg(
        record_date=("record_date", "first"),
        pay_date=("pay_date", "first"),
        list_date=("list_date", "first"),
        dividend=("dividend", "sum"),
        bonus=("bonus", "sum"),
    )
    ds = dates()
    prev = bs.ex_date.map(dict(zip(ds[1:], ds[:-1])))
    bs["record_date"] = bs.record_date.fillna(prev)
    ok = (
        bs.record_date.eq(prev)
        & (bs.dividend.eq(0) | bs.pay_date.ge(bs.ex_date))
        & (bs.bonus.eq(0) | bs.list_date.ge(bs.ex_date))
    )
    bs[~ok].to_csv(OUT / "bs_incomplete.csv", index=False)
    bs = bs.loc[ok].set_index(keys)
    em = seed.set_index(keys)
    same = em.index.intersection(bs.index)
    diff = (
        (em.loc[same, ["dividend", "bonus"]] - bs.loc[same, ["dividend", "bonus"]])
        .abs()
        .max(axis=1)
    )
    diff[diff > 1e-6].to_csv(OUT / "mismatch.csv")
    print("bad terms", sum(~ok), "mismatch", sum(diff > 1e-6), "matched", len(same))
    bs["source"] = "baostock"
    match = diff[diff <= 1e-6].index
    bs.loc[match, "dividend"] = em.loc[match, "dividend"]
    bs.loc[match, "source"] = "both"
    extra = bs[~bs.index.isin(em.index)]
    em.loc[match, bs.columns] = bs.loc[match]
    result = pd.concat([em, extra]).reset_index()
    result.to_csv(OUT / "full_events.csv", index=False)
    print("additional", len(extra))


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch_income(sys.argv[2])
    if sys.argv[1] == "terms":
        full_events()


def cycle_cuts(levels, threshold=0.20):
    # Ex-post month-end swing labels. No effect on any trades.
    turning = [0]
    direction = 0
    hi = lo = 0
    z = levels.to_numpy()
    for i, v in enumerate(z):
        if v >= z[hi]:
            hi = i
        if v <= z[lo]:
            lo = i
        if direction >= 0 and v <= z[hi] * (1 - threshold):
            if hi > turning[-1]:
                turning.append(hi)
            direction = -1
            lo = i
        elif direction <= 0 and v >= z[lo] * (1 + threshold):
            if lo > turning[-1]:
                turning.append(lo)
            direction = 1
            hi = i
    extreme = hi if direction > 0 else lo
    if extreme > turning[-1]:
        turning.append(extreme)
    if turning[-1] < len(z) - 1:
        turning.append(len(z) - 1)
    return turning


def cycle_table(levels, threshold=0.2):
    ix = cycle_cuts(levels.H00905, threshold)
    rows = []
    for a, b in itertools.pairwise(ix):
        x = levels.iloc[b] / levels.iloc[a] - 1
        market = x.H00905
        state = (
            "up" if market >= threshold else "down" if market <= -threshold else "mixed"
        )
        rows.append(
            dict(
                first=levels.index[a + 1],
                last=levels.index[b],
                months=b - a,
                state=state,
                **x.to_dict(),
            )
        )
    out = pd.DataFrame(rows)
    assert out.months.sum() == len(levels) - 1
    np.testing.assert_allclose(
        (out[levels.columns] + 1).prod(), levels.iloc[-1] / levels.iloc[0]
    )
    return out


def summarize(dest, levels):
    daily = levels.pct_change().iloc[1:]
    monthly = levels.groupby(levels.index.to_period("M")).last()
    monthly.index = monthly.index.to_timestamp("M")
    r = monthly.pct_change().iloc[1:]
    levels.to_csv(dest / "daily_nav.csv")
    r.to_csv(dest / "monthly_returns.csv")
    window = (1 + r).rolling(36).apply(np.prod, raw=True).dropna() - 1
    window.to_csv(dest / "rolling_36m.csv")
    window.gt(window.H00905, axis=0).sum().to_csv(dest / "rolling_wins.csv")
    annual = (1 + r).groupby(r.index.year).prod() - 1
    annual.to_csv(dest / "annual.csv")
    cycles = cycle_table(monthly)
    cycles.to_csv(dest / "cycles.csv", index=False)
    ic = pd.read_csv(OUT / "monthly_ic.csv", index_col=0, parse_dates=True)
    ic.index = ic.index.to_period("M").to_timestamp("M")
    assert ic.index.equals(r.index)
    stats = []
    tests = []
    regimes = []
    for label, begin, end in [
        ("2010-25", 2010, 2025),
        ("2010-21", 2010, 2021),
        ("2022-25", 2022, 2025),
        ("2010-15", 2010, 2015),
        ("2016-21", 2016, 2021),
    ]:
        m = r[(r.index.year >= begin) & (r.index.year <= end)]
        d = daily[(daily.index.year >= begin) & (daily.index.year <= end)]
        v = (1 + d).cumprod()
        cagr = v.iloc[-1] ** (12 / len(m)) - 1
        for name in levels:
            active = d[name] - d.H00905
            stats.append(
                {
                    "period": label,
                    "name": name,
                    "cagr": cagr[name],
                    "ann_diff": cagr[name] - cagr.H00905,
                    "dd": (v[name] / v[name].cummax().clip(lower=1) - 1).min(),
                    "vol": d[name].std() * np.sqrt(252),
                    "ir": active.mean() / active.std() * np.sqrt(252)
                    if active.std() > 0
                    else np.nan,
                    "ic": ic.loc[m.index, name].mean() if name in ALL else np.nan,
                    "years_won": sum(
                        annual.loc[begin:end, name] > annual.loc[begin:end, "H00905"]
                    ),
                }
            )
        for name in ML:
            for other in RULES + (["Ridge" + name] if name in ["All", "Liq"] else []):
                diff = m[name] - m[other]
                tests.append(
                    dict(
                        period=label,
                        model=name,
                        control=other,
                        win_months=sum(diff > 0),
                        cagr_diff=cagr[name] - cagr[other],
                        **hac_mean_summary(diff, lags=3),
                    )
                )
    for threshold in [0.15, 0.20, 0.25]:
        blocks = cycle_table(monthly, threshold)
        state = pd.Series(
            np.repeat(blocks.state.to_numpy(), blocks.months.to_numpy()), index=r.index
        )
        for mode, ret in r.groupby(state):
            for name in levels:
                regimes.append(
                    {
                        "threshold": threshold,
                        "state": mode,
                        "name": name,
                        "months": len(ret),
                        "blocks": sum(blocks.state == mode),
                        "mean": ret[name].mean(),
                        "beat_months": sum(ret[name] > ret.H00905),
                        "active": (ret[name] - ret.H00905).mean(),
                        "ic": ic.loc[ret.index, name].mean() if name in ALL else None,
                    }
                )
    summary = pd.DataFrame(stats)
    summary.to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(dest / "paired.csv", index=False)
    pd.DataFrame(regimes).to_csv(dest / "regimes.csv", index=False)
    print(summary.head(11).round(4).to_string(index=False))
    print(
        annual[["H00905", "LowVol", "LowTurn", "EqualRank", "All", "Liq", "Base"]]
        .mul(100)
        .round(2)
    )


if __name__ == "__main__" and sys.argv[1] == "cycles":
    series = tri().loc[START:].to_frame("H00905")
    print(
        cycle_table(series.groupby(series.index.to_period("M")).last()).to_string(
            index=False
        )
    )


def report(stage):
    dest = OUT / stage
    levels = tri().loc[START:].to_frame("H00905")
    levels /= levels.iloc[0].copy()
    em = pd.read_csv(OUT / "em.csv", parse_dates=["record_date", "ex_date"])
    events = pd.read_csv(dest / "events.csv", parse_dates=["record_date", "ex_date"])
    rows = []
    turn = []
    for name in ALL:
        path = dest / f"{name}_net"

        def read(file, cols=("trade_date",), path=path):
            return pd.read_csv(path / (file + ".csv"), parse_dates=list(cols))

        eq = read("equity")
        pos = read("positions")
        tr = read("trades")
        tar = read("targets")
        flows = read(
            "distributions", ["record_date", "ex_date", "pay_date", "list_date"]
        )
        actions = read("execution_issues")
        audit = audit_ledger(eq, tr, pos, 1e6, distributions=flows)
        assert (
            audit["passed"] and eq.cash.min() >= -1e-6 and eq.receivable.min() >= -1e-6
        )
        assert (
            tar.trade_date.nunique() == 192
            and tar.groupby("trade_date").size().eq(20).all()
        )
        assert pd.DatetimeIndex(eq.trade_date).equals(levels.index)
        exp = pos.merge(
            em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
        )
        key = ["symbol", "ex_date"]
        cross = exp.merge(flows, on=key, validate="1:1")
        assert len(cross) == len(exp), name
        np.testing.assert_allclose(
            cross.cash_delta, cross.dividend * cross.prior_shares, atol=0.0051, rtol=0
        )
        np.testing.assert_allclose(
            cross.share_delta, cross.bonus * cross.prior_shares, atol=0.5001, rtol=0
        )
        assert flows.merge(events, on=key, validate="1:1").shape[0] == len(flows)
        checked = flows.merge(events, on=key)
        if stage == "final":
            # 600582 2020-017 confirms same-day payment at CNY 0.10/share.
            manual = checked.source.eq("provisional")
            assert (
                checked.loc[manual, "symbol"].eq("600582.SH")
                & checked.loc[manual, "ex_date"].eq("2020-07-10")
                & checked.loc[manual, "pay_date_x"].eq("2020-07-10")
                & checked.loc[manual, "dividend"].eq(0.10)
            ).all()
            checked.loc[manual, "source"] = "issuer"
            assert not actions.side.eq("VALUATION").any()
            delayed = {
                "000617.SZ": "2010-08-24",
                "000950.SZ": "2011-04-15",
                "600315.SH": "2011-04-29",
            }
            rights = {
                ("000759.SZ", "2010-02-03"),
                ("600343.SH", "2010-07-22"),
                ("600963.SH", "2010-12-28"),
                ("600436.SH", "2013-07-01"),
                ("000661.SZ", "2016-04-27"),
                ("600743.SH", "2016-07-21"),
                ("600256.SH", "2018-03-28"),
                ("002948.SZ", "2022-01-13"),
            }
            for ev in actions[actions.side.eq("CORPORATE_ACTION")].itertuples():
                if ev.symbol in delayed:
                    hit = checked[
                        (checked.symbol == ev.symbol)
                        & (checked.ex_date == delayed[ev.symbol])
                    ]
                    assert len(hit) == 1 and np.isclose(
                        ev.previous_close - ev.exchange_preclose, hit.dividend.iloc[0]
                    )
                else:
                    assert (ev.symbol, str(ev.trade_date.date())) in rights
            checked.to_csv(path / "flow_sources.csv", index=False)
        counts = checked.source.value_counts().to_dict()
        rows.append(
            dict(
                name=name,
                days=len(eq),
                trades=len(tr),
                flows=len(flows),
                stale=sum(actions.side == "VALUATION"),
                reference_warnings=sum(actions.side == "CORPORATE_ACTION"),
                **counts,
            )
        )
        (path / "audit.json").write_text(
            json.dumps(audit, indent=2, default=str), encoding="utf8"
        )
        levels[name] = eq.equity.to_numpy() / 1e6
        gross = tr.groupby("trade_date").gross.sum()
        denom = eq.set_index("trade_date").equity.shift()
        turn.append(
            {
                "name": name,
                "oneway": (gross / denom).sum() / 32,
                "avg_exposure": (eq.market_value / eq.equity).iloc[1:].mean(),
                "avg_holdings": len(pos) / (len(eq) - 1),
            }
        )
    pd.DataFrame(turn).to_csv(dest / "trading.csv", index=False)
    quality = pd.DataFrame(rows).fillna(0)
    print(quality.to_string(index=False))
    quality.to_csv(dest / "audit.csv", index=False)
    summarize(dest, levels)


def plot(stage):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
            "text.color": "#1e3445",
            "axes.labelcolor": "#1e3445",
            "xtick.color": "#354961",
            "ytick.color": "#354961",
        }
    )
    dest = OUT / stage
    nav = pd.read_csv(dest / "daily_nav.csv", index_col=0, parse_dates=True)
    blocks = pd.read_csv(dest / "cycles.csv")
    fig, (ax, bx) = plt.subplots(
        2,
        1,
        figsize=(12, 7.6),
        layout="constrained",
        sharex=True,
        gridspec_kw={"height_ratios": [1.65, 1]},
    )
    colors = {
        "LowVol": "#2084b3",
        "LowTurn": "#2c7961",
        "EqualRank": "#8259b3",
        "All": "#e15f2b",
        "Liq": "#b28211",
        "H00905": "#374355",
    }
    labels = ["低波动", "低换手率", "三项排名等权", "All", "Liq", "中证500全收益"]
    for a in [ax, bx]:
        for row in blocks.itertuples():
            if row.state == "down":
                a.axvspan(
                    pd.Timestamp(row.first).replace(day=1),
                    pd.Timestamp(row.last),
                    color="#e4eaf1",
                    lw=0,
                    zorder=0,
                )
        a.spines[:].set_visible(False)
        a.grid(axis="y", alpha=0.25)
        a.tick_params(length=0, pad=6)
        a.margins(x=0)
    for (m, c), lab in zip(colors.items(), labels):
        ax.plot(
            nav[m],
            color=c,
            label=lab,
            lw=1.45 if m != "H00905" else 1.8,
            ls="--" if m == "H00905" else "-",
        )
    ax.set_title(
        "中证500月度选股    /    含成本净值，2009 年末 = 1",
        loc="left",
        weight="bold",
        pad=32,
    )
    ax.legend(
        ncol=6, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9
    )
    for m, style in [("All", "-"), ("Liq", "-")]:
        bx.plot(nav[m] / nav.EqualRank - 1, color=colors[m], label=m, ls=style, lw=1.6)
    bx.axhline(0, color="#536573", lw=0.9)
    bx.set_title(
        "相对三项排名等权组合的累计收益比    /    灰色为指数月末下跌阶段",
        loc="left",
        pad=8,
    )
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.set_xticks(
        [pd.Timestamp(y, 1, 1) for y in range(2010, 2026)],
        [str(y) for y in range(2010, 2026)],
    )
    bx.legend(frameon=False, ncol=2, loc="best")
    fig.savefig(dest / "wealth.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__" and sys.argv[1] == "report":
    report(sys.argv[2])
    plot(sys.argv[2])
