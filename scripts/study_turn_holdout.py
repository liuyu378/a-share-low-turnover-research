"""Locked T20 extension. Run prepare, terms, replay. Never refit."""

import json
import sys

import numpy as np
import pandas as pd
from fetch_04_income import download_terms
from fetch_turn_holdout import p
from study_long_controls import (
    FIELDS,
    KEYS,
    audit_ledger,
    build_month_end,
    cash,
    monthly_panel,
    overnight_pairs,
    prepare_price_panel,
)

from quant_lab.research.overnight_features import extra_features
from quant_lab.research.overnight_ml import signal_inputs

start = pd.Timestamp("2025-12-31")
bench = pd.DataFrame(json.loads((p / "bench.json").read_text())["data"])
assert set(bench.indexCode) == {"H00905"}
idx = pd.Series(
    bench.close.to_numpy(dtype=float), index=pd.to_datetime(bench.tradeDate)
).sort_index()
assert (
    idx.index.is_unique
    and idx.index.min() == start
    and idx.index.max() == pd.Timestamp("2026-11-30")
)


def prepare():
    m = pd.read_parquet(p / "members.parquet")
    cal = pd.read_parquet(p / "cal.parquet")
    ds = pd.DatetimeIndex(cal[cal.is_trading_day].trade_date)
    assert idx.index.equals(ds[ds >= start])
    dates = pd.DatetimeIndex(sorted(m.signal.unique()))
    assert dates.equals(idx.groupby(idx.index.to_period("M")).tail(1).index[:-1])
    assert (m.trade_date <= m.signal).all() and m.groupby("signal").symbol.nunique().eq(
        500
    ).all()
    basic = pd.read_parquet(p / "basic.parquet")
    frames = []
    stocks = sorted(m.symbol.unique())
    for i in range(0, len(stocks), 80):
        raw = pd.concat(
            [
                pd.read_parquet(p / "daily" / (s + ".parquet"))
                for s in stocks[i : i + 80]
            ],
            ignore_index=True,
        )
        frames.append(prepare_price_panel(raw, ds, basic))
    market = pd.concat(frames, ignore_index=True)
    market["in_zz500"] = pd.MultiIndex.from_frame(market[KEYS]).isin(
        pd.MultiIndex.from_frame(m[["signal", "symbol"]])
    )
    market["is_usable_market_data"] = ~market.amount_outside_price_range
    receipt = market.symbol.str.startswith("689")
    if receipt.any():
        fixed = cash.derive_open_limit_flags(market[receipt])
        for k in [
            "up_limit",
            "down_limit",
            "is_limit_up",
            "is_limit_down",
            "limit_status_known",
        ]:
            market.loc[receipt, k] = fixed[k]
    pairs = overnight_pairs(market, ds)
    factors = pd.concat([build_month_end(pairs, d) for d in dates], ignore_index=True)
    scores = signal_inputs(factors)[KEYS].merge(
        extra_features(market, dates), on=KEYS, validate="1:1"
    )
    scores["T20"] = (
        -scores.groupby("trade_date").turnover_mean_20.rank(pct=True).fillna(0.5)
    )
    scores = scores[KEYS + ["T20"]].assign(in_universe=True)
    scores.to_parquet(p / "scores.parquet")
    market.loc[market.trade_date >= start, FIELDS].to_parquet(p / "market.parquet")
    labels = monthly_panel(factors, market, idx.index)
    diag = labels.merge(scores, on=KEYS, validate="1:1")
    assert len(diag) == len(scores)
    diag[KEYS + ["future_return", "T20", "exit"]].to_parquet(p / "diagnostics.parquet")
    print(
        "candidates",
        len(scores),
        "missing quotes",
        len(m) - market.in_zz500.sum(),
        flush=True,
    )


def terms():
    scores = pd.read_parquet(p / "scores.parquet")
    ranks = scores.groupby("trade_date").T20.rank(ascending=False, method="min")
    download_terms({(s, "2026") for s in scores[ranks <= 31].symbol}, p / "bs")


def events():
    bs = pd.concat(
        [pd.read_csv(f) for f in (p / "bs").glob("*.csv") if f.stat().st_size > 2],
        ignore_index=True,
    )
    bs["symbol"] = bs.code.str[3:] + "." + bs.code.str[:2].str.upper()
    bs["dividend"] = pd.to_numeric(bs.dividCashPsBeforeTax, errors="coerce").fillna(0)
    bs["bonus"] = bs.dividStocksPs.fillna(0) + bs.dividReserveToStockPs.fillna(0)
    for k, col in zip(
        ["record_date", "ex_date", "pay_date", "list_date"],
        ["dividRegistDate", "dividOperateDate", "dividPayDate", "dividStockMarketDate"],
    ):
        bs[k] = pd.to_datetime(bs[col])
    keys = ["symbol", "ex_date"]
    bs = bs[bs.ex_date.isin(idx.index)][
        keys + ["record_date", "pay_date", "list_date", "dividend", "bonus"]
    ].drop_duplicates()
    assert not bs.duplicated(keys).any()
    em = pd.DataFrame(
        [
            row
            for f in p.glob("events*.json")
            for row in json.loads(f.read_text(encoding="utf8"))["result"]["data"]
        ]
    )
    em["symbol"] = em.SECUCODE
    em["ex_date"] = pd.to_datetime(em.EX_DIVIDEND_DATE)
    em["record_date"] = pd.to_datetime(em.EQUITY_RECORD_DATE)
    em["dividend"] = em.PRETAX_BONUS_RMB.fillna(0) / 10
    em["bonus"] = em.BONUS_IT_RATIO.fillna(0) / 10
    em = (
        em.drop_duplicates(keys + ["record_date", "REPORT_DATE"])
        .groupby(keys + ["record_date"], as_index=False)[["dividend", "bonus"]]
        .sum()
    )
    return bs, em


def replay():
    scores = pd.read_parquet(p / "scores.parquet")
    market = pd.read_parquet(p / "market.parquet")
    bs, em = events()
    spec = cash.StrategySpec({"T20": 1.0}, top_n=20, exit_rank=30, max_weight=0.05)
    out = p / pd.Timestamp.now().strftime("run_%Y%m%d_%H%M%S")
    out.mkdir()
    cash.account("T20", "net", scores, market, bs, spec=spec, out=out)
    path = out / "T20_net"

    def read(name, dates=("trade_date",)):
        return pd.read_csv(path / (name + ".csv"), parse_dates=list(dates))

    eq, tr, pos, tar, issues = [
        read(k)
        for k in ["equity", "trades", "positions", "targets", "execution_issues"]
    ]
    flows = read("distributions", ["record_date", "ex_date", "pay_date", "list_date"])
    assert audit_ledger(eq, tr, pos, 1e6, distributions=flows)["passed"]
    assert eq.cash.min() >= -1e-6 and pd.DatetimeIndex(eq.trade_date).equals(idx.index)
    assert (
        tar.groupby("trade_date").size().eq(20).all() and tar.trade_date.nunique() == 11
    )
    assert all((p / "bs" / f"{s}_2026.csv").exists() for s in pos.symbol.unique())
    check = pos.merge(
        em, left_on=["symbol", "trade_date"], right_on=["symbol", "record_date"]
    )
    verify = check.merge(
        flows, on=["symbol", "ex_date"], how="outer", indicator=True, validate="1:1"
    )
    verify.to_csv(out / "audit.csv", index=False)
    print(
        out.name,
        verify._merge.value_counts().to_dict(),
        issues.side.value_counts().to_dict(),
    )
    assert verify._merge.eq("both").all()
    np.testing.assert_allclose(
        verify.cash_delta, verify.prior_shares * verify.dividend, rtol=0, atol=0.0051
    )
    np.testing.assert_allclose(
        verify.share_delta, verify.prior_shares * verify.bonus, rtol=0, atol=0.5001
    )
    assert not issues.side.isin(["VALUATION", "CORPORATE_ACTION"]).any()
    nav = pd.DataFrame(
        {"T20": eq.set_index("trade_date").equity / 1e6, "H00905": idx / idx.iloc[0]}
    )
    r = nav.groupby(nav.index.to_period("M")).last().pct_change().iloc[1:]
    r["excess"] = r.T20 - r.H00905
    d = pd.read_parquet(p / "diagnostics.parquet")
    r["ic"] = [
        g.T20.corr(g.future_return, method="spearman") for _, g in d.groupby("exit")
    ]
    r.to_csv(out / "monthly.csv")
    nav.to_csv(out / "nav.csv")
    print(r.round(5), r.mean(), nav.iloc[-1] - 1, (nav / nav.cummax() - 1).min())


if __name__ == "__main__":
    {"prepare": prepare, "terms": terms, "replay": replay}[sys.argv[1]]()
