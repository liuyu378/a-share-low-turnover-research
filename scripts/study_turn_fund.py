"""Historical CSI 500. Run inputs, prepare, replay, report in order."""

import functools
import json
import operator
import shutil
import sys

import numpy as np
import pandas as pd
import study_lowturn as lt
from study_lowturn import DEST as BASE
from study_lowturn import KEYS, ROOT, read, residual

RAW = ROOT / "data/raw"
OUT = BASE.parent / "turn_fund_v1"
OUT.mkdir(exist_ok=True)
A = RAW / "turn_annual"
styles = {"V": ["bp", "ep"], "Q": ["roe", "cashgap", "roe_ttm"], "D": ["dy"]}
models = ["V", "Q", "D", "VQD", "N_VQD"]


def records(pattern):
    return pd.DataFrame(
        [
            r
            for f in sorted(A.glob(pattern))
            for r in json.loads(f.read_text(encoding="utf8"))["result"]["data"]
        ]
    )


def inputs():
    d = pd.read_parquet(BASE / "panel.parquet", columns=KEYS)
    annual = records("20*.json")
    assert annual.DATAYEAR.astype(int).max() == 2024
    annual["available"] = pd.to_datetime(annual.NOTICE_DATE)
    annual["available"] = annual.available.where(
        annual.available >= pd.to_datetime(annual.UPDATE_DATE),
        pd.to_datetime(annual.UPDATE_DATE),
    )
    annual["yearend"] = pd.to_datetime(annual.REPORTDATE)
    annual["cashgap"] = (annual.MGJYXJJE - annual.BASIC_EPS) / annual.BPS.where(
        annual.BPS > 0
    )
    annual = annual.rename(columns={"SECUCODE": "symbol", "WEIGHTAVG_ROE": "roe"})
    annual = annual.dropna(subset=["available", "NOTICE_DATE"]).sort_values(
        ["symbol", "available", "yearend"]
    )
    annual = annual[annual.yearend == annual.groupby("symbol").yearend.cummax()]
    a = pd.merge_asof(
        d.sort_values("trade_date"),
        annual[["symbol", "available", "yearend", "roe", "cashgap"]].sort_values(
            "available", kind="stable"
        ),
        by="symbol",
        left_on="trade_date",
        right_on="available",
        allow_exact_matches=False,
    )
    assert (a.available.isna() | (a.available < a.trade_date)).all()
    a.loc[(a.trade_date - a.yearend).dt.days > 1095, ["roe", "cashgap"]] = np.nan
    e = records("div_*.json").drop_duplicates(
        ["SECUCODE", "EX_DIVIDEND_DATE", "EQUITY_RECORD_DATE", "REPORT_DATE"]
    )
    e = pd.DataFrame(
        {
            "symbol": e.SECUCODE,
            "ex_date": pd.to_datetime(e.EX_DIVIDEND_DATE),
            "dividend": e.PRETAX_BONUS_RMB.fillna(0) / 10,
            "bonus": e.BONUS_IT_RATIO.fillna(0) / 10,
        }
    )
    e = pd.concat(
        [
            e,
            read(
                (OUT if (OUT / "full_events.csv").exists() else BASE)
                / "full_events.csv",
                ["ex_date"],
            )[e.columns],
        ]
    )
    e = e.groupby(["symbol", "ex_date"], as_index=False)[["dividend", "bonus"]].sum()
    b = d.merge(e, on="symbol")
    b = b[
        (b.ex_date <= b.trade_date)
        & (b.ex_date > b.trade_date - pd.DateOffset(months=12))
    ].sort_values("ex_date", ascending=False)
    b["cash"] = b.dividend / (1 + b.bonus).groupby([b.symbol, b.trade_date]).cumprod()
    a = a.merge(b.groupby(KEYS).cash.sum(), on=KEYS, how="left")
    a.cash = a.cash.fillna(0)
    a.to_parquet(OUT / "annual.parquet")
    print(a.groupby(a.trade_date.dt.year)[["roe", "cashgap"]].count())
    bars = []
    for s in d[d.trade_date >= "2018"].symbol.unique():
        f = RAW / "baostock_2018_2025/daily" / (s.replace(".", "_") + ".parquet")
        if f.exists():
            bars.append(
                pd.read_parquet(f, columns=KEYS + ["close", "pe_ttm", "pb_mrq"])
            )
    d[d.trade_date >= "2018"].merge(
        pd.concat(bars), on=KEYS, validate="1:1"
    ).to_parquet(OUT / "recent.parquet")


def prepare():
    d = pd.read_parquet(BASE / "panel.parquet")
    early = []
    for f in (RAW / "turn_fund").glob("*.parquet"):
        early.append(pd.read_parquet(f).assign(symbol=f.stem))
    b = pd.concat(early).rename(
        columns={"date": "trade_date", "peTTM": "pe_ttm", "pbMRQ": "pb_mrq"}
    )
    b.trade_date = pd.to_datetime(b.trade_date)
    b = pd.concat([b, pd.read_parquet(OUT / "recent.parquet")])
    d = d.merge(pd.read_parquet(OUT / "annual.parquet"), on=KEYS, validate="1:1").merge(
        b, on=KEYS, how="left", validate="1:1"
    )
    for k in ["close", "pb_mrq", "pe_ttm"]:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d["bp"] = 1 / d.pb_mrq.replace(0, np.nan)
    d["ep"] = 1 / d.pe_ttm.replace(0, np.nan)
    d["dy"] = d.cash / d.close.where(d.close > 0)
    d["roe_ttm"] = d.ep / d.bp.where(d.bp > 0)
    cols = functools.reduce(operator.iadd, styles.values(), [])
    d["common"] = d[cols].notna().all(axis=1)
    coverage = d.groupby(d.exit.dt.year)[cols + ["common"]].agg(
        lambda a: a.mean() if a.name == "common" else a.notna().mean()
    )
    coverage.to_csv(OUT / "coverage.csv")
    print(coverage.round(3))
    tar = (
        read(BASE / "final/T20_net/targets.csv").groupby("trade_date").symbol.agg(list)
    )
    results = []
    scores = []
    masks = ["", "V", "Q", "D", "VQ", "VD", "QD", "VQD"]
    for date, x in d.groupby("trade_date"):
        x = x.set_index("symbol").copy()
        z = x[cols].rank(pct=True).fillna(0.5) - 0.5
        base = pd.get_dummies(x.sector, dtype=float).join(x[["size", "vol"]])
        valid = x.future_return.notna()
        t = x.index.to_series().replace({"300114.SZ": "302132.SZ"}).isin(tar[date])
        assert t.sum() == 20
        r = {
            "date": date,
            "month": str(x.exit.iloc[0].to_period("M")),
            "common_top": x.common[t].mean(),
        }
        for c in cols:
            r["tilt_" + c] = z[c][t].mean() - z[c].mean()
        for prefix, ctrl in [
            ("", pd.DataFrame({"const": 1.0}, index=x.index)),
            ("N_", base),
        ]:
            rem = {}
            for mask in masks:
                m = ctrl.join(
                    z[functools.reduce(operator.iadd, [styles[k] for k in mask], [])]
                )
                key = prefix + mask
                if key in models:
                    x[key] = residual(m.to_numpy(), x.T20.to_numpy())
                y = residual(m[valid].to_numpy(), x.future_return[valid].to_numpy())
                rem[mask] = y[t[valid]].mean()
                if mask in ["", "V", "Q", "D", "VQD"]:
                    r["rem_" + key] = rem[mask]
                    for label, ok in [("ic_", valid), ("common_", valid & x.common)]:
                        ranks = x.loc[ok, ["T20", "future_return"]].rank().to_numpy()
                        rr = residual(m[ok].to_numpy(), ranks)
                        r[label + key] = np.corrcoef(rr.T)[0, 1]
            for k in styles:
                r["attr_" + prefix + k] = sum(
                    (rem[s] - rem["".join(c for c in "VQD" if c in s + k)])
                    / (6 if len(s) == 1 else 3)
                    for s in masks
                    if k not in s
                )
            assert np.isclose(
                sum(r["attr_" + prefix + k] for k in styles), rem[""] - rem["VQD"]
            )
        scores.append(x.reset_index()[KEYS + models])
        results.append(r)
    r = pd.DataFrame(results).merge(
        pd.read_csv(BASE / "final/monthly.csv").query("name=='T20'"),
        on="month",
        validate="1:1",
    )
    assert (
        len(r) == 192
        and np.allclose(r.rem_N_, r.residual)
        and np.allclose(r.rem_, r.top)
    )
    r.to_csv(OUT / "monthly.csv", index=False)
    pd.concat(scores).to_parquet(OUT / "scores.parquet", index=False)
    d[KEYS + cols + ["available", "yearend", "common"]].to_parquet(
        OUT / "features.parquet", index=False
    )


def replay(stage):
    lt.DEST = OUT
    lt.old.OUT = OUT
    folder = OUT / stage
    folder.mkdir(exist_ok=True)
    shutil.copyfile(OUT / "full_events.csv", folder / "events.csv")
    if stage == "trial":
        (OUT / "prior").mkdir(exist_ok=True)
        shutil.copyfile(BASE / "trial/issues.csv", OUT / "prior/issues.csv")
    lt.old.replay_worker((models, stage))
    lt.collect(stage)


def report(stage):
    folder = OUT / stage
    events = read(folder / "events.csv", ["ex_date", "record_date"])
    em = read(BASE / "em.csv", ["ex_date", "record_date"])
    levels = read(BASE / "final/daily_nav.csv").set_index("trade_date")[
        ["H00905", "T20", "N20"]
    ]
    logs = []
    for name in models:
        path = folder / (name + "_net")
        eq, pos, tr, tar, issues = [
            read(path / (k + ".csv"))
            for k in ["equity", "positions", "trades", "targets", "execution_issues"]
        ]
        flows = read(
            path / "distributions.csv",
            ["record_date", "ex_date", "pay_date", "list_date"],
        )
        assert (
            lt.audit_ledger(eq, tr, pos, 1e6, distributions=flows)["passed"]
            and eq.cash.min() >= -1e-6
        )
        assert (
            tar.trade_date.nunique() == 192
            and tar.groupby("trade_date").size().eq(20).all()
        )
        exp = pos.merge(
            em, left_on=["trade_date", "symbol"], right_on=["record_date", "symbol"]
        )
        cross = exp.merge(flows, on=["symbol", "ex_date"], validate="1:1")
        assert len(exp) == len(cross)
        np.testing.assert_allclose(
            cross.cash_delta, cross.prior_shares * cross.dividend, rtol=0, atol=0.0051
        )
        np.testing.assert_allclose(
            cross.share_delta, cross.prior_shares * cross.bonus, rtol=0, atol=0.5001
        )
        src = flows.merge(events, on=["symbol", "ex_date"], validate="1:1")
        assert len(src) == len(flows)
        if stage == "checked":
            assert (
                not src.source.eq("provisional").any()
                and not issues.side.eq("VALUATION").any()
            )
            assert src.record_date_x.eq(src.record_date_y).all()
            assert (src.pay_date_x.eq(src.pay_date_y) | src.dividend.eq(0)).all()
            assert (src.list_date_x.eq(src.list_date_y) | src.bonus.eq(0)).all()
            np.testing.assert_allclose(
                src.cash_delta, src.prior_shares * src.dividend, atol=0.0051, rtol=0
            )
            np.testing.assert_allclose(
                src.share_delta, src.prior_shares * src.bonus, atol=0.5001, rtol=0
            )
            for ev in issues[issues.side == "CORPORATE_ACTION"].itertuples():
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
                hit = src[(src.symbol == ev.symbol) & src.ex_date.eq(ex)]
                assert len(hit) == 1 and np.isclose(
                    ev.previous_close - ev.exchange_preclose, hit.dividend.iloc[0]
                )
        levels[name] = eq.set_index("trade_date").equity / 1e6
        logs.append(
            dict(
                name=name,
                trades=len(tr),
                stale=sum(issues.side == "VALUATION"),
                actions=sum(issues.side == "CORPORATE_ACTION"),
                **src.source.value_counts().to_dict(),
            )
        )
    assert levels.notna().all().all()
    audit = pd.DataFrame(logs).fillna(0)
    print(audit)
    audit.to_csv(folder / "audit.csv", index=False)
    levels.to_csv(folder / "daily_nav.csv")
    result = pd.DataFrame(
        {
            "cagr": levels.iloc[-1] ** (1 / 16) - 1,
            "dd": (levels / levels.cummax() - 1).min(),
            "early": levels.loc[:"2017"].iloc[-1] ** (1 / 8) - 1,
            "late": (levels.iloc[-1] / levels.loc[:"2017"].iloc[-1]) ** (1 / 8) - 1,
        }
    )
    print(result.round(4))
    result.to_csv(folder / "summary.csv")


def stats():
    r = pd.read_csv(OUT / "monthly.csv")
    r["joint"] = r.rem_N_ - r.rem_N_VQD

    def hac(x):
        z = x.to_numpy() - x.mean()
        return np.sqrt(
            z @ z + 2 * sum((1 - i / 7) * (z[i:] @ z[:-i]) for i in range(1, 7))
        ) / len(z)

    a = r.select_dtypes("number")
    tab = pd.DataFrame(
        {
            "mean": a.mean(),
            "se": a.apply(hac),
            "early": a.iloc[:96].mean(),
            "late": a.iloc[96:].mean(),
        }
    )
    tab.to_csv(OUT / "effects.csv")
    print(
        tab.filter(
            regex="^(joint|tilt_|attr_|rem_|ic_|common_|excess|other)", axis=0
        ).round(6)
    )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "inputs":
        inputs()
    if cmd == "prepare":
        prepare()
        stats()
        for f in ["seed.csv", "full_events.csv"]:
            if not (OUT / f).exists():
                shutil.copyfile(BASE / f, OUT / f)
    if cmd == "supplement":
        lt.DEST = OUT
        lt.supplement("trial")
        lt.old.full_events()
    if cmd in ["trial", "final", "checked"]:
        replay(cmd)
        report(cmd)
    if cmd == "report":
        report(sys.argv[2])
