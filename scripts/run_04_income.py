"""Re-run Notebook 04 with gross dividends. First run fetch_04_income.py."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_lab.backtest.engine import BacktestConfig, run_backtest
from quant_lab.backtest.metrics import performance_metrics
from quant_lab.data.baostock_client import derive_open_limit_flags
from quant_lab.factors.overnight import FACTORS
from quant_lab.portfolio.selection import TARGET_COLUMNS, select_targets
from quant_lab.strategy.sandbox import StrategySpec, build_composite_signal

BASE = ROOT / "reports/generated/overnight_backtest/20261212T150929139593Z"
META = json.loads((BASE / "manifest.json").read_text(encoding="utf8"))
CACHE = ROOT / "data/raw/overnight04_income"
OUT = (
    BASE.parent.parent
    / "overnight_cash04"
    / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def distributions(sessions, cache=CACHE, out=OUT, *, full_precision=False):
    b = pd.concat([pd.read_csv(p) for p in sorted((cache / "bs").glob("*.csv"))])
    b["symbol"] = b.code.str[3:] + "." + b.code.str[:2].str.upper()
    b["dividend"] = b.dividCashPsBeforeTax
    b["bonus"] = b.dividStocksPs.fillna(0) + b.dividReserveToStockPs.fillna(0)
    for date_col, field in zip(
        ["ex_date", "record_date", "pay_date", "list_date"],
        ["dividOperateDate", "dividRegistDate", "dividPayDate", "dividStockMarketDate"],
    ):
        b[date_col] = pd.to_datetime(b[field])
    keys = ["symbol", "ex_date"]
    # 601966 notice 2024-038: 2023 annual and 2024 Q1 paid on the same date.
    combined = b.symbol.eq("601966.SH") & b.ex_date.eq("2024-06-14")
    if combined.any():
        assert sorted(b.loc[combined, "dividend"]) == [0.091, 0.286]
        b.loc[combined, "dividend"] = 0.377
    cols = ["record_date", "pay_date", "list_date", "dividend", "bonus"]
    assert b.groupby(keys)[cols].nunique().le(1).all().all()
    events = b.groupby(keys, as_index=False)[cols].first()
    assert events.loc[events.dividend.isna(), "bonus"].gt(0).all()
    events["dividend"] = events.dividend.fillna(0.0)
    events = events[events.ex_date.isin(sessions[1:])].copy()
    em = pd.DataFrame(
        [
            row
            for path in cache.glob("events_*.json")
            for row in json.loads(path.read_text(encoding="utf8"))["result"]["data"]
        ]
    )
    em["symbol"] = em.SECUCODE
    em["record_date"] = pd.to_datetime(em.EQUITY_RECORD_DATE)
    em["ex_date"] = pd.to_datetime(em.EX_DIVIDEND_DATE)
    em["cash"] = em.PRETAX_BONUS_RMB.fillna(0) / 10
    em["shares"] = em.BONUS_IT_RATIO.fillna(0) / 10
    em = (
        em.drop_duplicates(keys + ["REPORT_DATE"])
        .groupby(keys + ["record_date"], as_index=False)[["cash", "shares"]]
        .sum()
    )
    compare = events.merge(em, on=keys, validate="1:m", suffixes=("", "_em"))
    assert np.allclose(compare.dividend, compare.cash, atol=1e-6)
    assert np.allclose(compare.bonus, compare.shares, atol=1e-6)
    assert compare.record_date.eq(compare.record_date_em).all()
    if full_precision:
        # BaoStock's per-share numeric field can round a published per-ten rate.
        exact = em.set_index(keys).cash.round(9)
        rates = exact.reindex(pd.MultiIndex.from_frame(events[keys])).to_numpy()
        events["dividend"] = np.where(np.isnan(rates), events.dividend, rates)
    events.to_csv(out / "events.csv", index=False)
    return events, em


def inputs():
    factors = (
        BASE.parent.parent / "overnight_factor" / META["factor_run"] / "factors.parquet"
    )
    market = ROOT / "data/processed/baostock_zz500_daily.parquet"
    assert (
        digest(factors) == META["factor_sha256"]
        and digest(market) == META["market_sha256"]
    )
    scores = pd.read_parquet(
        factors, filters=[("trade_date", "<", pd.Timestamp(META["end"]))]
    )
    scores["in_universe"] = scores.eligible & np.isfinite(scores[FACTORS]).all(axis=1)
    market, sessions = market_data(META["first_signal"], META["end"])
    assert len(sessions) == 1435 and scores.trade_date.nunique() == 71
    return scores, market, sessions


def market_data(first, end):
    market = ROOT / "data/processed/baostock_zz500_daily.parquet"
    cols = [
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
    market = pd.read_parquet(
        market,
        columns=cols,
        filters=[
            ("trade_date", ">=", pd.Timestamp(first)),
            ("trade_date", "<=", pd.Timestamp(end)),
        ],
    )
    receipt = market.symbol.str.startswith("689")
    if receipt.any():
        revised = derive_open_limit_flags(market.loc[receipt])
        for col in [
            "up_limit",
            "down_limit",
            "is_limit_up",
            "is_limit_down",
            "limit_status_known",
        ]:
            market.loc[receipt, col] = revised[col]
    sessions = pd.DatetimeIndex(market.trade_date.unique()).sort_values()
    return market, sessions


def account(name, mode, scores, market, events, *, spec=None, out=OUT):
    spec = spec or StrategySpec(**META["specs"][name])
    costs = BacktestConfig(**META["fees"][mode])
    signal = build_composite_signal(scores, spec)
    days = dict(list(signal.groupby("trade_date")))

    def choose(date, day, cash, holdings, marks):
        if date in days:
            value = cash + sum(q * marks[s] for s, q in holdings.items())
            return select_targets(
                days[date], day.reset_index(drop=True), holdings, value, spec, costs
            )[0]

    result = run_backtest(
        market,
        pd.DataFrame(columns=TARGET_COLUMNS),
        costs,
        target_builder=choose,
        distributions=events,
    )
    path = out / f"{name}_{mode}"
    path.mkdir()
    for attr in [
        "equity",
        "trades",
        "positions",
        "distributions",
        "execution_issues",
        "targets",
    ]:
        getattr(result, attr).to_csv(path / f"{attr}.csv", index=False)
    print(
        path.name,
        len(result.trades),
        len(result.distributions),
        result.equity.equity.iloc[-1],
        result.execution_issues.query("side=='CORPORATE_ACTION'").symbol.tolist(),
        flush=True,
    )


def benchmarks(sessions, cache=CACHE, out=OUT):
    idx = pd.DataFrame(
        json.loads((cache / "H00905.json").read_text(encoding="utf8"))["data"]
    )
    assert set(idx.indexCode) == {"H00905"}
    tri = idx.set_index(pd.to_datetime(idx.tradeDate, format="%Y%m%d")).close.astype(
        float
    )
    tri = tri.loc[sessions]
    prices = pd.read_json(cache / "510500.json", dtype={"open": float, "close": float})
    prices.index = pd.to_datetime(prices.day)
    prices = prices.loc[sessions]
    assert tri.index.equals(sessions) and prices.index.equals(sessions)
    assert (prices[["open", "close"]] > 0).all().all() and tri.gt(0).all()
    # SSE 510500 notices 2022-08-23, 2024-05-10, 2025-01-09.
    dividends = {pd.Timestamp("2024-05-17"): 87, pd.Timestamp("2025-01-16"): 91}
    payouts = [pd.Timestamp("2024-05-22"), pd.Timestamp("2025-01-21")]
    purchases = {sessions[1]} | {
        sessions[sessions.searchsorted(d, side="right")]
        for d in payouts
        if sessions[0] < d < sessions[-1]
    }
    cash, units, due = 1_000_000.0, 0, 0.0
    rows = []
    for date, price in prices.iterrows():
        if date == pd.Timestamp("2022-08-29"):
            units = (units * 114539 + 99999) // 100000
        if date in dividends:
            due = (units * dividends[date] + 5) // 10 / 100
        if date in payouts:
            cash += due
            due = 0.0
        bought, cost = 0, 0.0
        if date in purchases:
            execution = price.open * 1.0005
            bought = int(cash / (execution * 1.0003) // 100) * 100
            gross = bought * execution
            cost = gross + max(5, gross * 0.0003)
            assert bought and cost <= cash
            cash -= cost
            units += bought
        rows.append(
            [
                date,
                price.open,
                price.close,
                bought,
                cost,
                units,
                cash,
                due,
                cash + due + units * price.close,
            ]
        )
    ledger = pd.DataFrame(
        rows,
        columns=[
            "trade_date",
            "open",
            "close",
            "bought",
            "outlay",
            "units",
            "cash",
            "receivable",
            "equity",
        ],
    ).set_index("trade_date")
    ledger.to_csv(out / "510500_account.csv")
    assert len(ledger.query("bought > 0")) == len(purchases) and ledger.cash.min() >= 0
    tri.rename("close").rename_axis("trade_date").to_csv(out / "H00905.csv")
    result = pd.DataFrame(
        {"H00905": tri / tri.iloc[0], "510500": ledger.equity / 1e6}, index=sessions
    )
    return result


def report(sessions, em):
    nav = benchmarks(sessions)
    metrics, annual = compare_accounts(
        sessions, em, nav, ("OLD_net", "NEW_net", "OLD_zero", "NEW_zero")
    )
    plot_report(nav, metrics, annual)


def compare_accounts(sessions, em, nav, names, cache=CACHE, out=OUT):
    from quant_lab.backtest.audit import audit_ledger

    nav.index.name = "trade_date"
    cash_totals = {}
    for name in names:
        path = out / name

        def read(table, dates=("trade_date",), path=path):
            return pd.read_csv(path / (table + ".csv"), parse_dates=list(dates))

        eq = read("equity")
        positions = read("positions")
        trades = read("trades", ["trade_date", "signal_date"])
        flows = read(
            "distributions", ["record_date", "ex_date", "pay_date", "list_date"]
        )
        audit = audit_ledger(eq, trades, positions, 1e6, distributions=flows)
        assert (
            audit["passed"] and eq.cash.min() >= -1e-6 and eq.receivable.min() >= -1e-6
        ), audit
        assert pd.DatetimeIndex(eq.trade_date).equals(sessions)
        expected = positions.merge(
            em, left_on=["symbol", "trade_date"], right_on=["symbol", "record_date"]
        )
        check = flows.merge(expected, on=["symbol", "ex_date"], validate="1:1")
        assert np.allclose(
            check.cash_delta, check.prior_shares * check.cash, rtol=0, atol=0.0051
        )
        assert np.allclose(
            check.share_delta, check.prior_shares * check.shares_y, rtol=0, atol=0.5001
        )
        observed = set(zip(flows.symbol, flows.ex_date))
        missing = set(zip(expected.symbol, expected.ex_date)) - observed
        if missing:
            pd.DataFrame(
                sorted({(s, d.year) for s, d in missing}), columns=["symbol", "year"]
            ).to_csv(cache / "extra.csv", index=False)
            raise ValueError(f"Fetch additional entitlements: {missing}")
        issues = read("execution_issues")
        unmatched = issues.loc[issues.side.eq("CORPORATE_ACTION")]
        assert set(zip(unmatched.symbol, unmatched.trade_date)) <= {
            ("000970.SZ", pd.Timestamp("2022-02-24"))
        }
        assert not issues.side.eq("VALUATION").any()
        audit["dividends"] = float(flows.cash_delta.sum())
        audit["unsubscribed_rights"] = len(unmatched)
        audit["em_record_date_matches"] = len(expected)
        (path / "audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf8"
        )
        cash_totals[name] = flows.cash_delta.sum()
        nav[name] = eq.equity.to_numpy() / 1e6
    nav.to_csv(out / "daily_nav.csv")
    returns = nav.pct_change().dropna()
    annual = (1 + returns).groupby(returns.index.year).prod() - 1
    annual.to_csv(out / "annual.csv")
    assert np.allclose((1 + annual).prod(), nav.iloc[-1])
    stats = {}
    for col in nav:
        m = performance_metrics(nav[col].rename("equity").reset_index())
        active = returns[col] - returns.H00905
        m.update(
            end_value=nav[col].iloc[-1] * 1e6,
            dividends=cash_totals.get(col),
            annual_gap=m["annual_return"] - stats.get("H00905", m)["annual_return"],
            tracking_error=active.std() * np.sqrt(252),
            information_ratio=active.mean() / active.std() * np.sqrt(252)
            if active.std()
            else np.nan,
        )
        stats[col] = m
    metrics = pd.DataFrame(stats).T
    metrics.to_csv(out / "metrics.csv")
    return metrics, annual


def plot_report(nav, metrics, annual):
    print(metrics.round(5).to_string())
    print(annual.round(4).to_string())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 6.3),
        sharex=True,
        height_ratios=[1.55, 1],
        layout="constrained",
    )
    for key, color, style in [
        ("OLD_net", "#b85519", "-"),
        ("NEW_net", "#008574", "-"),
        ("H00905", "#182945", "-"),
        ("510500", "#8470c5", "--"),
    ]:
        s = nav[key]
        for ax, y in zip(axes, [s, s / s.cummax() - 1]):
            ax.plot(
                y, label=key.replace("_net", " net"), color=color, ls=style, lw=1.55
            )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_title(
        "CSI 500   /   Cash dividend portfolios and benchmarks     2019 - 2024",
        loc="left",
    )
    axes[0].set_ylabel("Wealth (start = 1)")
    axes[0].legend(ncol=4, frameon=False)
    axes[1].set_ylabel("Drawdown")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(OUT / "nav_drawdown.png", dpi=145)
    plt.close(fig)
    details = {
        "original": META,
        "source_04": BASE.name,
        "primary": "H00905 close 2019-01-31",
        "comparison": "510500 raw Feb 1 open; 5bp slippage, 3bp commission (min 5), 100 units; split 1.14539 ceil, 0.087 May 22 2024 reinvest next open",
        "income": "Gross, payable close, next scheduled rebalance. Bonus rounded to nearest share. No rights subscriptions.",
        "sources": {
            "index": "CSI",
            "ETF": "Sina, SSE notices 2022-08-23 and 2024-05-10",
            "stocks": "BaoStock + Eastmoney RPT_SHAREBONUS_DET record-date crosscheck",
        },
        "sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                CACHE / "H00905.json",
                CACHE / "510500.json",
                OUT / "events.csv",
                Path(__file__).resolve(),
                ROOT / "src/quant_lab/backtest/engine.py",
                ROOT / "src/quant_lab/backtest/distributions.py",
            ]
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(details, indent=2), encoding="utf8")


def main():
    OUT.mkdir(parents=True)
    print(OUT, flush=True)
    scores, market, sessions = inputs()
    events, em = distributions(sessions)
    for mode in ["net", "zero"]:
        for name in ["OLD", "NEW"]:
            account(name, mode, scores, market, events)
    report(sessions, em)


if __name__ == "__main__":
    main()
