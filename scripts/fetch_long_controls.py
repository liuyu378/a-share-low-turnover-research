"""Resumable BaoStock month-end and price backfill. No changes to 2018-25 cache."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from download_baostock import BaoStockDownloader

from quant_lab.data.baostock_client import symbol_to_baostock
from quant_lab.data.daily_update import _with_retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/long_controls"
OLD = ROOT / "data/raw/baostock_2018_2025"


def snapshots():
    (RAW / "members").mkdir(parents=True, exist_ok=True)
    with BaoStockDownloader() as client:
        path = RAW / "calendar.parquet"
        if not path.exists():
            client.trade_calendar("2007-01-01", "2017-12-31").to_parquet(
                path, index=False
            )
        cal = pd.read_parquet(path).query("is_trading_day").trade_date
        dates = cal.groupby(cal.dt.to_period("M")).max()
        for d in dates[dates >= "2007-03-01"]:
            path = RAW / "members" / f"{d.date()}.parquet"
            if path.exists():
                continue
            table = _with_retry(
                client, lambda d=d: client.zz500_snapshot(str(d.date()))
            )
            if table.empty and d.year == 2007:
                print("no snapshot", d)
                continue
            assert (
                len(table) > 450
                and table.trade_date.max() <= d
                and table.symbol.is_unique
            ), (d, len(table))
            table.assign(signal=d).to_parquet(path, index=False)
            if d.month % 6 == 0:
                print("snapshot", d, len(table), flush=True)


def download(items):
    with BaoStockDownloader() as client:
        for j, (symbol, start, end) in enumerate(items):
            path = RAW / "daily" / f"{symbol}.parquet"
            if path.exists():
                continue

            def fetch(symbol=symbol, start=start, end=end):
                rs = client.bs.query_history_k_data_plus(
                    symbol_to_baostock(symbol),
                    "date,open,high,low,close,preclose,volume,amount,turn,tradestatus,isST",
                    start_date=start,
                    end_date=end,
                    frequency="d",
                    adjustflag="3",
                )
                data = client._to_frame(rs, "daily")
                if data.empty:
                    raise ValueError(symbol)
                return data

            try:
                df = _with_retry(client, fetch, attempts=3)
                temp = path.with_suffix(".partial")
                df.to_parquet(temp, index=False)
                if not path.exists():
                    temp.rename(path)
            except (RuntimeError, ValueError, OSError) as exc:
                print("FAILED", symbol, str(exc)[:160], flush=True)
            if j % 50 == 0:
                print(j, len(items), symbol, flush=True)


def members():
    return pd.concat(
        [pd.read_parquet(p) for p in sorted((RAW / "members").glob("*.parquet"))],
        ignore_index=True,
    )


def daily():
    (RAW / "daily").mkdir(exist_ok=True)
    allmem = members()
    assert allmem.signal.nunique() == 130
    bounds = allmem.groupby("symbol").signal.agg(["min", "max"])
    old = pd.read_parquet(OLD / "zz500_membership.parquet")
    early = set(old[old.trade_date < "2018-08-01"].symbol)
    items = []
    for s in sorted(set(bounds.index) | early):
        if s == "603056.SH" and s not in bounds.index:
            continue  # January 2018 IPO
        start, end = "2017-05-01", "2017-12-31"
        if s in bounds.index:
            start = str(
                max(
                    pd.Timestamp("2007-01-01"),
                    bounds.at[s, "min"] - pd.Timedelta(days=235),
                ).date()
            )
            if s not in early:
                end = str(
                    min(
                        pd.Timestamp("2017-12-31"),
                        bounds.at[s, "max"] + pd.Timedelta(days=210),
                    ).date()
                )
        if not (RAW / "daily" / f"{s}.parquet").exists():
            items.append((s, start, end))
    if "shanghai" in sys.argv:
        items = [item for item in reversed(items) if item[0].endswith(".SH")]
    print("symbols", len(items), flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, [items[::2], items[1::2]]))


if __name__ == "__main__":
    if "daily" not in sys.argv:
        snapshots()
    daily()
