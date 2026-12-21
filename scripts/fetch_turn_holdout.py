import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from fetch_long_controls import (
    ROOT,
    BaoStockDownloader,
    _with_retry,
    symbol_to_baostock,
)

p = ROOT / "reports/generated/t20_holdout"


def bars(items):
    with BaoStockDownloader() as c:
        for s in items:
            f = p / "daily" / (s + ".parquet")
            if f.exists():
                continue
            a = _with_retry(
                c,
                lambda s=s: c.daily_history(
                    symbol_to_baostock(s),
                    "2025-09-01",
                    "2026-11-30",
                    include_adjustment_factors=False,
                ),
            )
            assert not a.empty, s
            a.to_parquet(f, index=False)


if __name__ == "__main__":
    (p / "daily").mkdir(exist_ok=True)
    d = pd.to_datetime(
        [r["tradeDate"] for r in json.loads((p / "bench.json").read_text())["data"]]
    ).sort_values()
    dates = d.to_series().groupby(d.to_period("M")).max().iloc[:-1]
    tables = []
    with BaoStockDownloader() as c:
        for date in dates:
            x = c.zz500_snapshot(str(date.date()))
            assert x.trade_date.max() <= date and len(x) > 450
            tables.append(x.assign(signal=date))
        c.trade_calendar("2025-09-01", "2026-11-30").to_parquet(p / "cal.parquet")
        c._to_frame(c.bs.query_stock_basic(), "basic").to_parquet(p / "basic.parquet")
    m = pd.concat(tables)
    m.to_parquet(p / "members.parquet")
    stocks = sorted(m.symbol.unique())
    print(len(stocks), flush=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(bars, [stocks[i::3] for i in range(3)]))
