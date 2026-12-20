import sys

import pandas as pd
from fetch_long_controls import (
    ROOT,
    BaoStockDownloader,
    _with_retry,
    symbol_to_baostock,
)

p = ROOT / "data/raw/turn_fund"
p.mkdir(exist_ok=True)
d = pd.read_parquet(ROOT / "reports/generated/lowturn_v1/panel.parquet")
items = list(d[d.trade_date < "2018"].groupby("symbol"))
i, n = map(int, sys.argv[1:])
with BaoStockDownloader() as c:
    for j, (s, g) in enumerate(items[i::n]):
        f = p / (s + ".parquet")
        if f.exists():
            continue

        def fetch(s=s, g=g):
            r = c.bs.query_history_k_data_plus(
                symbol_to_baostock(s),
                "date,close,peTTM,pbMRQ,pcfNcfTTM",
                start_date=str(g.trade_date.min().date()),
                end_date=str(g.trade_date.max().date()),
                frequency="d",
                adjustflag="3",
            )
            return c._to_frame(r, "daily")

        a = _with_retry(c, fetch, attempts=3)
        a = a[pd.to_datetime(a.date).isin(g.trade_date)]
        a.to_parquet(f, index=False)
        if j % 100 == 0:
            print(j, len(items), s, len(a), flush=True)
