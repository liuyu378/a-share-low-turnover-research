"""Fetch index returns and cross-check distribution data, to separate caches."""

import json
import sys

import pandas as pd
from fetch_04_income import fetch
from fetch_long_controls import RAW


def benchmark():
    cache = RAW / "benchmark"
    cache.mkdir(exist_ok=True, parents=True)
    pieces = []
    for start, end in [("20070101", "20121231"), ("20130101", "20191231")]:
        content = fetch(
            start + ".json",
            "https://www.csindex.com.cn/csindex-home/perf/index-perf",
            cache=cache,
            indexCode="H00905",
            startDate=start,
            endDate=end,
        )
        df = pd.DataFrame(json.loads(content)["data"])
        assert set(df.indexCode) == {"H00905"}
        print(df.tradeDate.min(), df.tradeDate.max(), len(df))
        pieces.append(df[["tradeDate", "close"]])
    d = pd.concat(pieces)
    d.index = pd.to_datetime(d.tradeDate, format="%Y%m%d")
    d[["close"]].sort_index().to_csv(cache / "tri.csv")


def events():
    cache = RAW / "income"
    cache.mkdir(exist_ok=True, parents=True)
    for y in range(2010, 2019):
        total = 0
        for page in range(1, 101):
            content = fetch(
                f"events_{y}_{page}.json",
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                cache=cache,
                reportName="RPT_SHAREBONUS_DET",
                columns="ALL",
                pageSize=500,
                pageNumber=page,
                sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",
                sortTypes="1,1",
                filter=f"(EX_DIVIDEND_DATE>='{y}-01-01')(EX_DIVIDEND_DATE<='{y}-12-31')",
            )
            obj = json.loads(content)["result"]
            total += len(obj["data"])
            if page >= obj["pages"]:
                break
        print(y, total, obj["count"])
        assert total == obj["count"]


if __name__ == "__main__":
    if "events" not in sys.argv:
        benchmark()
    events()
