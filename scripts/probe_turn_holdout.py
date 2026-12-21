import json

from fetch_04_income import fetch
from fetch_long_controls import ROOT, BaoStockDownloader

p = ROOT / "reports/generated/t20_holdout"


def main():
    p.mkdir(parents=True, exist_ok=True)
    with BaoStockDownloader() as c:
        d = c.daily_history(
            "sh.600000", "2026-01-01", "2026-11-30", include_adjustment_factors=False
        )
        print("bars", len(d), d.trade_date.max(), flush=True)
        m = c.zz500_snapshot("2026-10-30")
        print(len(m), m.trade_date.max(), flush=True)
    d = json.loads(
        fetch(
            "bench.json",
            "https://www.csindex.com.cn/csindex-home/perf/index-perf",
            cache=p,
            indexCode="H00905",
            startDate="20251231",
            endDate="20261130",
        )
    )["data"]
    print(len(d), max(x["tradeDate"] for x in d))


if __name__ == "__main__":
    main()
