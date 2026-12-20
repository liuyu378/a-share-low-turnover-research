"""Fetch missing marks for holdings retained after index removal and mergers."""

import pandas as pd
from fetch_long_controls import RAW, ROOT

MERGERS = {
    "600102.SH": "600022.SH",
    "600263.SH": "601800.SH",
    "600991.SH": "601238.SH",
    "600270.SH": "601598.SH",
}
if __name__ == "__main__":
    from fetch_long_controls import BaoStockDownloader, _with_retry, symbol_to_baostock

    folder = RAW / "tails"
    folder.mkdir(exist_ok=True)
    files = ROOT / "reports/generated/long_controls_v1"
    issues = pd.concat([pd.read_csv(f) for f in files.glob("*/issues.csv")]).query(
        "side=='VALUATION'"
    )
    ranges = {}
    for symbol, start in issues.groupby("symbol").trade_date.min().items():
        s = MERGERS.get(symbol, symbol)
        y = int(start[:4])
        ranges[s] = (f"{y - 1}-11-01", f"{y + 1}-12-31")
    with BaoStockDownloader() as client:
        for s, (start, end) in ranges.items():
            path = folder / (s + ".parquet")
            if path.exists():
                continue
            df = _with_retry(
                client,
                lambda s=s, start=start, end=end: client.daily_history(
                    symbol_to_baostock(s), start, end, include_adjustment_factors=False
                ),
            )
            assert not df.empty, s
            df.to_parquet(path, index=False)
            print(s, len(df))
