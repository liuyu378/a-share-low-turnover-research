"""Historical industry classifications, never backfill future records."""

import pandas as pd
from fetch_long_controls import ROOT, BaoStockDownloader, _with_retry

cache = ROOT / "data/raw/lowturn_industry"
cache.mkdir(exist_ok=True)


def fetch():
    dates = pd.read_parquet(
        ROOT / "reports/generated/long_controls_v1/scores.parquet",
        columns=["trade_date"],
    ).trade_date
    with BaoStockDownloader() as client:
        for d in sorted(
            dates[(dates.dt.month == 12) & (dates.dt.year < 2021)]
            .dt.strftime("%Y-%m-%d")
            .unique()
        ):
            path = cache / (d + ".parquet")
            if path.exists():
                continue
            df = _with_retry(
                client,
                lambda d=d: client._to_frame(
                    client.bs.query_stock_industry(date=d), "industry"
                ),
            )
            if df.empty:
                print("Empty", d)
                continue
            print(
                d,
                len(df),
                df.updateDate.max(),
                df.industry.ne("").sum(),
                df.industryClassification.unique()[:2],
                flush=True,
            )
            if not path.exists() and df.updateDate.max() <= d and df.code.is_unique:
                df.to_parquet(path, index=False)


if __name__ == "__main__":
    fetch()
