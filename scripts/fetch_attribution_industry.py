"""Cache industry snapshots for the saved signals, with the vendor update date."""

from pathlib import Path

import baostock as bs
import pandas as pd

root = Path(__file__).resolve().parents[1]
cache = root / "data/raw/attribution_industry"
cache.mkdir(exist_ok=True)
if __name__ == "__main__":
    assert bs.login().error_code == "0"
    try:
        for f in sorted(
            root.glob(
                "reports/generated/ablation_sizes_v1/verified/*/predictions.parquet"
            )
        ):
            for d in sorted(
                pd.read_parquet(f, columns=["trade_date"])
                .trade_date.dt.strftime("%Y-%m-%d")
                .unique()
            ):
                if d not in ("2023-12-29", "2024-12-31"):
                    continue
                path = cache / (d + ".parquet")
                if path.exists():
                    continue
                rs = bs.query_stock_industry(date=d)
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                df = pd.DataFrame(rows, columns=rs.fields)
                assert rs.error_code == "0" and not df.empty and df.code.is_unique
                print(d, len(df), df.updateDate.max(), df.industry.iloc[0])
                df.to_parquet(path, index=False)
    finally:
        bs.logout()
