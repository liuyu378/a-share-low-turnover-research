"""Historical year-end industry snapshots for the earlier rolling folds."""

import baostock as bs
import pandas as pd
from fetch_attribution_industry import root

if __name__ == "__main__":
    cache = root / "data/raw/neutral_industry"
    cache.mkdir(exist_ok=True)
    assert bs.login().error_code == "0"
    try:
        for d in ["2021-12-31", "2022-12-30"]:
            path = cache / (d + ".parquet")
            if path.exists():
                continue
            rs = bs.query_stock_industry(date=d)
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            df = pd.DataFrame(rows, columns=rs.fields)
            assert (
                rs.error_code == "0"
                and len(df) > 4000
                and df.code.is_unique
                and df.updateDate.max() <= d
            )
            print(d, len(df), df.updateDate.max())
            df.to_parquet(path, index=False)
    finally:
        bs.logout()
