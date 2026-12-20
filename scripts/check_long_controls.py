"""Check the price backfill against exact historical month-end keys."""

import pandas as pd
from fetch_long_controls import OLD, RAW, members


def coverage():
    h = members()
    pairs = h[["symbol", "signal"]].copy()
    pairs["signal"] = pairs.signal.dt.strftime("%Y-%m-%d")
    listed = pd.read_parquet(OLD / "stock_basic.parquet")
    listed.index = listed.code.str[3:] + "." + listed.code.str[:2].str.upper()
    cal = (
        pd.read_parquet(RAW / "calendar.parquet")
        .query("is_trading_day")
        .trade_date.dt.strftime("%Y-%m-%d")
    )
    keys = set(cal)
    rows = []
    present = set()
    for path in sorted((RAW / "daily").glob("*.parquet")):
        symbol = path.stem
        d = pd.read_parquet(path)
        observed = set(d.date)
        assert len(observed) == len(d) and observed <= keys, symbol
        need = set(pairs.loc[pairs.symbol == symbol, "signal"])
        hole = need - observed
        present.add(symbol)
        start, end = d.date.min(), d.date.max()
        gaps = set(cal[cal.between(start, end)]) - observed
        rows.append(
            (
                symbol,
                path.name,
                len(d),
                start,
                end,
                len(need),
                len(hole),
                len(gaps),
                d.isST.eq("").sum(),
                d.tradestatus.eq("").sum(),
            )
        )
    audit = pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "file",
            "rows",
            "first",
            "last",
            "signals",
            "missing",
            "gaps",
            "unknown_st",
            "unknown_status",
        ],
    )
    print(
        "Cached", len(audit), "symbols still missing", len(set(pairs.symbol) - present)
    )
    print(audit.sum(numeric_only=True))
    print(audit.query("missing>0 or gaps>0").head(15).to_string(index=False))
    audit.to_csv(RAW / "coverage.csv", index=False)
    missing = listed.reindex(sorted(set(pairs.symbol) - present))
    if len(missing) < 20:
        print(missing[["code", "code_name", "ipoDate", "outDate"]])


if __name__ == "__main__":
    coverage()
