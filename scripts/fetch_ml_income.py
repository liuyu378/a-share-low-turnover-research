"""Supplement 04 public inputs for the saved rolling and frozen predictions."""

import json
import shutil

import pandas as pd
from fetch_04_income import CACHE as PREV
from fetch_04_income import ROOT, download_terms, fetch

CACHE = ROOT / "data/raw/overnight_ml_income"
REPORTS = ROOT / "reports/generated"
STUDY = REPORTS / "overnight_study/20261214T144346383046Z"
HOLDOUT = REPORTS / "overnight_holdout/2025/evaluation"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    fetch(
        "H00905.json",
        "https://www.csindex.com.cn/csindex-home/perf/index-perf",
        cache=CACHE,
        indexCode="H00905",
        startDate="20211231",
        endDate="20251231",
    )
    for file in [PREV / "510500.json", *PREV.glob("events_*.json")]:
        if not (CACHE / file.name).exists():
            shutil.copyfile(file, CACHE / file.name)
    rows = []
    page = 1
    while True:
        result = json.loads(
            fetch(
                f"events_2025_{page}.json",
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                cache=CACHE,
                reportName="RPT_SHAREBONUS_DET",
                columns="ALL",
                pageSize=500,
                pageNumber=page,
                sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",
                sortTypes="1,1",
                filter="(EX_DIVIDEND_DATE>='2025-01-01')(EX_DIVIDEND_DATE<='2025-12-31')",
            )
        )["result"]
        rows.extend(result["data"])
        if page >= result["pages"]:
            break
        page += 1
    assert len(rows) == result["count"]
    for p in PREV.glob("events_*.json"):
        rows.extend(json.loads(p.read_text(encoding="utf8"))["result"]["data"])
    e = pd.DataFrame(rows)
    e["trade_date"] = pd.to_datetime(e.EQUITY_RECORD_DATE)
    e["symbol"] = e.SECUCODE
    keys = set()
    for root in [STUDY, HOLDOUT]:
        files = root.glob("accounts/*/positions.parquet")
        pos = pd.concat(
            [pd.read_parquet(p, columns=["symbol", "trade_date"]) for p in files]
        ).drop_duplicates()
        held = e.merge(pos, on=["symbol", "trade_date"])
        keys.update(zip(held.symbol, held.EX_DIVIDEND_DATE.str[:4]))
        for p in root.glob("accounts/*_raw*/execution_issues.parquet"):
            issues = pd.read_parquet(p).query("side=='CORPORATE_ACTION'")
            keys.update(zip(issues.symbol, issues.trade_date.dt.strftime("%Y")))
    extra = CACHE / "extra.csv"
    if extra.exists():
        keys.update(pd.read_csv(extra, dtype=str).itertuples(index=False, name=None))
    out = CACHE / "bs"
    out.mkdir(exist_ok=True)
    for s, y in keys:
        file = PREV / "bs" / f"{s}_{y}.csv"
        if file.exists() and not (out / file.name).exists():
            shutil.copyfile(file, out / file.name)
    download_terms(keys, out)


if __name__ == "__main__":
    main()
