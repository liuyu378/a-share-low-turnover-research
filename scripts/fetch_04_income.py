"""Cache public 2019-24 market inputs for the cash-dividend rerun."""

import json
import re
import time
from pathlib import Path

import baostock as bs
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/generated/overnight_backtest/20261212T150929139593Z"
CACHE = ROOT / "data/raw/overnight04_income"
START, END = "20190131", "20241231"


def fetch(name, url, *, cache=CACHE, **params):
    path = cache / name
    if path.exists():
        return path.read_text(encoding="utf8")
    for i in range(4):
        try:
            r = requests.get(url, params=params, timeout=25)
            r.raise_for_status()
            if name.endswith(".json"):
                r.json()
            path.write_bytes(r.content)
            return r.content.decode("utf8")
        except (ValueError, requests.RequestException):
            if i == 3:
                raise
            time.sleep(2)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    fetch(
        "H00905.json",
        "https://www.csindex.com.cn/csindex-home/perf/index-perf",
        indexCode="H00905",
        startDate=START,
        endDate=END,
    )
    fetch(
        "510500.json",
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
        symbol="sh510500",
        scale=240,
        ma="no",
        datalen=3000,
    )
    html = fetch("510500.html", "https://fundf10.eastmoney.com/fhsp_510500.html")
    for t in re.findall(r"<table.*?</table>", html, re.DOTALL):
        if "除息" in t or "拆分" in t:
            print(" ".join(re.sub("<[^>]+>", " ", t).split())[:1000])
    rows = []
    page = 1
    while True:
        result = json.loads(
            fetch(
                f"events_{page}.json",
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                reportName="RPT_SHAREBONUS_DET",
                columns="ALL",
                pageSize=2000,
                pageNumber=page,
                sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",
                sortTypes="1,1",
                filter="(EX_DIVIDEND_DATE>='2019-01-01')(EX_DIVIDEND_DATE<='2024-12-31')",
            )
        )["result"]
        rows.extend(result["data"])
        if page >= result["pages"]:
            break
        page += 1
    assert len(rows) == result["count"]
    em = pd.DataFrame(rows)
    em["trade_date"] = em.EQUITY_RECORD_DATE.str[:10]
    em["symbol"] = em.SECUCODE
    pos = pd.concat(
        [
            pd.read_csv(p, usecols=["trade_date", "symbol"])
            for p in BASE.glob("*/positions.csv")
        ]
    ).drop_duplicates()
    held = em.merge(pos, on=["trade_date", "symbol"])
    held.to_csv(CACHE / "held.csv", index=False)
    keys = set(zip(held.symbol, held.EX_DIVIDEND_DATE.str[:4]))
    for p in BASE.glob("*/execution_issues.csv"):
        issues = pd.read_csv(p).query("side == 'CORPORATE_ACTION'")
        keys.update(zip(issues.symbol, issues.trade_date.str[:4]))
    task = CACHE / "extra.csv"
    if task.exists():
        keys.update(pd.read_csv(task, dtype=str).itertuples(index=False, name=None))
    download_terms(keys, CACHE / "bs")


def download_terms(keys, out):
    out.mkdir(exist_ok=True)
    missing = [(s, y) for s, y in sorted(keys) if not (out / f"{s}_{y}.csv").exists()]
    print(
        "symbol years, missing",
        len(keys),
        len(missing),
        flush=True,
    )
    if not missing:
        return
    assert bs.login().error_code == "0"
    try:
        for i, (s, y) in enumerate(missing):
            rs = bs.query_dividend_data(
                code=s[-2:].lower() + "." + s[:6], year=y, yearType="operate"
            )
            if rs.error_code != "0":
                raise RuntimeError(rs.error_msg)
            df = rs.get_data()
            if rs.error_code != "0":
                raise RuntimeError(rs.error_msg)
            df.to_csv(out / f"{s}_{y}.csv", index=False)
            if i % 25 == 0:
                print(i, s, y, len(df), flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
