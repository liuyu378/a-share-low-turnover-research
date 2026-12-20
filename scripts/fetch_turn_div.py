import json

from fetch_04_income import ROOT, fetch

p = ROOT / "data/raw/turn_annual"
for page in range(1, 100):
    obj = json.loads(
        fetch(
            f"div_{page}.json",
            "https://datacenter-web.eastmoney.com/api/data/v1/get",
            cache=p,
            reportName="RPT_SHAREBONUS_DET",
            columns="ALL",
            pageSize=500,
            pageNumber=page,
            sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",
            sortTypes="1,1",
            filter="(EX_DIVIDEND_DATE>='2009-01-01')(EX_DIVIDEND_DATE<='2009-12-31')",
        )
    )["result"]
    if page >= obj["pages"]:
        break
print(obj["count"])
