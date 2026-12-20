import json

from fetch_04_income import ROOT, fetch

p = ROOT / "data/raw/turn_annual"
p.mkdir(exist_ok=True)
for y in range(2007, 2025):
    rows = []
    for page in range(1, 100):
        obj = json.loads(
            fetch(
                f"{y}_{page}.json",
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                cache=p,
                reportName="RPT_LICO_FN_CPD",
                columns="ALL",
                pageSize=500,
                pageNumber=page,
                sortColumns="SECURITY_CODE",
                sortTypes="1",
                filter=f"(REPORTDATE='{y}-12-31')",
            )
        )["result"]
        rows.extend(obj["data"])
        if page >= obj["pages"]:
            break
    print(y, len(rows), flush=True)
    assert len(rows) == obj["count"]
