import json

from fetch_04_income import fetch
from fetch_turn_holdout import p


def main():
    for page in range(1, 40):
        data = json.loads(
            fetch(
                f"events{page}.json",
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                cache=p,
                reportName="RPT_SHAREBONUS_DET",
                columns="ALL",
                pageSize=500,
                pageNumber=page,
                sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",
                sortTypes="1,1",
                filter="(EX_DIVIDEND_DATE>='2026-01-01')(EX_DIVIDEND_DATE<='2026-11-30')",
            )
        )["result"]
        if page >= data["pages"]:
            break
    print(page, data["count"])


if __name__ == "__main__":
    main()
