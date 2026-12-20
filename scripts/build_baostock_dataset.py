"""Build and strictly audit the free BaoStock CSI 500 daily panel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.data.audit import audit_daily_data, write_audit_report
from quant_lab.data.market_dataset import file_sha256
from quant_lab.data.research_prices import prepare_price_panel
from quant_lab.data.schema import validate_daily_frame
from quant_lab.data.storage import write_table
from quant_lab.universe.filters import attach_index_membership

RAW_COLUMNS = [
    "trade_date", "symbol", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turnover_rate", "is_st", "is_suspended",
    "is_st_known", "is_suspended_known",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/baostock_example")
    parser.add_argument(
        "--output", default="data/processed/baostock_zz500_daily.parquet"
    )
    args = parser.parse_args()
    source = ROOT / args.input
    download = json.loads((source / "download_manifest.json").read_text(encoding="utf-8"))
    files = sorted((source / "daily").glob("*.parquet"))
    if download["failures"] or not files or len(files) != download["symbols"]:
        raise SystemExit("BaoStock download is incomplete; resume it before building the panel.")
    raw = pd.concat(
        (pd.read_parquet(path, columns=RAW_COLUMNS) for path in files),
        ignore_index=True,
    )
    # The raw client estimates bands, so treat them as unavailable exchange quotes.
    raw = raw.assign(up_limit=float("nan"), down_limit=float("nan"))
    calendar = pd.read_parquet(source / "trade_calendar.parquet")
    sessions = pd.DatetimeIndex(calendar.loc[calendar["is_trading_day"], "trade_date"])
    basics = pd.read_parquet(source / "stock_basic.parquet", columns=["code", "ipoDate"])
    membership = pd.read_parquet(source / "zz500_membership.parquet")
    market = prepare_price_panel(raw, sessions, basics)
    del raw
    market = attach_index_membership(market, membership)
    market["in_zz500"] = market["in_index"]
    market["is_usable_market_data"] = ~market["amount_outside_price_range"]

    expected = membership.groupby("trade_date")["symbol"].nunique().sort_index()
    expected = expected.reindex(sessions, method="ffill")
    if expected.isna().any():
        raise SystemExit("Historical membership is missing at the start of the calendar.")
    observed = market.groupby("trade_date")["in_zz500"].sum().reindex(sessions, fill_value=0)
    coverage = pd.DataFrame({"snapshot_members": expected, "members_with_rows": observed})
    coverage["missing_member_rows"] = expected - observed
    market["membership_complete"] = market["trade_date"].map(expected.eq(500)).astype(bool)

    validation = validate_daily_frame(market)
    market.attrs["provider"] = "baostock"
    audit = audit_daily_data(
        market, expected_trade_dates=sessions, expected_latest_symbols=int(expected.iloc[-1])
    )
    output = ROOT / args.output
    audit_dir = output.parent / "baostock_audit"
    write_audit_report(audit, audit_dir)
    write_table(coverage.rename_axis("trade_date").reset_index(), audit_dir / "membership_coverage.csv")
    if audit.has_errors:
        raise SystemExit(f"Audit failed; inspect {audit_dir / 'audit.md'}")

    write_table(market, output)
    warning = "BaoStock 周度历史成分快照近似，未知交易状态和异常成交额保留标记。"
    manifest = {
        **audit.summary,
        "provider": "baostock",
        "preferred_index": "000905.SH",
        "price_research_ready": True,
        "sha256": file_sha256(output),
        "incomplete_snapshot_sessions": int(expected.lt(500).sum()),
        "missing_member_rows": int(coverage["missing_member_rows"].sum()),
        "amount_anomaly_rows": int(market["amount_outside_price_range"].sum()),
        "research_warning": warning,
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Wrote {validation.rows:,} rows / {validation.symbols:,} symbols to {output}"
    )
    print(f"Strict audit passed. See {audit_dir / 'audit.md'}")


if __name__ == "__main__":
    main()
