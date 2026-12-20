"""Rebuild the CSI 500 overnight study from locally audited BaoStock prices."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.backtest.engine import BacktestConfig
from quant_lab.data.baostock_client import derive_open_limit_flags
from quant_lab.factors.overnight import build_month_end, overnight_pairs
from quant_lab.research.overnight_attribution import attribute_base
from quant_lab.research.overnight_evaluation import (
    decile_turnover,
    evaluate_predictions,
    factor_diagnostics,
)
from quant_lab.research.overnight_ml import FEATURES, KEYS, monthly_panel
from quant_lab.research.overnight_portfolio import run_accounts
from quant_lab.research.overnight_training import (
    FEATURE_SETS,
    add_features,
    rolling_predictions,
)
from quant_lab.research.service import (
    code_version,
    dataset_version,
    file_digest,
    runtime_manifest,
)
from quant_lab.utils.config import load_config

RAW = ROOT / "data/raw/baostock_2018_2025"
PRICES = ROOT / "data/processed/baostock_zz500_daily.parquet"
START = pd.Timestamp("2019-01-01")
END = pd.Timestamp("2024-12-31")
YEARS = (2022, 2023, 2024)


def load_market(end=END):
    columns = KEYS + [
        "open",
        "close",
        "preclose",
        "adj_open",
        "adj_close",
        "research_segment",
        "in_zz500",
        "amount",
        "turnover_rate",
        "amount_outside_price_range",
        "is_st",
        "listing_age_sessions",
        "is_st_known",
        "is_suspended",
        "is_suspended_known",
        "is_limit_up",
        "is_limit_down",
        "limit_status_known",
        "is_usable_market_data",
        "up_limit",
        "down_limit",
    ]
    filters = [
        ("trade_date", ">=", pd.Timestamp("2018-01-01")),
        ("trade_date", "<=", end),
    ]
    calendar = pd.read_parquet(RAW / "trade_calendar.parquet", filters=filters)
    sessions = pd.DatetimeIndex(
        calendar.loc[calendar.is_trading_day, "trade_date"]
    ).sort_values()
    market = pd.read_parquet(PRICES, columns=columns, filters=filters)
    if (
        not sessions.equals(pd.DatetimeIndex(sorted(market.trade_date.unique())))
        or sessions.empty or sessions[-1] != end
    ):
        raise ValueError("The price panel does not cover the study calendar")
    # Older cached panels predate the STAR receipt band correction.
    receipt = market.symbol.str.startswith("689")
    if receipt.any():
        revised = derive_open_limit_flags(market.loc[receipt])
        for field in [
            "up_limit",
            "down_limit",
            "is_limit_up",
            "is_limit_down",
            "limit_status_known",
        ]:
            market.loc[receipt, field] = revised[field]
    market["in_index"] = market.in_zz500
    return market, sessions


def run(output, factors_only):
    version = dataset_version(PRICES)
    if version["provider"] != "baostock":
        raise ValueError("Expected the audited BaoStock CSI 500 market file")
    sources = [
        RAW / "trade_calendar.parquet",
        RAW / "zz500_membership.parquet",
        ROOT / "configs/ml_research.yaml",
        ROOT / "configs/research.yaml",
        Path(__file__),
    ]
    hashes = {
        str(path.resolve().relative_to(ROOT)): file_digest(path) for path in sources
    }
    original_code = code_version(ROOT)
    market, sessions = load_market()
    dates = sessions[sessions >= START].to_series()
    month_ends = pd.DatetimeIndex(dates.groupby(dates.dt.to_period("M")).max())
    if len(month_ends) != 72:
        raise ValueError("Expected 72 month ends from 2019 through 2024")
    pairs = overnight_pairs(market, sessions)
    factors = pd.concat(
        [build_month_end(pairs, t) for t in month_ends], ignore_index=True
    )
    del pairs
    factors.to_parquet(output / "factors.parquet", index=False)
    membership = pd.read_parquet(
        RAW / "zz500_membership.parquet",
        columns=KEYS,
        filters=[("trade_date", "<=", END)],
    )
    coverage = factors.groupby("trade_date").agg(
        observed=("symbol", "size"),
        eligible=("eligible", "sum"),
        old_valid=("OLD_Overnight", "count"),
        new_valid=("NEW_Overnight", "count"),
    )
    coverage["members"] = (
        membership.groupby("trade_date")
        .symbol.nunique()
        .reindex(month_ends, method="ffill")
        .to_numpy()
    )
    coverage["eligible_coverage"] = coverage.new_valid / coverage.eligible
    coverage.to_csv(output / "coverage.csv")
    study_dates = sessions[sessions >= month_ends[0]]
    study_market = market.loc[market.trade_date.ge(month_ends[0])]
    panel = monthly_panel(factors, study_market, study_dates)
    print(
        f"Monthly factors: {len(factors):,} rows. Evaluating {len(panel):,} common signals.",
        flush=True,
    )
    factor_diagnostics(panel, study_market, study_dates, output / "diagnostics")
    eligible = factors.loc[factors.eligible & factors.NEW_Overnight.notna()]
    decile_turnover(eligible).to_csv(output / "diagnostics/monthly_turnover.csv")
    config = load_config(ROOT / "configs/research.yaml")
    costs = BacktestConfig(**config["backtest"])
    terms = {**config["portfolio"], "rebalance_frequency": "M"}
    if (terms["top_n"], terms["exit_rank"], terms["max_weight"]) != (20, 30, 0.05):
        raise ValueError(
            "This study compares Top 20 with a rank-30 exit buffer and 5% target cap"
        )
    manifest = {
        "dataset": version,
        "hashes": hashes,
        "code": original_code,
        "runtime": runtime_manifest(),
        "start": str(START.date()),
        "end": str(END.date()),
        "factors_only": factors_only,
        "costs": asdict(costs),
        "portfolio": terms,
        "factor_sha256": file_digest(output / "factors.parquet"),
    }
    if not factors_only:
        _, _, audits = run_accounts(
            panel,
            study_market,
            ["OLD", "NEW"],
            terms,
            costs,
            output / "factor_accounts",
        )
        manifest["factor_audits"] = audits
        work = add_features(panel, market)
        work[KEYS + FEATURE_SETS["All"]].to_parquet(
            output / "features.parquet", index=False
        )
        ml = load_config(ROOT / "configs/ml_research.yaml")
        seed = config["project"]["random_seed"]
        pred = rolling_predictions(work, YEARS, ml["models"], seed, output)
        data = evaluate_predictions(pred, work, output)
        names = ["OLD", "NEW", "Ridge", "LambdaRank", *FEATURE_SETS]
        nav, books, audits = run_accounts(
            pred, study_market, names, terms, costs, output / "accounts", ml=True
        )
        attribute_base(
            data, study_market, nav, books, costs, terms, output / "attribution"
        )
        manifest.update(
            years=YEARS,
            models=ml["models"],
            features=FEATURES,
            experiments=FEATURE_SETS,
            seed=seed,
            portfolio_audits=audits,
        )
    if (
        code_version(ROOT) != original_code
        or dataset_version(PRICES) != version
        or any(file_digest(ROOT / path) != value for path, value in hashes.items())
    ):
        raise RuntimeError("An input changed while the research was running")
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--factors-only",
        action="store_true",
        help="Stop after monthly factor diagnostics",
    )
    args = parser.parse_args()
    parent = ROOT / "reports/generated/overnight_study"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        run(Path(tmp), args.factors_only)
        destination = parent / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        Path(tmp).rename(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
