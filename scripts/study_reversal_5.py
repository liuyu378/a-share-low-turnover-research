"""Evaluate CSI 500 five-day reversal using local BaoStock data, without trading."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_lab.evaluation.diagnostics import (
    add_execution_returns,
    add_forward_returns,
    annual_ic_summary,
    hac_mean_summary,
    information_coefficient,
    quantile_returns,
    summarize_ic,
    top_group_turnover,
)
from quant_lab.evaluation.preprocess import preprocess_factor
from quant_lab.factors.library import compute_factor
from quant_lab.reporting import markdown_table
from quant_lab.research.factor_suite import _prepare_market
from quant_lab.research.service import (
    code_version,
    dataset_version,
    file_digest,
    load_inputs,
    runtime_manifest,
)
from quant_lab.research.settings import FactorDefinition, load_research_settings

KEYS = ["trade_date", "symbol"]
SCORE = "factor_processed"
HORIZONS = (1, 5, 10, 20)


def build_panel(settings, path):
    # Truncate prices first so even the longest label stays inside the study.
    market = _prepare_market(load_inputs(path, settings), settings)
    scores = compute_factor(market, "reversal_5")
    eligible = market.loc[
        market["in_universe"] & market.trade_date.ge(settings.research_start_date), KEYS
    ]
    scores = preprocess_factor(
        eligible.merge(scores, on=KEYS, validate="one_to_one"),
        n_mad=settings.winsor_n_mad,
        neutralize_industry=False,
        neutralize_size=False,
    )
    daily = scores.groupby("trade_date")[SCORE].agg(eligible="size", valid="count")
    daily["coverage"] = daily.valid / daily.eligible
    failed = daily.index[daily.coverage < settings.minimum_factor_coverage]
    scores.loc[scores.trade_date.isin(failed), SCORE] = float("nan")
    # Label on the complete panel, including stocks that later leave the index.
    prices = market[KEYS + ["adj_open", "adj_close", "research_segment"]]
    return scores, daily, prices


def diagnose(scores, daily, prices, output):
    turnover = top_group_turnover(scores, SCORE)
    turnover.to_csv(output / "weekly_turnover.csv")
    summaries = []
    for horizon in HORIZONS:
        print(f"Evaluating {horizon} sessions", flush=True)
        for timing in ("open", "close"):
            if timing == "open":
                labels = add_execution_returns(prices, horizon)
                label = f"next_open_return_{horizon}d"
            else:
                labels = add_forward_returns(prices, horizon, price_col="adj_close")
                label = f"forward_return_{horizon}d"
            panel = scores.merge(
                labels[KEYS + [label]], on=KEYS, how="left", validate="one_to_one"
            )
            rank_ic = information_coefficient(panel, SCORE, label)
            daily[label] = rank_ic
            stats = summarize_ic(rank_ic, periods_per_year=252 / horizon)
            stats.update(hac_mean_summary(rank_ic, lags=max(4, horizon - 1)))
            summaries.append({"timing": timing, "days": horizon, **stats})
            if horizon == 5:
                daily[f"pearson_{timing}"] = information_coefficient(
                    panel, SCORE, label, method="pearson"
                )
                groups = quantile_returns(panel, SCORE, label, groups=5)
                groups.to_csv(output / f"groups_{timing}.csv", index=False)
                annual_ic_summary(rank_ic).to_csv(
                    output / f"annual_{timing}.csv", index=False
                )
    daily.to_csv(output / "daily_ic.csv")
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "summary.csv", index=False)
    return summary, turnover


def report(output, daily, summary, turnover, settings):
    primary = summary.query("timing == 'open' and days == 5").iloc[0]
    annual = pd.read_csv(output / "annual_open.csv")
    groups = pd.read_csv(output / "groups_open.csv")
    grouped = groups.pivot(
        index="trade_date", columns="quantile", values="next_open_return_5d"
    ).dropna()
    avg = grouped.mean()
    spread = avg.loc[5] - avg.loc[1]
    rank_ic = daily["next_open_return_5d"]
    same_dates = daily[["forward_return_5d", "next_open_return_5d"]].dropna()
    decay = summary.pivot(
        index="days", columns="timing", values="mean_ic"
    ).reset_index()
    decay.columns = ["持有期", "收盘 RankIC", "次日开盘 RankIC"]
    decay["持有期"] = decay["持有期"].astype(str)
    annual["year"] = annual["year"].astype(str)
    annual["days"] = annual["days"].astype(str)
    annual.columns = ["信号年", "平均 RankIC", "标准差", "正值比例", "有效日数"]
    label_coverage = groups.loc[groups.trade_date.isin(grouped.index)]
    observed = label_coverage.observed_count.sum() / label_coverage.assigned_count.sum()
    lines = [
        "# 中证 500 · 五日反转因子诊断",
        (
            f"探索期 {settings.research_start_date} 至 {settings.research_end_date}。"
            f"共 {rank_ic.count()} 个有效信号日，最后一个可评价信号日为 {rank_ic.last_valid_index():%Y-%m-%d}。"
        ),
        "## 研究问题",
        (
            "过去五个交易日跌幅越大的股票，随后五日的相对收益是否更高？"
            "固定正方向，分数为 1 − 复权收盘价(t) / 复权收盘价(t−5)。"
            "主标签为复权开盘价(t+6) / 复权开盘价(t+1) − 1。"
            "收盘对照为复权收盘价(t+5) / 复权收盘价(t) − 1。"
        ),
        "## 预测力与不确定性",
        (
            f"主标签平均 RankIC **{primary.mean_ic:+.4f}**，HAC 95% 区间 "
            f"[{primary.hac_ci_low:+.4f}, {primary.hac_ci_high:+.4f}]，"
            f"正值比例 {primary.win_rate:.1%}，Pearson IC {daily.pearson_open.mean():+.4f}。"
            f"按仓库年化口径计算的 RankICIR 为 {primary.icir:.3f}（均值 / 样本标准差 × √(252/5)）。"
        ),
        (
            f"相同的 {len(same_dates)} 个信号日上，收盘与次日开盘平均 RankIC 分别为 "
            f"{same_dates.forward_return_5d.mean():+.4f} 和 {same_dates.next_open_return_5d.mean():+.4f}。"
            "两个窗口的起点和终点均不同。每日标签重叠，五日均值区间使用 4 阶 Newey–West 标准误。"
        ),
        "## 五组收益与稳定性",
        (
            f"按信号日分数从低到高等分，组内等权。{len(grouped)} 个五组都有收益的日期上，"
            f"各组标签的平均值依次为 {'、'.join(f'{v:.3%}' for v in avg)}。"
            f"高分组减低分组为 **{spread * 10000:+.2f} 个基点**，组均值严格递增为"
            f"「{'是' if avg.diff().dropna().gt(0).all() else '否'}」。"
            f"这些日期的标签覆盖率为 {observed:.3%}。重叠的五日均值不能逐日复利。"
        ),
        markdown_table(annual),
        "## 持有期对照",
        markdown_table(decay),
        "各期限使用截止日内的全部有效标签，长窗口末端可评价日期更少。主检验固定为五日。",
        "## 样本与限制",
        (
            f"BaoStock 周度历史成分快照，2018 年末提供预热。上市至少 {settings.min_listed_days} 个交易日，"
            f"成交额至少 {settings.min_amount / 1e4:g} 万元。剔除 ST、停牌、状态未知及异常成交额样本。"
            f"截面按 {settings.winsor_n_mad:g} 倍稳健标准差截尾后标准化。"
            f"合格股票日均 {daily.eligible.mean():.1f} 只，日均因子覆盖率 {daily.coverage.mean():.3%}，"
            f"覆盖率门槛 {settings.minimum_factor_coverage:.0%}。周末高分前 20% 名单的平均单边更替率 {turnover.mean():.2%}。"
        ),
        (
            "成分缺口按已知子集研究。历史行业与市值中性化、第二数据源验价仍待完成。"
            "以上为无成本的探索性收益标签，未模拟实际成交。2025 年价格留作后续检验。"
        ),
    ]
    (output / "REPORT.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def main():
    settings = replace(
        load_research_settings(ROOT / "configs/research.yaml"),
        raw_dir="data/raw/baostock_2018_2025",
        processed_file="data/processed/baostock_zz500_daily.parquet",
        output_dir="reports/generated/reversal_5_diagnostics",
        preferred_index="000905.SH",
        history_start_date="2018-01-01",
        research_start_date="2019-01-01",
        research_end_date="2024-12-31",
        factors=(FactorDefinition("reversal_5", 1.0),),
        minimum_valid_factors=1,
        neutralize_size=False,
        neutralize_industry=False,
        forward_periods=5,
        groups=5,
    )
    path = ROOT / settings.processed_file
    version = dataset_version(path)
    base = ROOT / settings.output_dir
    base.mkdir(parents=True, exist_ok=True)
    run = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=base) as directory:
        output = Path(directory)
        scores, daily, prices = build_panel(settings, path)
        summary, turnover = diagnose(scores, daily, prices, output)
        report(output, daily, summary, turnover, settings)
        metadata = {
            "dataset": version,
            "settings": asdict(settings),
            "horizons": HORIZONS,
            "code": code_version(ROOT),
            "script": file_digest(Path(__file__)),
            "runtime": runtime_manifest(),
        }
        (output / "run.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        output.rename(run)
    print(run / "REPORT.md")


if __name__ == "__main__":
    main()
