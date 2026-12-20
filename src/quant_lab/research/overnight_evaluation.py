"""Monthly diagnostics, matched-horizon comparisons and head-of-list checks."""

import numpy as np
import pandas as pd

from quant_lab.evaluation.diagnostics import (
    hac_mean_summary,
    information_coefficient,
    quantile_returns,
    summarize_ic,
)
from quant_lab.factors.overnight import FACTORS
from quant_lab.models.overnight_ranking import top_metrics
from quant_lab.research.overnight_ml import KEYS


def ic_table(frame, names, target, method="spearman"):
    return pd.DataFrame(
        {
            name: information_coefficient(frame, name, target, method=method)
            for name in names
        }
    )


def forward_labels(panel, market, sessions):
    """Map exact market-session endpoints; never skip forward to replace a halt."""
    prices = market.set_index(KEYS, verify_integrity=True)
    segment = prices.reindex(
        pd.MultiIndex.from_frame(panel[KEYS])
    ).research_segment.to_numpy()

    def endpoint(dates, column):
        index = pd.MultiIndex.from_arrays([dates, panel.symbol], names=KEYS)
        rows = prices.reindex(index).set_axis(panel.index)
        good = (
            rows.is_suspended_known.eq(True)
            & rows.is_suspended.eq(False)
            & rows.research_segment.eq(segment)
            & rows[column].gt(0)
        )
        return rows[column].where(good)

    labels = panel[KEYS + ["OLD", "NEW", "future_return"]].copy()
    labels["close_month"] = (
        endpoint(panel.exit, "adj_close") / endpoint(panel.trade_date, "adj_close") - 1
    )
    opening = endpoint(panel.entry, "adj_open")
    for days in [1, 5, 10, 20]:
        exit_date = panel.trade_date.map(sessions.to_series().shift(-(days + 1)))
        labels[f"open_{days}d"] = endpoint(exit_date, "adj_open") / opening - 1
    return labels


def factor_diagnostics(panel, market, sessions, output):
    output.mkdir()
    ic = ic_table(panel, FACTORS, "future_return")
    linear = ic_table(panel, FACTORS, "future_return", "pearson")
    ic.to_csv(output / "monthly_rank_ic.csv")
    linear.to_csv(output / "monthly_ic.csv")
    year = panel.groupby("trade_date").exit.first().dt.year
    ic.groupby(year).mean().to_csv(output / "annual_rank_ic.csv")
    rows = []
    for name in FACTORS:
        stats = summarize_ic(ic[name], periods_per_year=12)
        rows.append(
            {
                "factor": name,
                "pearson": linear[name].mean(),
                **stats,
                **hac_mean_summary(ic[name], lags=3),
            }
        )
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    paired = -ic.NEW_Overnight - ic.OLD_Overnight
    periods = pd.DataFrame(
        {"gain": paired, "exit": panel.groupby("trade_date").exit.first()}
    )
    periods["period"] = np.select(
        [periods.exit.lt("2022-08-01"), periods.exit.lt("2022-09-01")],
        ["overlap", "publication_month"],
        default="later",
    )
    comparisons = {
        k: hac_mean_summary(v.gain, lags=3) for k, v in periods.groupby("period")
    }
    comparisons["all"] = hac_mean_summary(paired, lags=3)
    pd.DataFrame(comparisons).T.to_csv(output / "paired_gain.csv")
    ranks = panel.groupby("trade_date")[FACTORS].rank()
    correlation = ranks.groupby(panel.trade_date).corr().groupby(level=1).mean()
    correlation.to_csv(output / "correlation.csv")
    deciles = []
    for name in ["OLD_Overnight", "NEW_Overnight"]:
        groups = quantile_returns(panel, name, "future_return", groups=10)
        deciles.append(groups.assign(factor=name))
    pd.concat(deciles).to_csv(output / "deciles.csv", index=False)
    labels = forward_labels(panel, market, sessions)
    rows = []
    for columns in [
        ["future_return", "close_month"],
        [f"open_{h}d" for h in (1, 5, 10, 20)],
    ]:
        common = labels.dropna(subset=columns)
        for col in columns:
            for sample, frame in [("available", labels), ("matched", common)]:
                values = ic_table(frame, ["OLD", "NEW"], col)
                rows.append(
                    {
                        "label": col,
                        "sample": sample,
                        "observations": frame[col].count(),
                        "OLD": values.OLD.mean(),
                        "negative_NEW": values.NEW.mean(),
                    }
                )
    pd.DataFrame(rows).to_csv(output / "horizons.csv", index=False)


def decile_turnover(scores):
    """Use all signal months, including the month with no future label yet."""
    ordered = scores.sort_values(KEYS)
    result = {}
    for factor, group in [("OLD_Overnight", 10), ("NEW_Overnight", 1)]:
        ranks = ordered.groupby("trade_date")[factor].rank(method="first")
        buckets = ranks.groupby(ordered.trade_date).transform(
            lambda values: pd.qcut(values, 10, labels=False) + 1
        )
        picks = ordered.loc[buckets.eq(group)].groupby("trade_date").symbol.agg(set)
        result[f"{factor}_Q{group}"] = pd.Series(
            [len(old - new) / len(old) for old, new in zip(picks.iloc[:-1], picks.iloc[1:])],
            index=picks.index[1:],
        )
    return pd.DataFrame(result)


def evaluate_predictions(pred, panel, output):
    names = [name for name in pred if name not in KEYS + ["exit"]]
    data = pred.merge(
        panel[KEYS + ["future_return", "entry"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    ic = ic_table(data, names, "future_return")
    ic.to_csv(output / "monthly_rank_ic.csv")
    records, groups = [], []
    for name in names:
        quantiles = quantile_returns(data, name, "future_return", groups=10)
        groups.append(quantiles.assign(model=name))
        for date, day in data.groupby("trade_date"):
            stats = top_metrics(day, name, 20)
            boundary = day[name].nlargest(20).min()
            better = day[name].gt(boundary)
            tied = day[name].eq(boundary)
            fraction = (20 - better.sum()) / tied.sum()
            weights = better.astype(float) + fraction * tied
            ret = day.future_return
            observed = weights[ret.notna()].sum()
            neutral = (
                (ret * weights).sum() / observed - ret.mean() if observed else np.nan
            )
            records.append(
                {
                    "trade_date": date,
                    "model": name,
                    "year": day.exit.iloc[0].year,
                    "rank_ic": ic.at[date, name],
                    "tie_at_cutoff": fraction < 1,
                    "neutral_excess": neutral,
                    **stats,
                }
            )
    monthly = pd.DataFrame(records)
    monthly.to_csv(output / "monthly_metrics.csv", index=False)
    pd.concat(groups).to_csv(output / "deciles.csv", index=False)
    metrics = ["rank_ic", "ndcg", "top_excess", "neutral_excess"]
    summary = monthly.groupby("model")[metrics].mean()
    summary["rank_icir"] = ic.mean() / ic.std() * np.sqrt(12)
    summary.to_csv(output / "rank_summary.csv")
    monthly.groupby(["model", "year"])[metrics].mean().to_csv(
        output / "annual_metrics.csv"
    )
    deltas = []
    for metric in metrics[:3]:
        wide = monthly.pivot(index="trade_date", columns="model", values=metric)
        for name in names:
            for benchmark in ["Base", "NEW"]:
                if benchmark in names and name != benchmark:
                    deltas.append(
                        {
                            "model": name,
                            "benchmark": benchmark,
                            "metric": metric,
                            **hac_mean_summary(wide[name] - wide[benchmark], lags=3),
                        }
                    )
    pd.DataFrame(deltas).to_csv(output / "paired_deltas.csv", index=False)
    return data
