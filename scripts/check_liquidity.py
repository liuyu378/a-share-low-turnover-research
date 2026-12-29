"""Reproduce overnight-feature comparisons from public monthly aggregates."""

import argparse

import numpy as np
import pandas as pd
from check_lowturn_inference import DATA, ROOT, R, bootstrap, hac

NAMES = ["Base", "OnlyLiq", "Liq", "All", "RidgeAll", "RidgeLiq", "T20", "T40"]
FILE = DATA / "liquidity_monthly.csv"


def replay_zero():
    """Run the same engine on local archives without touching the net ledgers."""
    import study_long_controls as engine

    original = engine.OUT
    try:
        for study, names in [
            (
                "long_controls_v1",
                ["Base", "OnlyLiq", "Liq", "All", "RidgeAll", "RidgeLiq", "LowTurn"],
            ),
            ("lowturn_v1", ["T40"]),
        ]:
            engine.OUT = R / study
            dest = R / "liquidity_check/gross" / study / "final"
            engine.replay_worker((names, "final"), mode="zero", destination=dest)
    finally:
        engine.OUT = original


def export():
    """Read local research archives. Never export individual observations."""
    src = R / "long_controls_v1"
    keys = ["trade_date", "symbol"]
    scores = pd.read_parquet(src / "scores.parquet").set_index(keys).sort_index()
    cols = keys + ["NEW", "part_5", "part_1", "future_return"]
    raw = (
        pd.concat(
            [
                pd.read_parquet(
                    ROOT / f"data/processed/long_controls/sample_{y}.parquet",
                    columns=cols,
                )
                for y in range(2009, 2026)
            ]
        )
        .set_index(keys)
        .reindex(scores.index)
    )
    np.testing.assert_allclose(raw.NEW, raw.part_5 - raw.part_1, atol=1e-10)
    np.testing.assert_allclose(scores.future_return, raw.future_return, equal_nan=True)
    scores["NEW"] = raw.NEW
    scores["T20"] = scores.LowTurn
    scores["T40"] = pd.read_parquet(R / "lowturn_v1/scores.parquet").set_index(keys).T40
    signals = ["NEW", *NAMES]
    if scores[signals].isna().any().any():
        raise ValueError("Incomplete scores")
    panel = scores[signals + ["future_return"]].dropna()
    rank = panel.groupby(level=0).apply(
        lambda a: a.rank().corr().future_return.loc[signals]
    )
    rank.index = rank.index.to_period("M") + 1
    data = rank.add_suffix("_rank")
    for name in NAMES:
        folder = "lowturn_v1" if name == "T40" else "long_controls_v1"
        code = "LowTurn" if name == "T20" else name
        for mode, base in [("net", R), ("zero", R / "liquidity_check/gross")]:
            path = base / folder / "final" / f"{code}_{mode}"
            daily = pd.read_csv(
                path / "equity.csv", index_col=0, parse_dates=True
            ).equity
            ret = daily.groupby(daily.index.to_period("M")).last().pct_change().iloc[1:]
            pd.testing.assert_index_equal(ret.index, data.index, check_names=False)
            data[name + "_" + mode] = ret
            if mode == "net":
                tr = pd.read_csv(path / "trades.csv", parse_dates=["trade_date"])
                value = tr.trade_date.map(daily)
                if value.isna().any():
                    raise ValueError("Unmatched trade")
                data[name + "_turn"] = (
                    (tr.gross / value / 2)
                    .groupby(tr.trade_date.dt.to_period("M"))
                    .sum()
                    .reindex(ret.index, fill_value=0)
                )
    data.to_csv(FILE, index_label="month", float_format="%.15g", lineterminator="\n")


def run():
    m = pd.read_csv(FILE, index_col="month")
    if (
        m.index.tolist()
        != pd.period_range("2010-01", "2025-12", freq="M").astype(str).tolist()
        or not np.isfinite(m.values).all()
    ):
        raise ValueError("Expected 192 complete months")
    pool = pd.read_csv(DATA / "candidates.csv", index_col="month")
    bench = pd.read_csv(DATA / "monthly.csv", index_col="month").bench
    rows = []
    for name in NAMES:
        net = m[name + "_net"]
        np.testing.assert_allclose(net, (pool[name] + bench).loc[m.index], atol=1e-10)
        cagr = np.expm1(np.log1p(net).mean() * 12)
        gross = np.expm1(np.log1p(m[name + "_zero"]).mean() * 12)
        rows.append(
            [
                name,
                m[name + "_rank"].mean(),
                cagr,
                gross,
                gross - cagr,
                m[name + "_turn"].mean() * 12,
                hac(m.T20_net - net)[-1] if name != "T20" else np.nan,
            ]
        )
    result = pd.DataFrame(
        rows, columns=["name", "RankIC", "net", "zero", "drag", "turnover", "p_vs_T20"]
    ).set_index("name")
    delta = pd.DataFrame(
        {
            "net": m.Liq_net - m.Base_net,
            "rankIC": m.Liq_rank - m.Base_rank,
            "log": np.log1p(m.Liq_net) - np.log1p(m.Base_net),
        }
    )
    test = pd.DataFrame(
        [[k, lag, *hac(v, lag)] for k, v in delta.items() for lag in [3, 6, 12]],
        columns=["metric", "lag", "mean", "se", "low", "high", "t", "p"],
    )
    blocks = bootstrap(delta)[["block", "strategy", "p_single"]]
    # Paired circular blocks, uncentered percentile interval for the CAGR gap.
    idx = (
        np.random.default_rng(202512).integers(0, 192, (10000, 32, 1)) + np.arange(6)
    ) % 192
    growth = np.log1p(m[["Base_net", "Liq_net"]].to_numpy())[idx].sum(axis=(1, 2)) / 16
    ci = np.quantile(np.exp(growth[:, 1]) - np.exp(growth[:, 0]), [0.025, 0.975])
    gain = m.Liq_rank.mean() / m.Base_rank.mean() - 1
    main = test[test.lag == 6].set_index("metric")
    np.testing.assert_allclose(
        [m.NEW_rank.mean(), gain, *main.p, *ci],
        [0.032774, 0.56068, 0.469725, 0.000163, 0.390091, -0.026684, 0.061289],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        result.loc[["T20", "RidgeLiq", "T40"], ["net", "zero", "turnover"]],
        [
            [0.109164, 0.120302, 3.703013],
            [0.105382, 0.120311, 5.142811],
            [0.120574, 0.129076, 2.885731],
        ],
        atol=1e-6,
    )
    dest = R / "liquidity_check"
    dest.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest / "accounts.csv")
    test.to_csv(dest / "paired.csv", index=False)
    blocks.to_csv(dest / "bootstrap.csv", index=False)
    print(result.round(6))
    print(main)
    print(
        f"NEW RankIC {m.NEW_rank.mean():.4f}, relative gain {gain:.1%}, CAGR gap 95% CI {ci[0]:.2%} to {ci[1]:.2%}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", action="store_true", help="Refresh from local archives"
    )
    parser.add_argument(
        "--zero", action="store_true", help="Replay local zero-cost accounts"
    )
    args = parser.parse_args()
    if args.zero:
        replay_zero()
    if args.export:
        export()
    run()
