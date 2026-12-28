"""Offline replay of published ranks, rebalance decisions and account flows."""

from hashlib import sha256

import numpy as np
import pandas as pd
from check_lowturn_inference import DATA, R, hac

LABELS = ["T20", "Multi", "T20+Risk", "Multi+Risk"]
# Each digest was computed from the original engine's target sets, before export.
TARGETS = [
    "498cac75e2675f1462818eb77981984ffd4e3e2b25da166b09b9325dfc0dd35e",
    "1c9bf77552a4d4cc511b3aaa13e93e96d925e24c1ef2e30772d08e0308934dea",
    "2679d8c347d4818637ba24b6fe54731b5a6d4feafb463c673c1bd16e046cb28e",
    "c354baa28edf59bedbc3dce1ec71c44a56ec585246fd36e937937c466669b5da",
]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def history():
    m = pd.read_csv(DATA / "monthly.csv")
    check(
        m.month.tolist()
        == list(pd.period_range("2010-01", "2025-12", freq="M").astype(str)),
        "months",
    )
    raw, partial = m.ic_, m.ic_N_VQD
    p = hac(partial, lag=6, delta=True)[-1]
    dec = pd.read_csv(DATA / "deciles.csv").pivot(
        index="month", columns="decile", values="relative"
    )
    check(dec.shape == (192, 10) and dec.index.tolist() == m.month.tolist(), "deciles")
    avg = dec.mean()
    share = -avg[10] / (avg[1] - avg[10])
    cross = pd.read_csv(DATA / "double_sort.csv")
    hot = cross.loc[(cross.bucket == 5) & (cross.turn == 5), "relative"].mean()
    metrics = [
        raw.mean(),
        raw.mean() / raw.std(),
        raw[:96].mean(),
        raw[96:].mean(),
        partial[:96].mean(),
        partial[96:].mean(),
        share,
        hot,
    ]
    expected = [0.0768, 0.458, 0.0767, 0.0770, 0.0680, 0.0275, 0.624, -0.0096]
    digits = [4, 3, 4, 4, 4, 4, 3, 4]
    check(
        [round(x, n) for x, n in zip(metrics, digits)] == expected and p < 0.001,
        "historical statistics",
    )
    print(
        f"RankIC {metrics[0]:.4f}, monthly ICIR {metrics[1]:.3f}, high-turn share {share:.1%}, hot {hot:.2%}"
    )
    print(
        f"Raw {metrics[2]:.4f} -> {metrics[3]:.4f}, partial {metrics[4]:.4f} -> {metrics[5]:.4f}, HAC p={p:.6f}"
    )
    nav = pd.read_csv(DATA / "nav.csv", index_col=0)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (12 / len(m)) - 1
    models = pd.read_csv(DATA / "models.csv", index_col="name").cagr
    np.testing.assert_allclose(cagr[["T20", "H00905"]], models[["LowTurn", "H00905"]])
    tested = models[["RidgeAll", "RidgeLiq", "Base", "OnlyLiq", "Liq", "All"]]
    check(cagr.T20 > tested.max(), "model comparison")
    print(
        f"T20 {cagr.T20:.2%}, H00905 {cagr.H00905:.2%}, highest model CAGR {tested.max():.2%}"
    )


def signals(x):
    def rank(v):
        return v.groupby(x.date).rank(pct=True) * 2 - 1

    # Preserve the original float32 tie convention at the final ranking step.
    multi = x[["T20", "turn40", "median60"]].mean(axis=1)
    risk = rank(x.vol60 + x.beta60)
    return [x.T20] + [
        rank(v.astype("float32"))
        for v in (4 * multi, 4 * x.T20 + risk, 4 * multi + risk)
    ]


def select(x, score, i):
    ordered = x.assign(score=score).sort_values(
        ["date", "score", "id"], ascending=[True, False, True]
    )
    lines = []
    for date, group in ordered.groupby("date"):
        retain = group.head(30).loc[lambda z: z[f"held{i}"] == 1, "id"].tolist()
        chosen = (retain + [j for j in group.id if j not in retain])[:20]
        lines.append(f"{date}," + ",".join(map(str, sorted(chosen))))
    check(
        sha256("\n".join(lines).encode()).hexdigest() == TARGETS[i],
        LABELS[i] + " targets",
    )
    return lines


def load_ranks():
    return pd.read_csv(
        DATA / "comparison_ranks.csv.gz",
        float_precision="round_trip",
        dtype=dict.fromkeys(["T20", "turn40", "vol60", "beta60"], "float32"),
    )


def replay():
    x = load_ranks()
    flow = pd.read_csv(DATA / "comparison_cash.csv", index_col="date", parse_dates=True)
    check(
        flow.index.is_monotonic_increasing
        and flow.index.is_unique
        and not flow.isna().any().any(),
        "ledger",
    )
    ends = flow.groupby(flow.index.to_period("M")).tail(1).index
    check(len(ends) == 132 and ends[-1] == pd.Timestamp("2026-11-30"), "dates")
    check(
        sorted(x.date.unique()) == ends[:-1].strftime("%Y-%m-%d").tolist(),
        "signal dates",
    )
    check(not x.duplicated(["date", "id"]).any() and len(x) == 63490, "panel")
    out = R / "turnover_comparison"
    out.mkdir(exist_ok=True, parents=True)
    nav = pd.DataFrame({"H00905": flow.benchmark})
    rows = []
    for i, score in enumerate(signals(x)):
        lines = select(x, score, i)
        (out / f"targets{i}.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
        f = flow.filter(regex=f"{i}$").rename(columns=lambda col: col[:-1])
        # Income becomes an asset at ex-date. Include outstanding receivables once.
        balance = 1e6 + (f.sell - f.buy - f.fee - f.tax + f.income).cumsum()
        equity = balance + f.value
        nav[LABELS[i]] = equity / 1e6
        r = equity.pct_change().iloc[1:]
        active = r - flow.benchmark.pct_change().iloc[1:]
        rows.append(
            [
                nav[LABELS[i]].iloc[-1] ** (12 / (len(ends) - 1)) - 1,
                np.sqrt(252) * r.mean() / r.std(),
                np.sqrt(252) * active.mean() / active.std(),
                ((f.buy + f.sell) / equity).sum() * 126 / len(r),
                (equity / equity.cummax() - 1).min(),
            ]
        )
    result = pd.DataFrame(
        rows, index=LABELS, columns=["CAGR", "Sharpe", "IR", "Turnover", "MDD"]
    )
    np.testing.assert_allclose(
        result,
        [
            [0.0576306703, 0.410720994, 0.326302116, 3.206511015, -0.379944875],
            [0.051820214, 0.379875766, 0.286142674, 2.313615805, -0.343358204],
            [0.068557396, 0.490515774, 0.357231062, 3.093807795, -0.375099886],
            [0.091539867, 0.613790145, 0.495476617, 2.518181950, -0.362309733],
        ],
        atol=1e-8,
        rtol=0,
    )
    annual = nav.groupby(nav.index.year).last().pct_change().iloc[1:]
    for name, table in [("nav", nav), ("annual", annual), ("metrics", result)]:
        table.to_csv(out / (name + ".csv"))
    print(result.to_string(float_format="{:.5f}".format))
    print((annual * 100).round(2))
    without_2024 = (1 + annual.drop(2024)).prod() ** (12 / (len(ends) - 13)) - 1
    print("CAGR excluding 2024 (%):", (without_2024 * 100).round(2).to_dict())
    print(f"OK: {len(rows)} x {len(ends) - 1} target sets, {len(flow) - 1} return days")


if __name__ == "__main__":
    history()
    replay()
