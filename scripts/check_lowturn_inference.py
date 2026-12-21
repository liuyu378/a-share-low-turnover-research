"""Exploratory inference. Default uses public data. --local adds archived strategies and pairs."""

import argparse
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/lowturn/data"
R = ROOT / "reports/generated"
OUT = R / "lowturn_inference"
B = 10000


def monthly(path):
    nav = pd.read_csv(path, index_col=0, parse_dates=True)
    assert (
        nav.index.is_unique
        and nav.index.is_monotonic_increasing
        and nav.notna().all().all()
    )
    ret = (
        nav.groupby(nav.index.to_period("M"))
        .last()
        .pct_change(fill_method=None)
        .iloc[1:]
    )
    ret.index = ret.index.astype(str)
    return ret.drop(columns="H00905").sub(ret.H00905, axis=0)


def hac(x, lag=6, delta=False):
    x = np.asarray(x, float)
    assert not np.isinf(x).any()

    def score(v):
        # Retain calendar gaps in the lag products; only observations enter the mean.
        n = np.isfinite(v).sum()
        assert n > 0
        return np.nan_to_num(v - np.nanmean(v)) / n

    if delta:
        h = len(x) // 2
        estimate = np.nanmean(x[h:]) - np.nanmean(x[:h])
        z = np.r_[-score(x[:h]), score(x[h:])]
    else:
        estimate = np.nanmean(x)
        z = score(x)
    se = sqrt(
        z @ z
        + 2 * sum((1 - k / (lag + 1)) * (z[:-k] @ z[k:]) for k in range(1, lag + 1))
    )
    return [
        estimate,
        se,
        estimate - 1.96 * se,
        estimate + 1.96 * se,
        estimate / se,
        erfc(abs(estimate / se) / sqrt(2)),
    ]


def inference(d):
    rows = []
    for name, x in d.items():
        for period, y in [
            ("full", x),
            ("early", x.iloc[:96]),
            ("late", x.iloc[96:]),
            ("change", x),
        ]:
            for lag in (3, 6, 12):
                rows.append([name, period, lag, *hac(y, lag, period == "change")])
    return pd.DataFrame(
        rows, columns=["name", "period", "lag", "mean", "se", "low", "high", "t", "p"]
    )


def family():
    low = monthly(R / "lowturn_v1/final/daily_nav.csv")
    long = monthly(R / "long_controls_v1/final/daily_nav.csv")
    fund = monthly(R / "turn_fund_v1/checked/daily_nav.csv")
    np.testing.assert_allclose(low.T20, long.LowTurn, atol=1e-10)
    np.testing.assert_allclose(low[["T20", "N20"]], fund[["T20", "N20"]], atol=1e-10)
    return pd.concat(
        [low, long.drop(columns="LowTurn"), fund.drop(columns=["T20", "N20"])],
        axis=1,
        verify_integrity=True,
    )


def bootstrap(d):
    # Jointly resample centered months in circular blocks, using fixed HAC scales.
    y = d.to_numpy()
    n = len(y)
    scale = np.array([hac(x)[1] for x in y.T])
    obs = np.abs(y.mean(axis=0) / scale)
    z = (y - y.mean(axis=0)) / scale
    rng = np.random.default_rng(202512)
    out = []
    for length in (3, 6, 12):
        starts = rng.integers(0, n, (B, n // length))
        blocks = sum(np.roll(z, -i, axis=0) for i in range(length))
        draws = np.abs(
            np.vstack([blocks[s].sum(axis=1) / n for s in np.array_split(starts, 50)])
        )
        for j, k in enumerate(d.columns):
            out.append(
                [
                    length,
                    k,
                    obs[j],
                    (1 + (draws[:, j] >= obs[j]).sum()) / (1 + B),
                    (1 + (draws.max(axis=1) >= obs[j]).sum()) / (1 + B),
                ]
            )
    return pd.DataFrame(
        out, columns=["block", "strategy", "abs_t", "p_single", "p_max"]
    )


def matched():
    from scipy.optimize import linear_sum_assignment

    raw = R / "lowturn_v1"
    panel = pd.read_parquet(raw / "panel.parquet")
    targets = (
        pd.read_csv(raw / "final/T20_net/targets.csv", parse_dates=["trade_date"])
        .groupby("trade_date")
        .symbol.agg(list)
    )
    rows = []
    for date, g in panel.groupby("trade_date"):
        g = g.reset_index(drop=True)
        held = g.symbol.replace({"300114.SZ": "302132.SZ"}).isin(targets[date])
        assert held.sum() == 20
        a, b = g[held], g[~held]
        dx = (
            a[["size", "vol"]].to_numpy()[:, None, :]
            - b[["size", "vol"]].to_numpy()[None, :, :]
        )
        same = (a.sector.to_numpy()[:, None] == b.sector.to_numpy()) & (
            a.sector.to_numpy()[:, None] != "Unknown"
        )
        # Match without looking at future returns. Dummy columns allow unmatched targets.
        for limit in (0.10, 0.15, 0.20):
            cost = np.where(
                same & (np.abs(dx).max(axis=2) <= limit), (dx**2).sum(axis=2), 100
            )
            i, j = linear_sum_assignment(np.c_[cost, np.full((20, 20), 10.0)])
            keep = j < len(b)
            l = a.iloc[i[keep]].reset_index(drop=True)
            r = b.iloc[j[keep]].reset_index(drop=True)
            spread = l.future_return - r.future_return
            rows.append(
                [
                    str(g.exit.iloc[0].to_period("M")),
                    limit,
                    len(l),
                    spread.count(),
                    spread.mean(),
                ]
            )
            rows[-1].extend((l[k] - r[k]).mean() for k in ["size", "vol", "T20"])
    return pd.DataFrame(
        rows,
        columns=[
            "month",
            "limit",
            "matched",
            "valid",
            "spread",
            "size_gap",
            "vol_gap",
            "score_gap",
        ],
    )


def main(local):
    OUT.mkdir(exist_ok=True)
    d = monthly(DATA / "nav.csv")
    m = pd.read_csv(DATA / "monthly.csv", index_col=0)
    assert len(m) == 192 and m.index.equals(d.index)
    np.testing.assert_allclose(d.T20, m.excess, atol=1e-10)
    d = d.join(m[["ic_", "ic_N_", "ic_N_VQD"]])
    if not local:
        # Use the released aggregates only. Keep the different account
        # start dates separate from the 192-month development period.
        def load(name):
            return pd.read_csv(DATA / f"{name}.csv", index_col=0)

        pair = load("match").query("limit == 0.15").copy()
        pair.index = (pd.PeriodIndex(pair.index, freq="M") + 1).astype(str)
        matched = load("matched_accounts")
        groups = load("deciles")
        grid = (
            load("double_sort")
            .reset_index()
            .pivot(index="month", columns=["bucket", "turn"], values="netstyle")
        )
        assert all(v.index.equals(d.index) for v in (pair, matched, grid))
        d["pair_adjusted"] = pair.adjusted
        d["matched_net"] = matched.T20 - matched.control
        for key in ("relative", "adjusted"):
            v = groups.pivot(index="month", columns="decile", values=key)
            d[key + "_spread"] = v[1] - v[10]
        d["interaction"] = (grid[5, 1] - grid[5, 5]) - (grid[1, 1] - grid[1, 5])
        roll = load("rolling")
        for k in ["H00905", "T20"]:
            print("Nested minus", k, np.round(hac(roll.Nested - roll[k]), 6))
    if local:
        pool = family()
        assert pool.index.equals(d.index)
        np.testing.assert_allclose(
            pool[["T20", "N_VQD"]], d[["T20", "N_VQD"]], atol=1e-10
        )
        bs = bootstrap(pool)
        bs.to_csv(OUT / "joint.csv", index=False)
        print(len(pool.columns), bs[bs.strategy == "T20"].round(4))
        pairs = matched()
        pairs.to_csv(OUT / "pairs.csv", index=False)
        print(pairs.groupby("limit").mean(numeric_only=True).round(4))
        d = d.join(
            pairs.pivot(index="month", columns="limit", values="spread").add_prefix(
                "pair_"
            )
        )
    result = inference(d)
    result.to_csv(OUT / ("all.csv" if local else "public.csv"), index=False)
    print(
        result.query(
            "lag==6 and (period=='full' or name in ['T20','N_VQD','ic_N_VQD','pair_0.15'])"
        )
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    main(parser.parse_args().local)
