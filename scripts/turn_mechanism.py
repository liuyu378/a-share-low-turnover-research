"""Conditional turnover sorts within prior-return quintiles, 2010-25."""

import numpy as np
import pandas as pd
from check_lowturn_inference import hac
from study_turn_pairs import F, L, R, cols, keys

out = R / "turn_mechanism"


def main():
    out.mkdir(exist_ok=True)
    d = pd.read_parquet(L / "panel.parquet").merge(
        pd.read_parquet(F / "features.parquet"), on=keys, validate="1:1"
    )
    assert len(d) == 87187
    parts = []
    for yr in range(2009, 2026):
        x = pd.read_parquet(
            R.parent.parent / "data/processed/long_controls" / f"{yr}.parquet",
            columns=keys + ["close", "preclose", "is_suspended"],
        )
        x["r"] = (x.close / x.preclose.where(x.preclose > 0)).where(~x.is_suspended)
        parts.append(x.pivot(index="trade_date", columns="symbol", values="r"))
    r = pd.concat(parts).sort_index()
    assert r.index.is_unique
    past = np.expm1(np.log(r.where(r > 0)).rolling(20).sum())
    d["past"] = (
        past.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(d[keys])).values
    )
    print("past valid", d.past.count())
    rows = []
    for date, g in d.groupby("trade_date"):
        x = g.dropna(subset=["past"]).sort_values("symbol").copy()
        x["bucket"] = pd.qcut(x.past.rank(method="first"), 5, labels=False) + 1
        x["turn"] = x.groupby("bucket").T20.transform(
            lambda v: (
                pd.qcut(v.rank(ascending=False, method="first"), 5, labels=False) + 1
            )
        )
        v = x.future_return.notna()
        z = x[["size", "vol"]].join(x[cols].rank(pct=True).fillna(0.5))
        design = np.column_stack([pd.get_dummies(x.sector, dtype=float), z])
        y = x.future_return.to_numpy()
        x["netstyle"] = y - design @ np.linalg.lstsq(design[v], y[v], rcond=None)[0]
        x["relative"] = y - np.nanmean(y)
        table = x.groupby(["bucket", "turn"]).agg(
            past=("past", "mean"),
            relative=("relative", "mean"),
            netstyle=("netstyle", "mean"),
            n=("future_return", "count"),
        )
        rows.append(
            table.reset_index().assign(month=str(x.exit.iloc[0].to_period("M")))
        )
    t = pd.concat(rows)
    assert len(t) == 192 * 25 and t.n.min() > 0
    t.to_csv(out / "groups.csv", index=False)
    stats = []
    for k in ["relative", "netstyle"]:
        a = t.pivot(index="month", columns=["bucket", "turn"], values=k)
        print(k, (a.mean().unstack() * 100).round(3))
        for ref in [3, 1]:
            gaps = a.xs(ref, axis=1, level=1) - a.xs(5, axis=1, level=1)
            gaps["winner-minus-loser"] = gaps[5] - gaps[1]
            gaps["winner-minus-rest"] = gaps[5] - gaps[[1, 2, 3, 4]].mean(axis=1)
            for period, b in [
                ("full", gaps),
                ("early", gaps.iloc[:96]),
                ("late", gaps.iloc[96:]),
            ]:
                for c in b:
                    stats.append([k, ref, period, c, *hac(b[c])])
    s = pd.DataFrame(
        stats,
        columns=[
            "outcome",
            "ref",
            "period",
            "contrast",
            "mean",
            "se",
            "low",
            "high",
            "t",
            "p",
        ],
    )
    s.to_csv(out / "stats.csv", index=False)
    print(
        s.query("ref==3 and (period=='full' or contrast=='winner-minus-loser')")[
            ["outcome", "period", "contrast", "mean", "p"]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(t.groupby("bucket").past.mean())


if __name__ == "__main__":
    main()
