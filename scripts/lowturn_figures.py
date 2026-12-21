"""Aggregate-only tables and figures for the additional T20 checks."""

import numpy as np
import pandas as pd
from check_lowturn_inference import bootstrap, family, hac
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter


def extract_checks(root, nested, extension):
    def load(folder, name):
        return pd.read_csv(folder / (name + ".csv"), index_col=0)

    pairs = root / "turn_decile_match"
    mech = root / "turn_mechanism"
    out = {
        "candidates": family(),
        "selection": load(root / "nested_v1", "selection"),
        "rolling": load(root / "nested_v1" / nested, "monthly"),
        "extension": load(root / "t20_holdout" / extension, "monthly"),
        "deciles": load(pairs, "groups"),
        "match": load(pairs, "pairs"),
        "paired_tests": load(pairs, "diagnostics"),
        "double_sort": load(mech, "groups"),
        "interaction": load(mech, "stats"),
    }
    nav = load(pairs, "nav")
    nav.index = pd.to_datetime(nav.index)
    out["matched_accounts"] = (
        nav.groupby(nav.index.to_period("M")).last().pct_change().iloc[1:]
    )
    draws = pd.read_csv(pairs / "random_gaps.csv")
    out["random_summary"] = pd.DataFrame(
        {
            "share_positive": (draws > 0).mean(),
            "median": draws.median(),
            "draws": len(draws),
        }
    )
    for k in ["extension", "rolling"]:
        out[k].index.name = "month"
    out["candidates"].index.name = "month"
    out["matched_accounts"].index.name = "month"
    out["random_summary"].index.name = "gap"
    return out


def render_checks(data, canvas, save, teal, blue, gold):
    def load(k):
        return pd.read_csv(data / (k + ".csv"), index_col=0)

    roll, ext, sel, pool = [
        load(k) for k in ["rolling", "extension", "selection", "candidates"]
    ]
    assert roll.index.equals(
        pd.period_range("2016-01", "2026-11", freq="M").astype(str)
    )
    np.testing.assert_allclose(roll.H00905.tail(11), ext.H00905, atol=1e-10)
    np.testing.assert_allclose(ext.T20 - ext.H00905, ext.excess, atol=1e-10)
    assert pool.shape == (192, 30) and len(sel) == 11
    for year, row in sel.iterrows():
        sample = pool.loc[pool.index < f"{year - 1}-12", sel.columns[3:]]
        ir = sample.mean() / sample.std() * np.sqrt(12)
        assert (
            len(sample) == row.months
            and row.winner == ir.idxmax()
            and sample.index[-1] == row["last"]
        )
        np.testing.assert_allclose(ir, row.iloc[3:].astype(float), atol=1e-9)
    bs = bootstrap(pool)
    print("T20 adjusted p:", bs.loc[bs.strategy == "T20", "p_max"].round(4).tolist())
    m = load("monthly")
    matched = load("matched_accounts")
    np.testing.assert_allclose(m.net, matched.T20, atol=1e-9)
    g = load("deciles")
    gap = g.pivot(index="month", columns="decile", values="adjusted")
    assert gap.shape == (192, 10) and g.n.sum() == 87187
    fig, ax = canvas(
        "高换手组拖累了全期收益，后八年的首尾差却接近零",
        "每月组内等权，单位为百分点   /   1 组换手最低，10 组最高",
    )
    for i, (frame, k, label, c) in enumerate(
        [
            (g, "relative", "全期相对候选池", blue),
            (g, "adjusted", "全期控制六项后", teal),
            (g[g.month >= "2018"], "adjusted", "后八年控制六项后", gold),
        ]
    ):
        ax.bar(
            np.arange(1, 11) + (i - 1) * 0.25,
            frame.groupby("decile")[k].mean() * 100,
            width=0.24,
            label=label,
            color=c,
        )
    ax.set_xticks(range(1, 11))
    ax.axhline(0, color="#354652", lw=0.7)
    ax.legend(ncol=3, frameon=False, loc="lower left")
    save(fig, "deciles")
    fig, axes = canvas(
        "前期涨幅最大且换手最高的一组，次月表现最弱",
        "行按前 20 日涨幅划分，列在各行内按换手率划分   /   次月月均收益差，单位为百分点",
        ncols=2,
    )
    tab = load("double_sort").reset_index()
    assert len(tab) == 192 * 25
    cmap = LinearSegmentedColormap.from_list("spread", [gold, "#f7f8fa", teal])
    for ax, k, title in zip(
        axes, ["relative", "netstyle"], ["相对当月候选池", "剔除六类风格后"]
    ):
        v = tab.groupby(["bucket", "turn"])[k].mean().unstack().values * 100
        ax.grid(False)
        ax.imshow(v, aspect="auto", cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks(range(5), ["低换手", "2", "3", "4", "高换手"])
        ax.set_yticks(range(5), ["跌幅最大", "2", "3", "4", "涨幅最大"])
        ax.set_title(title, fontsize=11)
        for (i, j), val in np.ndenumerate(v):
            ax.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                color="white" if abs(val) > 0.58 else "#10283a",
            )
    save(fig, "mechanism")
    fig, ax = canvas(
        "年度筛选组合跑赢指数，但落后于固定 20 日策略",
        "2016 年 1 月至 2026 年 11 月   /   月末净值，起点为 1，跨年保留持仓",
    )
    nav = (roll + 1).cumprod()
    nav.index = pd.PeriodIndex(nav.index, freq="M").to_timestamp("M")
    nav.loc[pd.Timestamp("2015-12-31")] = 1
    nav = nav.sort_index()
    for key, label, c in [
        ("T20", "固定 20 日", teal),
        ("Nested", "年度筛选", blue),
        ("H00905", "中证 500 全收益", gold),
    ]:
        ax.plot(nav[key], label=f"{label}   {nav[key].iloc[-1]:.2f}", color=c, lw=2)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.set_xlim(nav.index.min(), nav.index.max())
    ax.set_ylim(top=2.25)
    save(fig, "rolling")
    fig, ax = canvas(
        "月均超额的估计区间有多宽？",
        "对比中证 500 全收益指数   /   横线为 6 阶 HAC 双侧 95% 区间，未校正多重检验",
    )
    fig.subplots_adjust(left=0.27, right=0.78)
    ax.grid(False)
    ax.axvline(0, color="#7b8994", ls="--")
    assert pool.index.equals(m.index)
    for i, (label, x) in enumerate(
        [
            ("原信号  2010–2025", m.excess),
            ("原信号  2010–2017", m.excess.iloc[:96]),
            ("原信号  2018–2025", m.excess.iloc[96:]),
            ("六项残差  2010–2025", pool.N_VQD),
            ("六项残差  2018–2025", pool.N_VQD.iloc[96:]),
            ("年度筛选  2016–2026.11", roll.Nested - roll.H00905),
        ]
    ):
        mu, _, lo, hi, _, _ = hac(x)
        c = teal if i < 3 else blue
        ax.errorbar(
            mu, 5 - i, xerr=[[mu - lo], [hi - mu]], fmt="o", capsize=4, color=c, lw=2
        )
        ax.text(
            -0.02,
            5 - i,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
        )
        ax.text(
            1.02,
            5 - i,
            f"{mu:+.3%}   [{lo:.2%}, {hi:.2%}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.set_yticks([])
    ax.set_ylim(-0.6, 5.6)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 1))
    save(fig, "uncertainty")
