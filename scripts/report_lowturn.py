"""Validate the low-turnover study and render its public, aggregate-only snapshot."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/lowturn"
DATA = DOC / "data"
SRC = ROOT / "reports/generated"
TEAL, BLUE, GOLD, INK = "#00786e", "#405a88", "#b45326", "#172e42"


def extract():
    src = SRC / "turn_fund_v1"
    nav = pd.read_csv(src / "checked/daily_nav.csv", index_col=0)
    models = (
        pd.read_csv(SRC / "long_controls_v1/final/summary.csv")
        .query("period=='2010-25'")
        .set_index("name")
    )
    windows = (
        pd.read_csv(SRC / "lowturn_v1/final/summary.csv")
        .query("period=='full'")
        .set_index("name")
    )
    cols = [
        "month",
        "net",
        "bench",
        "excess",
        "regime",
        "ic_",
        "ic_N_",
        "ic_N_VQD",
        "common_N_VQD",
        "attr_V",
        "attr_Q",
        "attr_D",
        "attr_N_V",
        "attr_N_Q",
        "attr_N_D",
        "rem_",
        "rem_VQD",
        "rem_N_",
        "rem_N_VQD",
        "other",
    ]
    return {
        "nav": nav[["T20", "H00905", "N_VQD"]],
        "accounts": pd.read_csv(src / "checked/summary.csv", index_col=0),
        "models": models[["cagr", "dd", "ir", "ic"]],
        "windows": windows[["cagr", "dd", "ic"]],
        "monthly": pd.read_csv(src / "monthly.csv", usecols=cols).set_index("month"),
    }


def validate(tables):
    n, m, a = tables["nav"], tables["monthly"], tables["accounts"]
    dates = pd.to_datetime(n.index)
    if (
        not dates.is_monotonic_increasing
        or dates.has_duplicates
        or not (n > 0).all().all()
    ):
        raise ValueError("Invalid daily NAV")
    pd.testing.assert_index_equal(
        m.index,
        pd.period_range("2010-01", "2025-12", freq="M").astype(str),
        check_names=False,
        exact=False,
    )
    close = np.testing.assert_allclose
    close(n.iloc[0], 1)
    close(n.iloc[-1] ** (1 / 16) - 1, a.loc[n.columns, "cagr"])
    close((n / n.cummax() - 1).min(), a.loc[n.columns, "dd"])
    close(
        n.groupby(dates.to_period("M")).last().pct_change().iloc[1:, :2],
        m[["net", "bench"]],
        atol=1e-9,
    )
    close(m.net - m.bench, m.excess, atol=1e-9)
    close(m.rem_ + m.other, m.excess, atol=1e-9)
    for p in ["", "N_"]:
        close(
            m["rem_" + p] - m["rem_" + p + "VQD"],
            m[["attr_" + p + k for k in "VQD"]].sum(axis=1),
            atol=1e-9,
        )
    close(
        a.at["T20", "cagr"],
        [tables["models"].at["LowTurn", "cagr"], tables["windows"].at["T20", "cagr"]],
    )


def canvas(title, sub, **kw):
    fig, axes = plt.subplots(figsize=(10, 5.4), **kw)
    fig.subplots_adjust(
        left=0.09, right=0.96, bottom=0.12, top=0.77, hspace=0.14, wspace=0.30
    )
    fig.text(0.055, 0.89, title, fontsize=18, weight="bold")
    fig.text(0.055, 0.825, sub, fontsize=10, color="#526579")
    for ax in np.ravel(axes):
        ax.grid(axis="y", color="#dfe8ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    return fig, axes


def save(fig, name):
    fig.savefig(DOC / (name + ".png"), dpi=165)
    plt.close(fig)


def render(t):
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "PingFang SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
        }
    )
    n = t["nav"].copy()
    n.index = pd.to_datetime(n.index)
    fig, (a, b) = canvas(
        "低换手率组合的净值与回撤",
        "2010–2025   /   日净值从 1 起算，组合计入交易费用和税前现金分红",
        nrows=2,
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    for k, name, c in [
        ("T20", "低换手率", TEAL),
        ("N_VQD", "六项中性化", BLUE),
        ("H00905", "中证500全收益", GOLD),
    ]:
        a.plot(
            n[k], color=c, lw=1.35, label=f"{name}  {t['accounts'].at[k, 'cagr']:.2%}"
        )
        b.plot(n[k] / n[k].cummax() - 1, color=c, lw=0.95)
    a.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    a.set_ylabel("累计净值")
    b.set_ylabel("回撤")
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xlim(n.index.min(), n.index.max())
    save(fig, "performance")
    m = t["monthly"]
    fig, (a, b) = canvas(
        "加入基本面后，低换手率还剩多少排序信息？",
        "左图为月均 RankIC，右图为原目标组合的月均风格贡献（基点）",
        ncols=2,
    )
    for ax, values, labels, fmt, offset in [
        (
            a,
            m[["ic_", "ic_N_", "ic_N_VQD"]],
            ["原始", "三项控制", "六项控制"],
            ".4f",
            0.002,
        ),
        (
            b,
            m[["attr_V", "attr_Q", "attr_D"]] * 10000,
            ["价值", "盈利质量", "红利"],
            "+.2f",
            0.18,
        ),
    ]:
        for i, (v, c, label) in enumerate(
            [
                (values.iloc[:96], BLUE, "2010–2017"),
                (values.iloc[96:], TEAL, "2018–2025"),
            ]
            if ax is a
            else [
                (values, BLUE, "仅基本面"),
                (m[["attr_N_V", "attr_N_Q", "attr_N_D"]] * 10000, TEAL, "先控三项"),
            ]
        ):
            bars = ax.bar(
                np.arange(3) + (i - 0.5) * 0.39, v.mean(), 0.36, color=c, label=label
            )
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + 0.18,
                    h + offset * np.sign(h),
                    format(h, fmt),
                    ha="center",
                    va="bottom" if h > 0 else "top",
                    fontsize=9,
                )
        ax.set_xticks(range(3), labels)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_ylim((0, 0.10) if ax is a else (-3, 9))
        ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    save(fig, "styles")
    w = t["windows"]
    fig, (a, b) = canvas(
        "窗口敏感性与模型对照",
        "2010–2025   /   含费年化收益率，所有组合均采用 20 只目标股、30 名退出规则",
        ncols=2,
    )
    for ax, vals, labels in [
        (
            a,
            w.loc[["T5", "T10", "T20", "T40", "T60", "T120"], "cagr"],
            ["5日", "10日", "20日", "40日", "60日", "120日"],
        ),
        (
            b,
            t["models"].loc[
                ["LowTurn", "RidgeLiq", "RidgeAll", "Liq", "All", "Base"], "cagr"
            ],
            ["低换手率", "岭回归 Liq", "岭回归 All", "LGB Liq", "LGB All", "LGB Base"],
        ),
    ]:
        bars = ax.barh(
            labels,
            vals,
            color=[TEAL if k in ("T20", "LowTurn") else BLUE for k in vals.index],
            height=0.56,
        )
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_xlim(0, 0.15)
        ax.set_xticks([])
        ax.bar_label(bars, labels=[f"{x:.2%}" for x in vals], padding=5)
    save(fig, "comparison")

    annual = (1 + m[["net", "bench"]]).groupby(m.index.str[:4]).prod() - 1
    gap = (annual.net - annual.bench) * 100
    fig, ax = canvas(
        f"16 个自然年中，低换手率组合有 {gap.gt(0).sum()} 年跑赢指数",
        "年度收益差（百分点）   /   组合和中证 500 全收益指数分别按月复利，再相减",
    )
    bars = ax.bar(gap.index, gap, color=np.where(gap >= 0, TEAL, GOLD), width=0.68)
    ax.axhline(0, color=INK, lw=0.9)
    ax.bar_label(bars, labels=[f"{v:+.1f}" for v in gap], padding=4, fontsize=9)
    ax.set_ylim(min(gap.min(), 0) - 6, max(gap.max(), 0) + 6)
    ax.margins(x=0.02)
    ax.tick_params(axis="x", labelsize=9)
    save(fig, "annual")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh", action="store_true", help="replace snapshot from local backtests"
    )
    parser.add_argument("--extension-run", help="local 2026 account directory name")
    parser.add_argument("--nested-run", help="local nested account directory name")
    args = parser.parse_args()
    from lowturn_figures import extract_checks, render_checks

    tables = (
        extract()
        if args.refresh
        else {
            k: pd.read_csv(DATA / f"{k}.csv", index_col=0)
            for k in ["nav", "monthly", "accounts", "models", "windows"]
        }
    )
    validate(tables)
    if args.refresh:
        if not args.nested_run or not args.extension_run:
            parser.error("--refresh requires --nested-run and --extension-run")
        tables.update(extract_checks(SRC, args.nested_run, args.extension_run))
        DATA.mkdir(parents=True, exist_ok=True)
        for key, frame in tables.items():
            frame.to_csv(DATA / f"{key}.csv", float_format="%.13g")
    render(tables)
    render_checks(DATA, canvas, save, TEAL, BLUE, GOLD)
    print(
        "Checked 192 development months, 131 rolling months and 11 extension months. Rendered 8 figures."
    )
