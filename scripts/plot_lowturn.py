"""Render the low-turnover results from verified account summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from study_lowturn import DEST, FULL, RULES, W

p = DEST / "final"
d = pd.read_csv(p / "summary.csv")
a = d[d.period == "full"].set_index("name")
r = pd.read_csv(p / "regimes.csv").query("name=='T20'").set_index("regime")
plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei"],
        "axes.unicode_minus": False,
        "text.color": "#20364a",
        "xtick.color": "#354961",
        "ytick.color": "#354961",
    }
)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
for i, (names, label, c) in enumerate(
    [(RULES, "原始低换手率", "#147970"), (FULL, "控制行业、市值、波动率", "#b95227")]
):
    v = a.loc[names, "cagr"] * 100
    bars = ax.bar(np.arange(6) + (i - 0.5) * 0.41, v, width=0.4, color=c, label=label)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
ax.set_xticks(range(6), [str(w) + " 日" for w in W])
ax.set_ylim(0, 15)
ax.set_title("2010—2025 年  |  含成本年化收益（%）", loc="left", pad=14, weight="bold")
ax.legend(frameon=False, ncol=2, fontsize=9)
ax.axhline(4.407, color="#475b70", ls="--", lw=1)
ax.text(
    5.5,
    3.4,
    "中证500全收益 4.41%",
    ha="right",
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94},
)
for i, (reg, label, c) in enumerate(
    [("down", "下跌阶段", "#445d83"), ("up", "上涨阶段", "#d59435")]
):
    v = r.loc[reg, ["industry_ret", "size_ret", "vol_ret", "residual", "other"]] * 100
    bars = bx.barh(
        np.arange(5) + (i - 0.5) * 0.37, v, height=0.35, label=label, color=c
    )
    bx.bar_label(
        bars,
        labels=[f"{x:+.2f}" if abs(x) > 0.005 else "≈0" for x in v],
        padding=3,
        fontsize=9,
    )
bx.set_yticks(range(5), ["行业", "市值", "波动率", "未解释部分", "其他"])
bx.invert_yaxis()
bx.set_xlim(-0.28, 0.75)
bx.axvline(0, color="#6c7b87", lw=0.7)
bx.set_title(
    "20 日原组合  |  月均超额收益贡献（百分点）", loc="left", pad=14, weight="bold"
)
bx.legend(frameon=False, loc="lower right")
for x in [ax, bx]:
    x.spines[:].set_visible(False)
    x.tick_params(length=0, pad=6)
fig.savefig(p / "windows.png", dpi=125)
plt.close(fig)
print(a[["cagr", "turnover", "cost"]].round(5))
print(r.round(6))
print(pd.read_csv(p / "audit.csv").sum(numeric_only=True))
