"""Render the research note from audited tables."""

import pandas as pd
from study_long_controls import ALL, OUT, hac_mean_summary

p = OUT / "final"


def read(name):
    return pd.read_csv(p / (name + ".csv"))


names = [
    "H00905",
    "LowVol",
    "LowBeta",
    "LowTurn",
    "EqualRank",
    "RidgeAll",
    "RidgeLiq",
    "All",
    "Liq",
    "Base",
    "OnlyLiq",
]
main = ["H00905", "LowVol", "LowBeta", "LowTurn", "EqualRank", "RidgeLiq", "All", "Liq"]
labels = {
    "H00905": "中证500全收益",
    "LowVol": "低波动",
    "LowBeta": "低 Beta",
    "LowTurn": "低换手率",
    "EqualRank": "三项排名等权",
}


def label(n):
    return labels.get(n, n)


def table(rows):
    return "\n".join(
        [
            "| " + " | ".join(map(str, r)) + " |"
            for r in [rows[0], ["---"] + ["---:"] * (len(rows[0]) - 1), *rows[1:]]
        ]
    )


def returns(frame, first, cols=main):
    rows = [[first, *map(label, cols)]]
    for idx, row in frame.iterrows():
        rows.append([idx, *[f"{row[n]:.2%}" for n in cols]])
    return table(rows)


summary = read("summary")
a = summary[summary.period == "2010-25"].set_index("name")
wins = pd.read_csv(p / "rolling_wins.csv", index_col=0).iloc[:, 0]
rows = [
    [
        "策略",
        "年化收益",
        "年化收益差",
        "最大回撤",
        "信息比率",
        "月均 RankIC",
        "跑赢年份",
        "36 个月胜出窗口",
    ]
]
for n in names:
    r = a.loc[n]
    rows.append(
        [
            label(n),
            f"{r.cagr:.2%}",
            f"{r.ann_diff:+.2%}" if n in ALL else "—",
            f"{r.dd:.2%}",
            f"{r.ir:.2f}" if n in ALL else "—",
            f"{r.ic:.4f}" if n in ALL else "—",
            str(r.years_won) + "/16" if n in ALL else "—",
            str(wins[n]) + "/157" if n in ALL else "—",
        ]
    )
cycle = read("cycles")
cycle.index = cycle["first"].str[:7] + " 至 " + cycle["last"].str[:7]
slices = summary.pivot(index="period", columns="name", values="cagr").loc[
    ["2010-15", "2016-21", "2022-25"]
]
paired = read("paired").query("period=='2010-25'").copy()
monthly = read("monthly_returns")
for b in ["H00905", "RidgeLiq"]:
    diff = monthly.LowTurn - monthly[b]
    paired.loc[len(paired)] = {
        "period": "2010-25",
        "model": "LowTurn",
        "control": b,
        "win_months": sum(diff > 0),
        "cagr_diff": a.at["LowTurn", "cagr"] - a.at[b, "cagr"],
        **hac_mean_summary(diff, lags=3),
    }
paired.to_csv(p / "comparisons.csv", index=False)
tests = [["策略", "对照", "年化收益差", "胜出月", "月均差", "月均差 95% 区间"]]
for t in paired[paired.model.isin(["All", "Liq", "LowTurn"])].itertuples():
    tests.append(
        [
            label(t.model),
            label(t.control),
            f"{t.cagr_diff:+.2%}",
            t.win_months,
            f"{t.hac_mean:+.2%}",
            f"[{t.hac_ci_low:.2%}, {t.hac_ci_high:.2%}]",
        ]
    )
print(paired.tail(2).to_string(index=False))
doc = f"""# 中证500月度选股｜2010—2025 年跨周期检验

**低换手率在十个账户中年化最高，RidgeLiq 的信息比率最高。** 两者对比，年化只相差约 0.38 个百分点，月度配对差的区间包含零。低波动、低 Beta 在部分下跌阶段有保护作用，但长期收益落后指数。低换手率最大回撤超过 50%，这些历史结果不足以支持直接实盘。

![连续账户与周期](wealth.png)

## 16 年连续账户

{table(rows)}

年化为自然年复合增长率。指数使用 H00905。回撤按日净值，信息比率按日主动收益均值除以标准差再乘 √252。36 个月窗口按月移动，高度重叠，不应当作独立样本。100 万起始，20 个目标、30 名退出、月末发信号，下一交易日开盘模拟。原有佣金、最低收费、印花税、过户费模型和 5bp 滑点沿用，早期历史费率属于近似。按整手和涨跌停限制成交，未成交等下月再调，税前分红收款后再投入，配股不认购。

## 分期年化

{returns(slices, "期间")}

## 指数月末高低点之间的累计收益

{returns(cycle, "收益月份")}

对中证500全收益月末点位使用 20% 转向阈值。自高点回撤达到阈值后将高点确认为前一阶段终点，自低点反弹达到阈值后同理。只在事后分组，不据此训练或交易。起始过渡 3 个月，6 段上涨 116 个月，6 段下跌 73 个月。同一上涨阶段也包含下跌月。低换手率在下跌阶段月均相对收益 +1.30 个百分点，上涨阶段 −0.06 个百分点。换为 15% 和 25% 阈值，下跌阶段分别 +1.55、+1.17 个百分点。详见 regimes.csv。

## 各年收益

{returns(read("annual").set_index("trade_date"), "年份", names)}

## 月度配对检验

{table(tests)}

方向为策略减对照，3 阶 Newey–West 区间只描述月均差，未校正多重检验。排名等权组合将三个低值优先的百分位分数等权平均再选股。低波动用 20 日复权收益标准差，低换手用 20 日平均换手率，至少 15 个有效值。Beta 用 120 日内至少 80 对有效收益估算，977 个候选股月不足门槛，按中位百分位计。低换手率指股票换手率，组合年单边换手仍约 371%。

## 模型、样本与局限

- All 为五个隔夜组、两项流动性、两项波动率和量价相关性。Liq 为五个隔夜组加两项流动性。Base 只用隔夜，OnlyLiq 只用流动性。RidgeAll 与 RidgeLiq 用同名特征做岭回归。模型训练目标是下月首开至月末复权收益的截面百分位减 0.5。按年扩展训练，先用上年验证数据选择树数或惩罚系数，再合并训练验证集拟合。训练与验证的标签结束日均严格早于下一段首个信号日。
- 2007 年起预热，首批信号为 2009 年 12 月 31 日，首折使用 20 个训练月和 11 个验证月。192 个月共 87,187 条测试候选记录。停牌、上市天数、ST、完整 20 对隔夜样本等筛选对所有策略一致。1,294 条收益标签缺失，保留预测及组合交易机会，仅在需要标签的检验中排除。停牌较多的早期候选数偏少。RankIC 反映全截面排序，未计成本。
- 2010 年起始终用同一条资金曲线，未在 2025 年重置。训练历史增长后模型会变化，旧实验的 2025 冻结测试另行保留。本次是已有方案的历史扩展检验，研究者已经看过近年数据。
- 10 个账户各有 3,887 个估值点，55,441 笔成交，2,755 条持仓分配记录。逐日核对现金、应收、股份与市值，未发现缺行情沿用旧价的未处理持仓。20 条昨收调整提示涉及 8 次配股及 3 次停牌期间已入账的分红在复牌日反映，按账户重复计数。现金流来源见各账户 flow_sources.csv。合并期间无交易时暂按旧股最后估值，上市后原股每股用后继价格乘换股比率，直至下次可卖调仓。忽略零碎股及现金选择权，可能影响合并期间回撤和交易结果。

## 数据来源与项目表述

项目概述可写为「以 BaoStock 历史中证500成分股快照和 A 股日线为主，结合中证指数全收益基准、东方财富权益分派数据及上市公司公告，对简单选股规则与岭回归、LightGBM 进行 2010—2025 年逐年滚动回测。」所有结论均应保留可复现的数据与配置。

- [BaoStock](https://www.baostock.com/) 提供成分股、交易日历、股票基础信息、日线及分红送转。扩展缓存 1,323 只、1,749,392 行日线。2007 年 3 月至 2017 年 12 月共 130 次月末查询，每期返回 500 只。周度快照存在时点误差。2012 年 2 月末快照含已终止上市的莱钢股份，仅 499 只有行情，未用未来名单回填。[上交所历史公告](https://www.sse.com.cn/assortment/stock/list/info/announcement/index.shtml?productId=600102)。2018 年之后复用项目原有快照，仍有少数日期成员数量异常。
- [中证指数 H00905](https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=H00905&startDate=20091231&endDate=20121231) 提供全收益基准和 Beta 参照。[东方财富分红送转](https://data.eastmoney.com/yjfp/) 补充金额及交叉检查。另核对[天地科技](https://static.cninfo.com.cn/finalpage/2020-07-03/1207995370.PDF)等分红公告。
- 换股依据包括[莱钢股份每股换 2.43 股](https://static.cninfo.com.cn/finalpage/2012-03-30/60762166.PDF)、[路桥建设 2.69 股](https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESH_STOCK/2012/2012-2/2012-02-17/837284.PDF)、[广汽长丰 1.6 股](https://pdf.dfcfw.com/pdf/H2_AN201203030004987521_1.pdf)、[外运发展 3.8225 股](https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=4904742&stockid=600270)。[中航成飞代码变更](https://static.cninfo.com.cn/finalpage/2025-02-15/1222544408.PDF)用统一持仓标识衔接。

## 复现

正式结果只看 final。上层 preliminary 和 verified 是定位缺口的中间回放。使用项目虚拟环境，复用既有 2018—2025 行情、分红缓存和模型设定。scripts/fetch_long_controls.py、fetch_long_benchmark.py、check_long_controls.py 负责早期下载和覆盖检查。study_long_controls.py 依次执行 recent、build、train、events、preliminary，再用 fetch_long_tails.py 补行情，执行 fetch preliminary、terms、verified，重新补尾部行情并执行 fetch verified、terms、final、report final。make_long_note.py 汇总报告。改设定应切换新输出目录，避免复用已缓存账户。每折日期和训练量见上级 folds.csv。
"""
(p / "README.md").write_text(doc, encoding="utf8")
