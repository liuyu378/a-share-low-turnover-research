"""Build the single-page report from the dashboard's research documents."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "lowturn"


def read(name):
    return (DOCS / name).read_text(encoding="utf-8").strip()


def relocate(text):
    return (text.replace("](../../scripts/", "](scripts/")
            .replace("基本面数据见[归因说明](../LOWTURN_FUNDAMENTALS.md)。", "基本面数据处理见下方脚本说明。")
            .replace("](data/", "](docs/lowturn/data/"))


def details(label, body):
    return f"<details>\n<summary><strong>{label}</strong></summary>\n\n{body.strip()}\n\n</details>"


def build():
    report = relocate(read("REPORT.md"))
    report = re.sub(r"\]\(([a-z]+\.png)\)", r"](docs/lowturn/\1)", report)
    parts = re.split(r"^## (.+)\n", report, flags=re.M)
    chapters = dict(zip(parts[1::2], parts[2::2]))
    chart = chapters.pop("研究摘要").split("![", 1)[1]
    out = ["""# 中证 500 低换手率因子研究

**低换手率股票能否持续跑赢基准？控制行业及其他风格暴露后，换手率是否仍具有增量预测能力？**

2010–2025 年，按过去 20 日平均换手率选股，组合含费年化收益为 **10.92%**，比中证 500 全收益指数高 **6.51 个百分点**。但组合最大回撤仍达 53.09%。后八年，控制六类风格后，最低与最高换手组的月均收益差已接近零。

[研究结论](#研究结论) · [因子构建](#因子构建) · [收益来源](#收益来源) · [稳健性检验](#稳健性检验) · [数据与复现](#数据与复现)

## 研究结论

|研究问题|主要发现|
|:---|:---|
|收益集中在哪一端？|高换手组跑输候选池的幅度占首尾收益差的 **62.4%**。两端贡献的差异未达显著水平（p = 0.139）。|
|基本面能解释多少？|单看价值、盈利质量和红利，三者合计解释每月 16.20 个基点。先控制行业、规模和波动率后，增量仅 **0.35 个基点**，标准误为 2.81 个基点。|
|信号是否稳定？|前后八年的原始月均 RankIC 都约为 0.077。控制六类风格后，偏 RankIC 从 **0.0680 降至 0.0275**。|
|能否据此预期持续超额？|单独检验原组合时 p = 0.0365。把 30 个历史候选一起检验后，校正 p = 0.3733，证据不足。|

**回测范围**　192 个月，87,187 个候选股月。每月末从当时的中证 500 成分股中选出 20 只等权持有，已有持仓跌出前 30 名时退出。下一交易日开盘模拟成交，计入税费和单边 5 个基点滑点。

**风险与收益**　组合年化收益 10.92%，中证 500 全收益指数年化 4.41%。按[日净值](docs/lowturn/data/nav.csv)计算，组合夏普比率为 0.61（无风险利率取零），相对指数的信息比率为 0.47，均按 252 个交易日年化。

![""" + chart.strip(),
           """组合在 16 年中有 11 年跑赢指数。2018 年组合亏损 19.83%，仍领先指数 12.71 个百分点。2025 年组合上涨 14.05%，却落后指数 18.41 个百分点。相对收益和持有人的实际盈亏可能方向相反。

> 这是探索性历史研究。2010–2025 年均已用于研究，2026 年 1–11 月作为延伸观察。滚动筛选限制了每年可用的数据，仍无法消除事后确定候选策略的影响。"""]

    def group(title, intro, items):
        out.append(f"## {title}\n\n{intro}")
        for label, names in items:
            body = "\n".join("### " + name + "\n" + chapters.pop(name).replace(
                "\n### ", "\n#### ") for name in names)
            out.append(details(label, body))

    group("因子构建", "复现隔夜收益研究时，加入流动性特征使 LightGBM 组合的年化收益从 6.55% 升至 8.42%。单用 20 日低换手率排序得到 10.92%。这一对照促使研究转向换手率本身，收益差距尚不足以证明单因子优于模型。", [
        ("从隔夜收益到换手率 · 样本、数据清洗与成交规则", ["从隔夜收益到低换手率", "样本与执行"]),
        ("单因子、Ridge 与 LightGBM · 5 至 120 日窗口对照", ["模型对照", "窗口检验"]),
    ])
    group("收益来源", "原组合偏向低波动、低估值和高股息股票。为了区分风格暴露与选股信息，先固定持仓分解收益，再用剔除风格后的信号重新选股。两种实验回答不同的问题。", [
        ("市场阶段 · 相对收益为何集中在下跌期", ["市场阶段"]),
        ("风格归因 · 固定持仓分解与残差选股", ["收益归因", "中性化检验"]),
        ("十组分层与双重排序 · 高换手股票是否更容易反转", ["收益来自哪一端", "高换手与价格反转"]),
    ])
    group("稳健性检验", "2016 年至 2026 年 11 月，每年只根据过去的表现从 15 个策略中择优，连续账户年化收益为 2.17%，同期固定 20 日策略为 5.76%。两者月均收益差未达到统计显著水平。", [
        ("统计检验 · 置信区间与多重检验校正", ["统计证据"]),
        ("匹配随机对照 · 与同行业、相近风格股票比较", ["匹配随机对照"]),
        ("嵌套滚动验证 · 历年选择与 2026 年延伸观察", ["逐年筛选与时间外推"]),
    ])
    data = chapters.pop("数据与复现范围").split("### 如何核对结果")[0]
    if chapters:
        raise ValueError(f"Unmapped chapters: {list(chapters)}")
    guide = relocate(read("REPRODUCE.md")).split("## 从公开快照核算")[1]
    commands, tables = guide.split("## 汇总数据字典")
    tables, steps = tables.split("## 从原始数据运行")
    commands = commands.replace("按首页安装", "安装").replace(
        "```powershell", "```powershell\npython -m venv .venv\n" +
        r'.\.venv\Scripts\python.exe -m pip install -e ".[plot]"')
    fund = read("../LOWTURN_FUNDAMENTALS.md").split("- 用项目虚拟环境")[1]
    out.extend(["""## 数据与复现

使用[公开汇总数据](docs/lowturn/data/)可离线重画八张图，核对收益、归因和统计检验。逐股回测还需要原始行情、成分、财报、公司行动及中间缓存，仓库未附完整原始数据。""",
                details("数据来源、公告时点与局限", data),
                details("从公开数据重画图表并复核统计结果", commands +
                        "\n在 Linux 或 macOS 上，将 Python 路径换为 `.venv/bin/python`。"),
                details("汇总数据字典与 CSV 下载", tables),
                details("原始数据回测流程与基本面归因脚本", steps +
                        "\n\n### 基本面归因\n\n- 用项目虚拟环境" + fund),
                "基于 [LToTheY/a-share-factor-lab](https://github.com/LToTheY/a-share-factor-lab) 扩展，保留 [MIT 许可证](LICENSE)。[框架说明](FRAMEWORK.md) · [使用指南](docs/USER_GUIDE.md)"])
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "README.md").write_text(build(), encoding="utf-8", newline="\n")
