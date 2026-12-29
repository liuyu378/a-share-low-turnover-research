# 数据与复现指南

[流动性特征与交易成本对照](../../README.md) · [研究问题与结果](REPORT.md) · [项目首页](../../README.md) · [基本面指标定义](../LOWTURN_FUNDAMENTALS.md)

按[首页说明](../../README.md#离线复核)运行 `python scripts/reproduce_turnover.py`，可核对原始因子统计及四组策略的选股与账户表现。

## 从公开快照核算

在仓库根目录使用 Python 3.10 或更高版本，按首页安装 `.[plot]`。以下命令无需联网取数，绘图需要系统中文字体。

```powershell
.\.venv\Scripts\python.exe scripts/report_lowturn.py
.\.venv\Scripts\python.exe scripts/check_lowturn_inference.py
```

[绘图入口](../../scripts/report_lowturn.py)会检查月收益、净值回撤、归因加总，调用[扩展图表模块](../../scripts/lowturn_figures.py)重新核算年度选择和 30 项联合检验，再生成八张图。随机种子为 202512，3、6、12 个月块长下 T20 的校正 p 值依次约为 0.4243、0.3733、0.3459。

[统计入口](../../scripts/check_lowturn_inference.py)输出年度筛选账户的比较，并在本地生成 `reports/generated/lowturn_inference/public.csv`。表中 lag 为 HAC 滞后阶数，change 为后八年减前八年。正文使用 6 阶双侧正态近似，同时保留 3 阶和 12 阶。缺失月份保留日历位置，均值只统计有效月。

## 汇总数据字典

收益率以小数保存，0.01 表示 1%。月度组合表的 month 为收益月，个股配对表的 date 为前一个月末信号日。前八年和后八年分别指 2010–2017 年和 2018–2025 年。

|数据|用途和字段|
|:---|:---|
|[nav](data/nav.csv) · [accounts](data/accounts.csv)|日净值与账户统计。T20 为固定信号，N20 为三项残差，N_VQD 为六项残差，H00905 为全收益基准。|
|[models](data/models.csv) · [windows](data/windows.csv)|模型与窗口统计。T 表示原始分数，N 表示行业、规模和波动率残差分数。|
|[monthly](data/monthly.csv)|net 和 bench 为含费组合与指数收益。rem 为分步投影残差，attr 为风格贡献，ic 为排名相关，N 表示先控制三项基础风格。|
|[candidates](data/candidates.csv)|30 个账户各自相对指数的月度超额，已扣除基准。|
|[selection](data/selection.csv) · [rolling](data/rolling.csv)|每年 15 项候选的历史月频信息比率、截止月和入选名称，以及 2016 年起连续账户的月收益。|
|[extension](data/extension.csv)|2025 年末空仓启动，2026 年 1–11 月单独回放。与 rolling 起始持仓不同。|
|[deciles](data/deciles.csv)|每月十组。raw 为组内毛收益，relative 为相对候选池等权收益，adjusted 为六项调整后收益，n 和 valid 为分组与有效数量。|
|[match](data/match.csv)|每月三档容差。matched、valid 为匹配与有效对数，future_return、adjusted 为有效配对平均差。size 至 dy 为匹配排名差之和，除以 matched 得平均差。|
|[paired_tests](data/paired_tests.csv) · [random_summary](data/random_summary.csv)|p 为 HAC 检验，swap_p 为分块换边检验。后表给出原股超过随机替换结果的比例、差值中位数和模拟次数。|
|[matched_accounts](data/matched_accounts.csv)|原账户与全替换对照的含费月收益，control 代表保留未匹配仓位的对照。|
|[double_sort](data/double_sort.csv) · [interaction](data/interaction.csv)|bucket 为前期涨幅组，turn 为组内换手组，均从低到高。ref 是与最高换手组比较的组号，正文使用 1。winner-minus-loser 表示涨幅最高组和最低组的换手效应之差。|

## 从原始数据运行

以下是已有本地研究缓存时的执行顺序。完整回放还依赖历史成分、逐股日线、财报、公司行动、旧实验配置清单及部分已核验的行情尾段。仓库未分发这些原始分区和中间产物。上游的合成演示无法生成本文的历史账户。行情更新和供应商修订也可能改变结果。

需要研究依赖 `.[overnight,plot,dev]` 和 requests。以下路径均相对 scripts 目录，使用项目虚拟环境从仓库根目录运行。带 fetch、terms 或 supplement 的步骤可能访问网络。

|阶段|入口和先后顺序|
|:---|:---|
|基础实验|[study_long_controls.py](../../scripts/study_long_controls.py) 生成年度滚动模型和对照账户，[study_lowturn.py](../../scripts/study_lowturn.py) 生成窗口、风格与候选池面板。基本面数据见[归因说明](../LOWTURN_FUNDAMENTALS.md)。|
|十组及配对|[study_turn_pairs.py](../../scripts/study_turn_pairs.py) 依次执行 study、replay、terms、replay。首次回放定位分配记录，补核后再次回放。study 包含 10,000 次随机替换和分块换边。|
|交叉分组|[turn_mechanism.py](../../scripts/turn_mechanism.py) 读取历史日线、候选池及基本面面板，生成 25 组月表和交互项检验。|
|时间延伸|依次运行 [probe_turn_holdout.py](../../scripts/probe_turn_holdout.py)、[fetch_turn_holdout.py](../../scripts/fetch_turn_holdout.py)、[fetch_holdout_events.py](../../scripts/fetch_holdout_events.py)。再用 [study_turn_holdout.py](../../scripts/study_turn_holdout.py) 依次执行 prepare、terms、replay。|
|嵌套滚动|[nested_lowturn.py](../../scripts/nested_lowturn.py) 依次执行 select、supplement、replay。沿用原模型逐年预测，补齐跨年持仓和 40 日窗口所需的行情及分配。|
|更新公开快照|运行 `report_lowturn.py --refresh --nested-run 目录名 --extension-run 目录名`。两个目录名分别指向本地 nested_v1 与 t20_holdout 下选定的回放结果。该操作会覆盖公开统计表和图。|

逐股匹配、持仓成交与分配核对需使用本地数据。公开快照可重算组间差、账户收益、年度筛选、交互项和联合统计量。随机替换仅公开分布摘要，重新生成全部随机路径需要原候选股面板。
