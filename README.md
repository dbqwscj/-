# 价值增强 Plus 课程论文复现

主模型由 75% M3 正交估值与 25% 资产标准化盈利加速度组成，在同一 A 股股票池中与 Size + BP 基准及沪深 300 进行周度对照。默认每周持有 30 只目标等权股票，下一交易日开盘执行，单边费率为 10 个基点。

## 运行

使用 Python 3.11 或 3.12。原始数据放在独立目录，需要的 CSV 和字段见[数据说明](docs/data.md)。已有数据可以直接重跑，下载脚本另需相应 API 权限。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
$raw = "$env:USERPROFILE/Desktop/test"
python run_all.py --data $raw --out results/final_profit
~~~

默认读取 2016–2025 年范围及输入中已有的预热数据。周度日期和与指数的对齐区间由数据决定。结果目录须为新路径，运行成功才生成该目录。用论文同一数据重跑得到 453 个结算收益周，出现在 2017-02-27 至 2025-12-29。

可选参数为 --start、--end、--validation-start、--review-start、--n 和 --fee-bps。早期 M/R、AVP 等复现诊断可以用 --legacy-study 单独运行，另指定结果目录；该入口支持可选的 --csi500 指数行情。

## 结果

| 结果 | 内容 |
| --- | --- |
| performance.txt、performance.csv、performance.tex | 同一组三方绩效数据，按论文列序输出。CSV 为 UTF-8 BOM，百分比指标储存为小数 |
| weekly_returns.csv、weekly_execution.csv、annual_returns.csv | 结算周的净收益、信号和执行日期、换手、持仓数与年度累计收益 |
| factor_weekly.csv、factor_summary.csv | F5、正交残差、资产标准化盈利的逐周 Rank IC 与五分组收益 |
| factor_correlations_weekly.csv、factor_correlations.csv | 共同候选池的逐周因子秩相关与阶段汇总，另给出重新取秩前的估值残差与规模、BP 得分的 Pearson 相关 |
| portfolio_correlations.csv | 研究模型、Size + BP 和沪深 300 在共同收益周的 Pearson 与 Spearman 相关 |
| candidate_comparison.csv、candidate_screen.csv、selection.json | 18 个探索候选、基础和诊断组合、阶段筛选结果、HAC 与 Holm 值 |
| active_tests.csv、stress.csv | 相对两种对照的超额检验及成本、持仓数、信号延迟、调仓频率情景 |
| empirical_years.csv、empirical_rolling.csv | 逐年收益、对数相对净值贡献、逐一剔除年份后的收益差，以及滚动52周相对收益 |
| empirical_states.csv、empirical_drawdowns.csv、empirical_costs.csv | 指数涨跌条件下的股票组合收益、最大回撤修复时间和基于毛净收益差的交易费用 |
| empirical_state_intervals.csv、empirical_fee_curve.csv | 联合抽样的市场状态区间，以及 0 至 100 基点同费率情景的几何年化收益曲线 |
| empirical_incremental_tests.csv | 原始 F5、正交估值与盈利加速度的逐步组合对照，包含几何年化差、配对周超额、HAC 检验和区块区间 |
| coverage.csv、raw_input_audit.csv、run_metadata.json | 周度样本、原始文件审计、参数和实际收益日期 |

终端展示的末列为周胜率，最大回撤为下降幅度。分析 CSV 另保留带符号的 max_drawdown。年化每年按 52 周计算，夏普率采用零无风险收益。后段参与了回顾性选择，结论以独立数据复验为准。

## 更新论文图表

使用独立交付的 LaTeX 工程。生成中文图表需要 Microsoft YaHei、SimHei 或 Noto Sans CJK SC；Windows XeLaTeX 编译使用系统宋体和黑体。

~~~powershell
python -m value_plus.paper --results results/final_profit --paper "论文工程目录"
Set-Location "论文工程目录"
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
~~~

使用含因子及组合相关性 CSV 的最终回测结果更新图表。命令 python -m value_plus.empirical --results results/final_profit 可单独补算收益分解、市场状态、回撤和费用的 CSV。

核心实现从 value_plus 下的 market.py、financial.py、valuation.py 依次完成清洗、时点财务与估值建模，再由 final_study.py、backtest.py 和 paper.py 生成候选分数、回测和论文图表。更早的诊断入口说明见[复现方法](docs/methodology.md)。

## GitHub

本目录含代码、依赖、说明和测试，可作为 GitHub 仓库根目录。原始行情、财务数据、回测产物和凭据留在本地，规则已写入 .gitignore。Tushare 凭据通过本机的 TUSHARE_TOKEN 环境变量读取。
