# 数据来源和输入约定

行情金融单位按 Tushare 导出，日期为八位 `YYYYMMDD`。股票代码保留交易所后缀。原始数据文件放在运行参数 `--data` 指定的目录，行情和财务数据可能需要相应权限。

| 文件 | 必需字段 |
| --- | --- |
| `trade_cal.csv` | `cal_date,is_open` |
| `daily_YYYY.csv` | `ts_code,trade_date,open,close,high,low,pre_close,pct_chg,amount` |
| `daily_basic_YYYY.csv` | `ts_code,trade_date,pb,pe_ttm,total_mv,dv_ttm` |
| `adj_factor_YYYY.csv` | `ts_code,trade_date,adj_factor` |
| `stock_basic_full.csv`（兼容 `stock_basic.csv`） | `ts_code,list_date,delist_date`，尽可能包含已退市证券 |
| `sw_member_history.csv` | `ts_code,l1_code,in_date,out_date` |
| `income_vip.csv` | `ts_code,ann_date,f_ann_date,end_date,report_type,n_income_attr_p` |
| `balancesheet_vip.csv` | `ts_code,ann_date,f_ann_date,end_date,report_type,total_assets,total_hldr_eqy_exc_min_int` |
| `index_daily_000300SH.csv` | `trade_date,open` |
| `--csi500` 指向的可选日行情 | `trade_date,open` |
| 可选 `stk_limit.csv` | `ts_code,trade_date,up_limit,down_limit` |

三类年度行情必须连续、不允许整个市场交易日缺失。对精确重复键保留导出中最后一条并在审计表计数；如某一键有不同价格版本，应复核源文件。行业按 `in_date <= signal_date < out_date` 匹配，退出日为空时视为仍有效。行业缺失不以最新行业补齐，F/M/R 相关模型只用有历史行业的股票。停牌没有日开盘价时不交易，使用最后可用复权开盘价作临时估值。可选涨跌幅限制按原始开盘价检查买入和卖出。未提供历史 ST、退市清算和报价排队信息，模型不能模拟这些限制。

已有数据可以直接运行，无需 API 凭据。新下载使用本机环境变量 `TUSHARE_TOKEN`，且须具备相应的接口权限。推荐将凭据从系统秘密存储注入终端。下载示例：

```powershell
python -m pip install -r requirements-download.txt
python fetch_data.py --out data/raw --start-year 2014 --end-year 2025 --sections calendar membership market financial index
```

该命令从期望行情起始年向前取两年财报，并按年份、交易日或季度分批。十一年以上日行情需较多配额和时间，可以先只取所缺部分。已存在的文件会跳过，补数据时请检查交易日历覆盖，并将不同来源的行业定义和数据截面保持一致。

公开行情也可使用 `--sections csi500-public` 单独拉取中证500，并按次日开盘记录完整交易日。原始数据和结果不纳入公开代码仓库。

- [Tushare 日线行情](https://tushare.pro/document/2?doc_id=27)
- [Tushare 复权因子](https://tushare.pro/document/2?doc_id=28)
- [Tushare 利润表](https://tushare.pro/document/2?doc_id=33)
- [Tushare 资产负债表](https://tushare.pro/document/2?doc_id=36)
- [Tushare 申万行业成分](https://tushare.pro/document/2?doc_id=335)
