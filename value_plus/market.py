"""Raw daily files, trading calendar and execution marks."""
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["trade_date", "ts_code"]
DAILY = ["open", "close", "high", "low", "pre_close", "pct_chg", "amount"]
BASIC = ["pb", "pe_ttm", "total_mv", "dv_ttm"]


def table(path, fields):
    return pd.read_csv(path, usecols=fields, dtype={"ts_code": "string[pyarrow]"})


def keyed(path, fields, quality):
    frame = table(path, KEY + fields)
    if frame[KEY].isna().any().any():
        raise ValueError(f"Missing date or stock key: {path.name}")
    duplicate = frame.duplicated(KEY, keep="last")
    quality.append({"file":path.name,"rows":len(frame),"duplicate_keys":int(duplicate.sum())})
    return frame.loc[~duplicate]


def years_for(root, end):
    sets={prefix:{int(f.stem.rsplit("_",1)[1]) for f in root.glob(f"{prefix}_????.csv")}
          for prefix in ("daily","daily_basic","adj_factor")}
    all_years=sorted(set.union(*sets.values()))
    requested=[y for y in all_years if y <= end//10000]
    if not requested:
        raise FileNotFoundError("Missing yearly daily, daily_basic and adj_factor CSV files.")
    for y in range(requested[0],end//10000+1):
        for prefix, available in sets.items():
            if y not in available:
                raise FileNotFoundError(root/f"{prefix}_{y}.csv")
    return requested


def amplitude_momentum(ret, amp, start, cfg, width=None):
    """Yield compounded low-amplitude returns at complete calendar windows."""
    width=cfg.momentum_window if width is None else width
    result=np.full(len(start),np.nan,dtype=np.float32)
    stops=start+width
    ready=(start>=0)&(stops<=len(ret))
    if not ready.any():
        return result
    rv=np.lib.stride_tricks.sliding_window_view(ret,width)[start[ready]]
    av=np.lib.stride_tricks.sliding_window_view(amp,width)[start[ready]]
    valid=np.isfinite(rv)&np.isfinite(av)&(rv>-1)
    take=(valid.sum(axis=1)*cfg.momentum_keep).astype(int)
    order=np.argsort(np.where(valid,av,np.inf),axis=1,kind="stable")
    log_ret=np.log1p(np.where(valid,rv,0))
    ranked=np.take_along_axis(log_ret,order,axis=1)
    retained=np.arange(width)[None,:]<take[:,None]
    growth=np.expm1(np.sum(np.where(retained,ranked,0),axis=1))
    result[ready]=np.where(valid.sum(axis=1)>=np.ceil(width*cfg.momentum_min),growth,np.nan)
    return result


def industry_at_signal(root, panel):
    source=root/"sw_member_history.csv"
    sw=table(source,["ts_code","in_date","out_date","l1_code"]).dropna(subset=["in_date","l1_code"])
    sw["in_date"]=sw.in_date.astype("int64")
    sw=sw.sort_values(["in_date","ts_code","l1_code"],kind="stable")
    overlaps=int(sw.duplicated(["ts_code","in_date"]).sum())
    sw=sw.drop_duplicates(["ts_code","in_date"],keep="last")
    paired=pd.merge_asof(panel.sort_values(["trade_date","ts_code"]),sw,
                         left_on="trade_date",right_on="in_date",by="ts_code")
    valid=paired.out_date.isna()|paired.trade_date.lt(paired.out_date)
    paired["industry"]=paired.l1_code.where(valid)
    return paired.drop(columns=["in_date","out_date","l1_code"]),overlaps


def load_market(root, cfg):
    quality=[]
    years=years_for(root,cfg.end)
    calendar=pd.read_csv(root/"trade_cal.csv",usecols=["cal_date","is_open"])
    days=np.sort(calendar.loc[(calendar.is_open==1)&(calendar.cal_date>=years[0]*10000+101)
                              &(calendar.cal_date<=cfg.end),"cal_date"].unique())
    if len(days)<=max(cfg.pe_window,cfg.momentum_window+cfg.momentum_skip):
        raise ValueError("Coverage must include the full trading-day lookback and a holding period.")
    stock_path=root/"stock_basic_full.csv"
    if not stock_path.exists():
        stock_path=root/"stock_basic.csv"
    stock=table(stock_path,["ts_code","list_date","delist_date"]).drop_duplicates("ts_code")
    # Use observed codes as the registry to retain historical delistings even if
    # their current company metadata are absent.
    symbols=set(stock.ts_code.dropna())
    for year in years:
        daily_codes=pd.read_csv(root/f"daily_{year}.csv",usecols=["ts_code"],dtype={"ts_code":"string[pyarrow]"})
        symbols.update(daily_codes.ts_code.dropna().unique())
    symbols=pd.Index(sorted(symbols))
    dates=pd.Index(days)
    shape=(len(days),len(symbols))
    grids={name:np.full(shape,np.nan,dtype=np.float32) for name in ["open","close","pe","ret","amp"]}
    day_series=pd.Series(days)
    week=day_series.astype(str).pipe(pd.to_datetime,format="%Y%m%d").dt.to_period("W-FRI")
    all_signals=day_series.groupby(week).max().to_numpy()
    signal_pos=dates.get_indexer(all_signals)
    weekly=[]
    for year in years:
        print(f"Reading daily inputs: {year}",flush=True)
        daily=keyed(root/f"daily_{year}.csv",DAILY,quality)
        basic=keyed(root/f"daily_basic_{year}.csv",BASIC,quality)
        adj=keyed(root/f"adj_factor_{year}.csv",["adj_factor"],quality)
        day_idx=dates.get_indexer(daily.trade_date)
        allowed=(day_idx>=0)&daily.ts_code.str.endswith((".SH",".SZ",".BJ"))
        daily=daily.loc[allowed].copy()
        if daily.empty:
            continue
        if not daily.trade_date.nunique()==int(((days//10000)==year).sum()):
            raise ValueError(f"{year}: at least one open market day lacks stock quotes.")
        daily=daily.merge(adj,on=KEY,how="left",validate="1:1")
        daily=daily.merge(basic,on=KEY,how="left",validate="1:1")
        rows,cols=dates.get_indexer(daily.trade_date),symbols.get_indexer(daily.ts_code)
        adjust=daily.adj_factor.where(daily.adj_factor.gt(0))
        for field in ("open","close"):
            grids[field][rows,cols]=(daily[field].where(daily[field].gt(0))*adjust).to_numpy()
        grids["pe"][rows,cols]=daily.pe_ttm.where(daily.pe_ttm.gt(0)).to_numpy()
        grids["ret"][rows,cols]=daily.pct_chg.to_numpy()/100
        grids["amp"][rows,cols]=((daily.high-daily.low)/daily.pre_close.where(daily.pre_close.gt(0))).to_numpy()
        sel=daily.trade_date.isin(all_signals)
        weekly.append(daily.loc[sel,KEY+["pb","total_mv","dv_ttm","amount"]].assign(symbol=cols[sel.to_numpy()]))
    panel=pd.concat(weekly,ignore_index=True)
    panel=panel.merge(stock,on="ts_code",how="left",validate="m:1")
    days_listed=(pd.to_datetime(panel.trade_date.astype(str),format="%Y%m%d")
                 -pd.to_datetime(panel.list_date,format="%Y%m%d",errors="coerce")).dt.days
    missing_list=int(days_listed.isna().sum())
    panel=panel.loc[(days_listed>=cfg.min_list_days)
                    &(panel.delist_date.isna()|panel.trade_date.lt(panel.delist_date))].copy()
    pe=np.full((len(all_signals),len(symbols)),np.nan,dtype=np.float32)
    mom=pe.copy()
    mom_short=pe.copy()
    vol=pe.copy()
    first_mom=signal_pos-cfg.momentum_skip-cfg.momentum_window+1
    for symbol in np.unique(panel.symbol):
        rolling=pd.Series(grids["pe"][:,symbol]).rolling(cfg.pe_window,min_periods=cfg.pe_min).median()
        med=rolling.to_numpy()[signal_pos]
        pe[:,symbol]=np.where(signal_pos+1>=cfg.pe_window,med,np.nan)
        mom[:,symbol]=amplitude_momentum(grids["ret"][:,symbol],grids["amp"][:,symbol],first_mom,cfg)
        short=126
        mom_short[:,symbol]=amplitude_momentum(grids["ret"][:,symbol],grids["amp"][:,symbol],
                                               signal_pos-cfg.momentum_skip-short+1,cfg,short)
        vol[:,symbol]=pd.Series(grids["ret"][:,symbol]).rolling(60,min_periods=40).std().to_numpy()[signal_pos]
    signal_rows=pd.Index(all_signals).get_indexer(panel.trade_date)
    panel["pe_m250"]=pe[signal_rows,panel.symbol]
    panel["momentum"]=mom[signal_rows,panel.symbol]
    panel["momentum_short"]=mom_short[signal_rows,panel.symbol]
    panel["vol60"]=vol[signal_rows,panel.symbol]
    panel["adj_close"]=grids["close"][dates.get_indexer(panel.trade_date),panel.symbol]
    panel,overlaps=industry_at_signal(root,panel)
    selected=all_signals[(all_signals>=cfg.start)&(signal_pos+1<len(days))]
    panel=panel.loc[panel.trade_date.isin(selected)].reset_index(drop=True)
    if panel.duplicated(KEY).any():
        raise ValueError("Duplicate stock-week keys after cleaning.")
    # The order price for week t is the next market opening. A missing opening
    # quote blocks trading; the previous observed mark remains until quotation.
    execution_idx=dates.get_indexer(selected)+1
    quotes=grids["open"][execution_idx].copy()
    # Carry forward daily openings, including any weekday quote between trades.
    idx=np.where(np.isfinite(grids["open"]),np.arange(len(days))[:,None],0)
    np.maximum.accumulate(idx,axis=0,out=idx)
    mark=grids["open"][idx[execution_idx],np.arange(shape[1])]
    limits=root/"stk_limit.csv"
    buy=sell=np.isfinite(quotes)
    checked=0
    if limits.exists():
        buy=buy.copy()
        sell=sell.copy()
        lim=keyed(limits,["up_limit","down_limit"],quality)
        # Compare unadjusted prices in the same units as the daily limit.
        for year in years:
            trading_days=days[execution_idx]
            year_days=trading_days[trading_days//10000==year]
            if not len(year_days):
                continue
            price=table(root/f"daily_{year}.csv",KEY+["open"])
            price=price.loc[price.trade_date.isin(year_days)].drop_duplicates(KEY,keep="last").merge(lim,on=KEY,how="inner")
            i=pd.Index(trading_days).get_indexer(price.trade_date)
            j=symbols.get_indexer(price.ts_code)
            keep=(j>=0)&(i>=0)&price.up_limit.notna()&price.down_limit.notna()
            i,j=i[keep],j[keep]
            buy[i,j]&=price.loc[keep,"open"].to_numpy()<price.loc[keep,"up_limit"].to_numpy()-1e-6
            sell[i,j]&=price.loc[keep,"open"].to_numpy()>price.loc[keep,"down_limit"].to_numpy()+1e-6
            checked+=int(keep.sum())
    audit={"first_raw_session":int(days[0]),"last_raw_session":int(days[-1]),"sessions":len(days),
           "first_full_pe_session":int(days[cfg.pe_window-1]),"first_full_momentum_session":int(days[cfg.momentum_window+cfg.momentum_skip-1]),
           "prehistory_years":[y for y in years if y<cfg.start//10000],
           "unknown_listing_stock_weeks_removed":missing_list,"industry_duplicate_starts":overlaps,
           "execution_limit_records_checked":checked,
           "execution_missing_open":int((~np.isfinite(quotes)).sum()),"data_audit":quality}
    return panel,selected,days[execution_idx],mark,buy,sell,audit
