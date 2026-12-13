"""Quarter-key financial features with conservative disclosure-date matching."""
import numpy as np
import pandas as pd

from .market import table


def quarter_id(date):
    return date // 10000 * 4 + (date//100 % 100 - 1)//3


def normalize(frame, values):
    frame=frame.loc[frame.report_type.eq(1)].dropna(subset=["end_date"]).copy()
    frame=frame.loc[frame.end_date.mod(10000).isin([331,630,930,1231])]
    frame["q"]=quarter_id(frame.end_date.astype(int))
    frame["seen"]=frame[["ann_date","f_ann_date"]].max(axis=1)
    frame=frame.loc[frame.seen.notna() & (frame.seen>=frame.end_date)]
    # First disclosed consolidated statement, never replace it with a later revision.
    return (frame.sort_values(["seen","ts_code","q"],kind="stable")
            .drop_duplicates(["ts_code","q"]).set_index(["ts_code","q"])[["seen",*values]])


def lookup(source, index, offsets, value):
    keys=index.get_level_values(0)
    qs=index.get_level_values(1)
    return [source[value].reindex(pd.MultiIndex.from_arrays([keys,qs-k])).to_numpy(dtype=float)
            for k in offsets]


def single_quarter(inc):
    index=inc.index
    [previous]=lookup(inc,index,[1],"profit")
    [prior_seen]=lookup(inc,index,[1],"seen")
    is_q1=index.get_level_values(1).to_numpy()%4==0
    current=inc.profit.to_numpy()
    seen=inc.seen.to_numpy()
    return pd.DataFrame({"profit":np.where(is_q1,current,current-previous),
                         "seen":np.where(is_q1,seen,np.maximum(seen,prior_seen))},index=index)


def valid_growth(now, old, signed):
    den=np.abs(old) if signed else old
    return np.divide(now-old,den,out=np.full(len(now),np.nan),where=np.abs(den)>=1.0)


def max_complete(*a):
    return np.maximum.reduce(a)


def financial_features(inc, assets):
    single=single_quarter(inc)
    p=lookup(single,inc.index,range(8),"profit")
    seen=lookup(single,inc.index,range(8),"seen")
    book=assets.reindex(inc.index)
    eq=book.equity.where(book.equity.gt(0)).to_numpy()
    roe=np.clip(100*p[0]/eq,-200,200)
    prior_roe=lookup(pd.DataFrame({"roe":roe},index=inc.index),inc.index,[4],"roe")[0]
    roe_seen=np.maximum(seen[0],book.seen.to_numpy())
    rlag=lookup(pd.DataFrame({"seen":roe_seen},index=inc.index),inc.index,[4],"seen")[0]
    lag_assets=lookup(assets,inc.index,[4,5],"assets")
    lag_asset_seen=lookup(assets,inc.index,[4,5],"seen")
    classic0,classic1=valid_growth(p[0],p[4],False),valid_growth(p[1],p[5],False)
    f_clock=max_complete(seen[0],seen[1],seen[4],seen[5])
    ttm,ttm_lag=sum(p[:4]),sum(p[4:])
    total_assets=np.asarray(lookup(assets,inc.index,range(8),"assets"))
    roa=np.divide(p,total_assets,out=np.full_like(total_assets,np.nan),where=total_assets>0)
    stability=-np.std(roa,axis=0,ddof=1)
    stability_seen=np.maximum(max_complete(*seen),max_complete(*lookup(assets,inc.index,range(8),"seen")))
    denom=[np.where(a>0,a,np.nan) for a in lag_assets]
    series={
        "roe_q":(roe,roe_seen),
        "roe_yoy":(roe-prior_roe,np.maximum(roe_seen,rlag)),
        "profit_signed":(valid_growth(p[0],p[4],True)-valid_growth(p[1],p[5],True),f_clock),
        "profit_classic":(classic0-classic1,f_clock),
        "profit_classic_clip":(np.clip(np.clip(classic0,-.9,5)-np.clip(classic1,-.9,5),-2,2),f_clock),
        "profit_assets":((p[0]-p[4])/denom[0]-(p[1]-p[5])/denom[1],max_complete(f_clock,*lag_asset_seen)),
        "ttm_yoy":(valid_growth(ttm,ttm_lag,True),max_complete(*seen)),
        "ttm_yoy_classic":(valid_growth(ttm,ttm_lag,False),max_complete(*seen)),
        "ttm_previous":(ttm_lag,max_complete(*seen[4:])),
        "ttm_current":(ttm,max_complete(*seen[:4])),
        "roe_ttm":(100*ttm/eq,np.maximum(max_complete(*seen[:4]),book.seen.to_numpy())),
        "profit_stability":(stability,stability_seen),
    }
    return series


def attach_financial(root, panel):
    cols=["ts_code","end_date","ann_date","f_ann_date","report_type"]
    income=table(root/"income_vip.csv",cols+["n_income_attr_p"]).rename(columns={"n_income_attr_p":"profit"})
    asset=table(root/"balancesheet_vip.csv",cols+["total_assets","total_hldr_eqy_exc_min_int"]).rename(
        columns={"total_assets":"assets","total_hldr_eqy_exc_min_int":"equity"})
    inc=normalize(income,["profit"])
    assets=normalize(asset,["assets","equity"])
    raw=inc.reset_index().sort_values(["seen","ts_code","q"],kind="stable")
    # Later publication of an older quarter must not replace a newer report.
    raw=raw.loc[raw.q.ge(raw.groupby("ts_code").q.cummax())].copy()
    raw["seen"]=raw.seen.astype("int64")
    base=pd.merge_asof(panel.sort_values(["trade_date","ts_code"]),raw[["ts_code","seen","q"]],
                       left_on="trade_date",right_on="seen",by="ts_code",allow_exact_matches=False)
    index=pd.MultiIndex.from_arrays([base.ts_code,base.q])
    clock=base.trade_date.to_numpy()
    assert (base.seen.dropna()<base.loc[base.seen.notna(),"trade_date"]).all()
    for name,(value,seen) in financial_features(inc,assets).items():
        data=pd.DataFrame({"value":value,"known":seen},index=inc.index).reindex(index)
        usable=data.known.to_numpy()<clock
        base[name]=np.where(usable,data.value.to_numpy(),np.nan)
        base[name+"_available"]=np.where(usable,data.known.to_numpy(),np.nan)
        assert (base.loc[usable,name+"_available"]<base.loc[usable,"trade_date"]).all()
    # In the report proxy, positive historical dividend is scaled by signed TTM growth.
    # Real zeros stay zero, while missing dividend data remain unavailable.
    dv=base.dv_ttm.where(base.dv_ttm.ge(0))/100
    for out,growth in [("div_expected","ttm_yoy"),("div_classic","ttm_yoy_classic")]:
        base[out]=(dv*(1+base[growth])).clip(0,.30).where(dv.ne(0),0)
    return base.drop(columns=["seen"])
