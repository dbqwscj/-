"""Optional raw acquisition. Run with your own permissions and data directory."""
import argparse
from pathlib import Path
import os
import time

import pandas as pd

from value_plus.market import DAILY,BASIC,KEY


def write(path, frame):
    if path.exists():
        return
    if frame.empty:
        raise ValueError(f"Cannot write empty input: {path.name}")
    pending=path.with_suffix(".partial")
    frame.to_csv(pending,index=False,encoding="utf-8-sig")
    pending.replace(path)


def fetch_index_tencent(root, years):
    """Public index fallback used when no Tushare CSI500 daily file is available."""
    import requests
    out=root/"index_daily_000905SH.csv"
    if out.exists():
        return
    url="https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    records=[]
    with requests.Session() as session:
        for y in years:
            response=session.get(url,params={"param":f"sh000905,day,{y}-01-01,{y}-12-31,300,qfq"},timeout=20)
            response.raise_for_status()
            payload=response.json()
            if payload["code"]!=0:
                raise RuntimeError(f"CSI500 request failed for {y}.")
            rows=payload["data"]["sh000905"]["day"]
            if not rows:
                raise ValueError(f"No CSI500 dates in {y}.")
            records.extend((int(row[0].replace("-","")),float(row[1]),float(row[2])) for row in rows)
    write(out,pd.DataFrame(records,columns=["trade_date","open","close"]).drop_duplicates("trade_date"))


class Provider:
    def __init__(self, pause):
        import tushare
        token=os.environ.get("TUSHARE_TOKEN")
        if not token:
            raise SystemExit("Set TUSHARE_TOKEN in the environment for Tushare downloads.")
        self.pro=tushare.pro_api(token)
        self.pause=pause

    def call(self, endpoint, fields, **params):
        time.sleep(self.pause)
        try:
            frame=getattr(self.pro,endpoint)(fields=",".join(fields),**params)
        except Exception:
            raise RuntimeError(f"Tushare request failed for {endpoint}; check network, permission, and quota.") from None
        if frame is None:
            raise RuntimeError(f"Tushare returned no result for {endpoint}.")
        if frame.empty:
            return pd.DataFrame(columns=fields)
        return frame[fields]

    def pages(self, endpoint, fields, page, **params):
        chunks=[]
        signatures=set()
        for i in range(100):
            frame=self.call(endpoint,fields,limit=page,offset=i*page,**params)
            if frame.empty:
                break
            sig=tuple(frame.iloc[0].astype(str))+tuple(frame.iloc[-1].astype(str))
            if sig in signatures:
                raise RuntimeError(f"{endpoint} repeated a page; use smaller period or a finer identifier.")
            signatures.add(sig)
            chunks.append(frame)
            if len(frame)<page:
                break
        else:
            raise RuntimeError(f"Pagination did not finish: {endpoint}.")
        return pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=fields)


def trade_calendar(pro, root, years):
    required=["exchange","cal_date","is_open","pretrade_date"]
    p=root/"trade_cal.csv"
    if not p.exists():
        write(p,pd.concat([pro.call("trade_cal",required,exchange="SSE",
                                    start_date=f"{y}0101",end_date=f"{y}1231") for y in years]))
    cal=pd.read_csv(p)
    return cal.loc[cal.is_open.eq(1),"cal_date"].astype(int)


def stock_and_industry(pro, root):
    p=root/"stock_basic_full.csv"
    ids=["ts_code","list_date","delist_date"]
    if not p.exists():
        write(p,pd.concat([pro.call("stock_basic",ids,exchange=exchange,list_status=status)
                            for exchange in ("SSE","SZSE","BSE") for status in ("L","D","P")])
              .drop_duplicates("ts_code"))
    p=root/"sw_member_history.csv"
    if p.exists():
        return
    sectors=pro.call("index_classify",["index_code"],level="L3",src="SW2021")
    fields=["l1_code","l1_name","ts_code","in_date","out_date"]
    frames=[pro.pages("index_member_all",fields,1500,l3_code=code,is_new=active)
            for code in sectors.index_code for active in ("Y","N")]
    write(p,pd.concat(frames).drop_duplicates())


def daily_files(pro, root, years, days):
    for endpoint, fields in [("daily",DAILY),("daily_basic",BASIC),("adj_factor",["adj_factor"])]:
        for y in years:
            path=root/f"{endpoint}_{y}.csv"
            if path.exists():
                continue
            date=days.loc[days//10000==y]
            print(f"Downloading {endpoint}: {y}",flush=True)
            rows=[pro.pages(endpoint,KEY+fields,5000,trade_date=str(d)) for d in date]
            write(path,pd.concat(rows))


def financial_files(pro, root, years):
    columns=["ts_code","ann_date","f_ann_date","end_date","report_type"]
    for endpoint, extra in [("income_vip",["n_income_attr_p"]),
                           ("balancesheet_vip",["total_assets","total_hldr_eqy_exc_min_int"])]:
        path=root/f"{endpoint}.csv"
        if path.exists():
            continue
        rows=[pro.pages(endpoint,columns+extra,3000,period=f"{y}{q}",report_type="1")
              for y in range(years[0]-2,years[-1]+1) for q in ("0331","0630","0930","1231")]
        write(path,pd.concat(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--start-year",type=int,default=2014)
    p.add_argument("--end-year",type=int,default=2025)
    p.add_argument("--pause",type=float,default=1.25)
    p.add_argument("--sections",nargs="+",required=True,
                   choices=["calendar","membership","market","financial","index","csi500-public"])
    a=p.parse_args()
    if not 1990<=a.start_year<=a.end_year or a.pause<0:
        p.error("Check year range and pause.")
    a.out.mkdir(parents=True,exist_ok=True)
    years=range(a.start_year,a.end_year+1)
    groups=set(a.sections)
    if groups-{"csi500-public"}:
        pro=Provider(a.pause)
        if groups&{"calendar","market"}:
            days=trade_calendar(pro,a.out,years)
            if "market" in groups:
                daily_files(pro,a.out,years,days)
        if "membership" in groups:
            stock_and_industry(pro,a.out)
        if "financial" in groups:
            financial_files(pro,a.out,years)
        if "index" in groups:
            for code in ("000300","000905"):
                path=a.out/f"index_daily_{code}SH.csv"
                if not path.exists():
                    rows=[pro.call("index_daily",["trade_date","open","close"],ts_code=f"{code}.SH",
                                   start_date=f"{y}0101",end_date=f"{y}1231") for y in years]
                    write(path,pd.concat(rows))
    if "csi500-public" in groups:
        fetch_index_tencent(a.out,years)

if __name__=="__main__":
    main()
