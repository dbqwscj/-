"""One dependency-ordered raw-data-to-paper entry point."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .backtest import excess_test, metrics, simulate
from .avp import AdaptiveStudy
from .financial import attach_financial
from .market import load_market
from .research import M, R, scenarios
from .report import export_figures, latex_tables


def index_returns(path, execution):
    data=pd.read_csv(path,usecols=["trade_date","open"])
    if data.trade_date.duplicated().any():
        raise ValueError(f"Duplicate index dates in {path.name}")
    prices=data.set_index("trade_date").open.reindex(execution)
    if prices.isna().any() or not prices.gt(0).all():
        raise ValueError(f"Index opening prices are absent for required dates: {path.name}")
    return prices.pct_change().iloc[1:]


def periods(index,cfg):
    return {"full":index>0,"before_report":index<cfg.publication,
            "development":index<cfg.validation,
            "validation":(index>=cfg.validation)&(index<cfg.review),"review":index>=cfg.review}


def first_overlap(frame,names):
    result=frame[names].dropna()
    if result.empty:
        raise ValueError("No common observations for required portfolios.")
    if len(result)!=len(frame.loc[result.index[0]:result.index[-1]]):
        raise ValueError("Non-contiguous returns in portfolios.")
    return result


def validation_choice(summary,base="common_M0"):
    chosen=summary.loc[(summary.window=="validation")&(summary.suite=="common")].set_index("model")
    if base not in chosen.index:
        return "common_R0"
    broad=chosen.loc[chosen.index.intersection([f"common_R{i}" for i in range(8)])]
    eligible=broad.loc[(broad.sharpe>=chosen.at[base,"sharpe"])
                       &(broad.max_drawdown>=chosen.at[base,"max_drawdown"]-.05)]
    return eligible.cagr.idxmax() if len(eligible) else "common_R0"


def write_stats(stage, weekly, logs, cfg):
    base="common_M0"
    common=first_overlap(weekly,["common_"+s for s in M+R]+["CSI300"])
    if "CSI500" in weekly:
        common=common.join(weekly.CSI500)
    common.to_csv(stage/"common_returns.csv",index_label="return_date")
    rows=[]
    paired=[]
    for title,frame,b in [("common",common,base),("natural",weekly.filter(regex="^natural_|^CSI"),"natural_M0"),
                          ("quadrants",weekly.filter(regex="^quad_|^CSI"),None)]:
        if title=="quadrants":
            quad=[f"quad_Q{i}" for i in range(1,5) if f"quad_Q{i}" in frame]
            if len(quad)==4:
                frame=first_overlap(frame,quad+["CSI300"])
        for window,mask in periods(frame.index,cfg).items():
            year=frame.loc[mask]
            for name in frame:
                if title in {"natural","quadrants"} and name.startswith("CSI"):
                    continue
                sr=year[name].dropna()
                if not len(sr):
                    continue
                rows.append({"suite":title,"window":window,"model":name,"first":sr.index[0],"last":sr.index[-1],
                             **metrics(sr)})
                for comparator in filter(None,[b,"CSI300","CSI500" if name.endswith("M9") and "CSI500" in year else None]):
                    if name==comparator or comparator not in year:
                        continue
                    match=year[[name,comparator]].dropna()
                    if len(match)<6:
                        continue
                    e=excess_test(match[name]-match[comparator])
                    e["relative_cagr"]=((1+match[name]).prod()/(1+match[comparator]).prod())**(52/len(match))-1
                    paired.append({"suite":title,"window":window,"model":name,"comparator":comparator,
                                   "weeks":len(match),**e})
    summary=pd.DataFrame(rows)
    summary.to_csv(stage/"performance.csv",index=False)
    active=pd.DataFrame(paired)
    if not active.empty:
        active["holm_p"]=np.nan
        for window in active.window.unique():
            family=active.loc[active.suite.eq("common")&active.window.eq(window)&active.comparator.eq(base)
                              &active.model.isin([f"common_M{i}" for i in range(1,9)])].dropna(subset=["hac_p"])
            family=family.sort_values("hac_p")
            active.loc[family.index,"holm_p"]=np.minimum(1,np.maximum.accumulate(
                family.hac_p.to_numpy()*np.arange(len(family),0,-1)))
    active.to_csv(stage/"active_hac.csv",index=False)
    annual=(1+common).groupby(common.index//10000).prod()-1
    annual.to_csv(stage/"calendar_year_returns.csv",index_label="year")
    exposure=[]
    for label,log in logs.items():
        for win,mask in periods(log.index,cfg).items():
            p=log.loc[mask]
            if len(p):
                exposure.append({"model":label,"window":win,**p[["one_way_turnover","cash","holdings",
                     "median_cap","max_industry_weight","mean_f5","blocked_hold"]].mean().to_dict()})
    pd.DataFrame(exposure).to_csv(stage/"holding_exposures.csv",index=False)
    # Select only over the declared historical validation interval and record
    # the later segment separately. Same 30-name, weekly execution for all.
    selected=validation_choice(summary,base)
    (stage/"selection.json").write_text(json.dumps({"validation_rule":selected,
         "rolling_research_rule":"common_R8"},indent=2),encoding="utf-8")
    return common,summary,active,selected


def attribution(stage, common, style):
    if style.empty:
        return
    style=style.set_index("return_date")
    data=common.join(style).dropna(subset=["CSI300","SMB","HML"])
    groups=[]
    for model in ["common_M0","common_M2","common_M3","common_M9","common_R8"]:
        if model not in data or len(data)<8:
            continue
        X=np.column_stack([np.ones(len(data)),data[["CSI300","SMB","HML"]]])
        y=data[model].to_numpy()
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        fit=X@beta
        groups.append({"model":model,"n":len(data),"intercept_annual":52*beta[0],"market":beta[1],
                       "smb":beta[2],"hml":beta[3],"r_squared":1-np.sum((y-fit)**2)/np.sum((y-y.mean())**2)})
    pd.DataFrame(groups).to_csv(stage/"style_attribution.csv",index=False)


def run(data,out,csi500,cfg):
    data,out=data.resolve(),out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if cfg.start>=cfg.end or cfg.n<2 or not 0<=cfg.fee<.1:
        raise ValueError("Invalid date range, holding count or fee.")
    if out==data or data in out.parents or out in data.parents:
        raise ValueError("Output must be independent of the raw data directory.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".value_plus_",dir=out.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        print("Market and unified calendar",flush=True)
        panel,signal,execution,marks,buy,sell,audit=load_market(data,cfg)
        print("Point-in-time financial features",flush=True)
        panel=attach_financial(data,panel)
        print("F1–F9, conditional tests, M/R portfolio scores",flush=True)
        quoted=buy|sell
        avp=AdaptiveStudy(cfg)
        orders,ic,coverage,partial,corr,style,attributes=scenarios(panel,signal,execution,marks,quoted,cfg,avp)
        if ic.empty:
            raise ValueError("No eligible factor results; inspect raw input coverage.")
        ic.to_csv(stage/"factor_weekly.csv",index=False)
        coverage.to_csv(stage/"coverage.csv",index=False)
        partial.to_csv(stage/"orthogonality_ic.csv",index=False)
        pd.concat(corr).groupby(["a","b"])["corr"].mean().unstack().to_csv(stage/"score_correlation.csv")
        audits=pd.DataFrame(audit.pop("data_audit"))
        audits.to_csv(stage/"raw_input_audit.csv",index=False)
        (stage/"run_metadata.json").write_text(json.dumps({"settings":asdict(cfg),"market_audit":audit,
                                                        "csi500_provided":csi500 is not None},indent=2),encoding="utf-8")
        print("Next-open simulation and sensitivity",flush=True)
        logs={}
        for k,ss in orders.items():
            # Top-N with hold/buy buffer is implemented by the simulator.
            log=simulate(ss,signal,execution,marks,buy,sell,cfg.n,cfg.fee,attributes=attributes,
                         buffer=1.5 if k=="common_R6" else None)
            if not log.empty:
                logs[k]=log
        required={"common_"+s for s in M+R}
        if not required.issubset(logs):
            raise ValueError("Missing common portfolio experiment: "+", ".join(sorted(required-set(logs))))
        weekly=pd.DataFrame({k:v.net for k,v in logs.items()})
        weekly["CSI300"]=index_returns(data/"index_daily_000300SH.csv",execution)
        if csi500 is not None:
            weekly["CSI500"]=index_returns(csi500,execution)
        print("Adaptive Value Plus allocation and ablations",flush=True)
        avp.finish(stage/"avp",signal,execution,marks,buy,sell,attributes,weekly.filter(regex="^CSI"))
        weekly.to_csv(stage/"weekly_returns.csv",index_label="return_date")
        pd.concat(logs,names=["model"]).to_csv(stage/"weekly_execution.csv")
        common,summary,active,selected=write_stats(stage,weekly,logs,cfg)
        checks=[]
        variants=[("baseline",1,cfg.n,cfg.fee),("no_fee",1,cfg.n,0),
                  ("30bp",1,cfg.n,.003),("50bp",1,cfg.n,.005),("two_weeks",2,cfg.n,cfg.fee),
                  ("four_weeks",4,cfg.n,cfg.fee),("20_names",1,20,cfg.fee),("50_names",1,50,cfg.fee),
                  ("delay_1w",1,cfg.n,cfg.fee),("missing_shock",1,cfg.n,cfg.fee)]
        for name in ["common_M0","common_M2","common_M3","common_M9","common_R0","common_R8"]:
            for scenario,gap,n,fee in variants:
                log=simulate(orders[name],signal,execution,marks,buy,sell,n,fee,gap,
                             lag=1 if scenario=="delay_1w" else 0,
                             missing_shock=-.30 if scenario=="missing_shock" else 0.0)
                if log.empty:
                    continue
                log=log.reindex(common.index).dropna(subset=["net"])
                for period,mask in periods(log.index,cfg).items():
                    if period not in {"full","review"}:
                        continue
                    rows=log.loc[mask]
                    checks.append({"model":name,"period":period,"scenario":scenario,"gap":gap,"n":n,"fee":fee,
                                   "turnover":rows.one_way_turnover.mean(),**metrics(rows.net)})
        pd.DataFrame(checks).to_csv(stage/"sensitivity.csv",index=False)
        attribution(stage,common,style)
        export_figures(stage,common,ic,coverage,cfg,selected)
        latex_tables(stage,summary,active,ic)
        from .avp_figures import export_avp
        export_avp(stage)
        stage.rename(out)
    print(f"Finished: {out}",flush=True)
