"""Adaptive Value Plus specifications, conditional diagnostics and controlled comparisons."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .backtest import excess_test,metrics,simulate
from .dynamic_weights import weights_from_history

FACTORS=["F5","F8","F9","F10","F11","F10_k25","F10_k100","profit_signed","profit_quality",
         "D1","D2","D3","D4","D5","momentum","momentum_robust"]
MAIN=["AVP-1","AVP-2","AVP-3","AVP-4","AVP-Full"]
REVERSE=["No valuation shrinkage","No dividend quality","No dynamic weights","No trap penalty","No risk controls"]
BASELINES=["M0","M3","M9","CSI300"]
MATCHED=["M0","M3","M9",*MAIN,*REVERSE]
VALS=["F5","F8","F9","F10","F11"]
GROUP_FIELDS=["F5","F10","profit_signed","profit_quality","D2","D5","momentum","momentum_robust","D1","D3","D4"]
STEPS=["Base size/BP","Listed at least 250 days","+ Industry","+ ROE","+ Positive PE window","+ Momentum","+ Complete"]


@dataclass(frozen=True)
class Specification:
    value:str="F10"
    dividend:str="D5"
    dynamic:bool=True
    trap:str="soft"
    risk:bool=True
    window:int=52
    theta:float=.15
    power:float=.5
    n:int=30
    fee:float=.001


def specifications(cfg):
    final=Specification(window=cfg.avp_lookback,theta=cfg.avp_trap,power=cfg.avp_vol_power,n=cfg.n,fee=cfg.fee)
    return {
        "AVP-1":replace(final,dividend="D2",dynamic=False,trap="hard",risk=False),
        "AVP-2":replace(final,dynamic=False,trap="hard",risk=False),
        "AVP-3":replace(final,trap="hard",risk=False),
        "AVP-4":replace(final,risk=False),
        "AVP-Full":final,
        "No valuation shrinkage":replace(final,value="F5"),
        "No dividend quality":replace(final,dividend="D2"),
        "No dynamic weights":replace(final,dynamic=False),
        "No trap penalty":replace(final,trap="none"),
        "No risk controls":replace(final,risk=False),
        "IC 26 weeks":replace(final,window=26),
        "IC 104 weeks":replace(final,window=104),
        "Kappa 25":replace(final,value="F10_k25"),
        "Kappa 100":replace(final,value="F10_k100"),
        "Trap 0.05":replace(final,theta=.05),
        "Trap 0.25":replace(final,theta=.25),
        "Vol power 0":replace(final,power=0),
        "Vol power 1":replace(final,power=1),
        "20 names":replace(final,n=20),
        "50 names":replace(final,n=50),
        "No fee":replace(final,fee=0),
        "30 bp":replace(final,fee=.003),
        "50 bp":replace(final,fee=.005),
    }


def rank_keys(x):
    return ((-x.total_mv).rank(pct=True)+(1/x.pb).rank(pct=True))/2


def ranked_rows(frame,returns,names,groups):
    valid=frame[names].join(returns.rename("ret")).dropna()
    if len(valid)<groups*3:
        return []
    ranks=valid[names].rank()
    corr=ranks.corrwith(valid.ret.rank())
    rank_bin=np.ceil(valid[names].rank(method="first",pct=True)*groups).astype(int)
    result=[]
    for name in names:
        means=valid.ret.groupby(rank_bin[name]).mean().reindex(range(1,groups+1))
        result.append({"factor":name,"n":len(valid),"ic":corr[name],"spread":means.iloc[-1]-means.iloc[0],
                       **{f"q{i}":means.loc[i] for i in means.index}})
    return result


def circular_block_indices(n, n_boot, block, seed):
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(n_boot,int(np.ceil(n/block)),1))
    wrapped=(starts+np.arange(block))%n
    return wrapped.reshape(n_boot,-1)[:,:n]


def circular_interval(r,n_boot=2000,block=8,seed=20261213):
    r=np.asarray(pd.Series(r).dropna(),dtype=float)
    if len(r)<block*2:
        return np.nan,np.nan
    means=52*r[circular_block_indices(len(r),n_boot,block,seed)].mean(axis=1)
    return np.quantile(means,[.025,.975])


def enrich(x):
    c=x.copy()
    r=c[["dv_ttm","roe_ttm","profit_stability","profit_assets","momentum","momentum_short"]].rank(pct=True)
    c["D1"]=c.dv_ttm/100
    c["D2"]=c.div_expected
    c["D3"]=(c.D1*(1+.5*c.ttm_yoy.clip(-.5,.5))).clip(0,.30).where(c.D1.ne(0),0)
    c["D4"]=.5*r.dv_ttm+.5*r.profit_stability
    c["D5"]=.5*r.dv_ttm+.25*r.roe_ttm+.25*r.profit_stability
    c["profit_quality"]=.7*r.profit_assets+.3*r.profit_stability
    c["momentum_robust"]=(r.momentum+r.momentum_short)/2
    return c


def sort_score(score):
    return score.sort_values(ascending=False,kind="stable").index.to_numpy(dtype=np.int32)


def periods(index,cfg):
    return {"full":index>0,"development":index<cfg.validation,
            "validation":(index>=cfg.validation)&(index<cfg.review),
            "review":index>=cfg.review,"before_report":index<cfg.publication}


class AdaptiveStudy:
    def __init__(self,cfg):
        self.cfg=cfg
        self.spec=specifications(cfg)
        self.orders={name:[] for name in ["M0","M3","M9",*self.spec,*STEPS]}
        self.history=[]
        self.last_weights={}
        self.weights_log=[]
        self.groups=[]
        self.pool=[]
        self.domains=[]
        self.snapshot=None
        self.style=[]

    def observe(self,raw,x,quad,returns,day,end):
        from .valuation import orthogonal
        c=enrich(x) if len(x) else x
        choice={}
        ladder=[raw]
        list_days=(pd.to_datetime(str(day),format="%Y%m%d")-
                   pd.to_datetime(raw.list_date,format="%Y%m%d",errors="coerce")).dt.days
        ladder.append(raw.loc[list_days.ge(250)])
        for fields in (["industry"],["roe_q"],["pe_m250"],["momentum"]):
            ladder.append(ladder[-1].dropna(subset=fields))
        blank=np.empty(0,dtype=np.int32)
        quote={"signal_date":day,"return_date":end,"market":len(raw),"valuation":len(x)}
        if len(c):
            common=c.dropna(subset=FACTORS+["vol60","roe_yoy","dv_ttm"])
            common=common.loc[common.vol60.gt(0)&common.dv_ttm.ge(0)]
            ladder.append(ladder[-1].loc[ladder[-1].index.intersection(common.index)])
            for label,frame in zip(STEPS,ladder):
                choice[label]=sort_score(rank_keys(frame))
                quote[label]=len(frame)
            mask=quad.reindex(common.index)
            low=common.loc[mask.notna()]
            hard=low.index[~mask.loc[low.index].eq(4)]
            quote.update({"common":len(common),"low":len(low),"hard":len(hard)})
            for scope,frame,names,buckets in [("valuation",x,VALS,10),("quality",low,GROUP_FIELDS,3),
                                               ("hard_quality",low.loc[hard],GROUP_FIELDS,3)]:
                self.groups.extend({"scope":scope,"signal_date":day,"return_date":end,**r}
                                   for r in ranked_rows(frame,returns,names,buckets))
            for size,grp in x.groupby("domain_n"):
                self.domains.append({"signal_date":day,"size":size,"stocks":len(grp),
                                     "weight":grp.domain_weight.mean()})
            if self.snapshot is None or int(day)==20230630:
                self.snapshot=x[["industry","pe_group","pb","roe_q","domain_n","domain_weight"]].copy()
            if len(common)>=self.cfg.min_sample and len(hard)>=max(50,self.cfg.n):
                choice.update({"M0":sort_score(rank_keys(common)),
                               "M3":sort_score(((-common.total_mv).rank(pct=True)+common.F1.rank(pct=True)
                                                 +orthogonal(common).rank(pct=True))/3)})
                ranks=low.groupby("industry")[FACTORS].rank(pct=True)
                original=["F5","profit_signed","D2","momentum"]
                choice["M9"]=sort_score(ranks.loc[hard,original].mean(axis=1))
                trap=(1-low.roe_yoy.rank(pct=True))*(1-low.dv_ttm.rank(pct=True))
                quote.update({"trap_median":trap.median(),"trap_q4":trap.loc[low.index.difference(hard)].mean(),
                              "trap_other":trap.loc[hard].mean()})
                solved={}
                for label,s in self.spec.items():
                    cols=[s.value,"profit_signed",s.dividend,"momentum"]
                    signature=(s.value,s.dividend,s.window)
                    if s.dynamic and signature not in solved:
                        prior=self.last_weights.get(signature,np.full(4,.25))
                        solved[signature]=weights_from_history(self.history,day,[FACTORS.index(f) for f in cols],
                                                               s.window,prior,self.cfg.avp_redundancy,self.cfg.avp_smoothing)
                        self.last_weights[signature]=solved[signature][0]
                    w,fallback=solved[signature] if s.dynamic else (np.full(4,.25),False)
                    final=ranks.loc[hard if s.trap=="hard" else low.index,cols]@w
                    if s.trap=="soft":
                        final=final-s.theta*trap
                    choice[label]=sort_score(final)
                    if label=="AVP-Full":
                        self.weights_log.append({"signal_date":day,"valuation":w[0],"profit":w[1],
                                                 "dividend":w[2],"momentum":w[3],"fallback":int(fallback)})
                aligned=ranks.join(returns.rename("future")).dropna()
                if len(aligned)>30:
                    # Constant ranks are uninformative. Set their off-diagonal correlations to zero.
                    rho=ranks.corr(method="spearman").fillna(0).to_numpy()
                    np.fill_diagonal(rho,1)
                    self.history.append((end,aligned[FACTORS].corrwith(aligned.future,method="spearman").fillna(0).to_numpy(),rho))
                matched=common[["total_mv","F1"]].join(returns.rename("future")).dropna()
                p1=(-matched.total_mv).rank(pct=True)
                p2=matched.F1.rank(pct=True)
                self.style.append({"return_date":end,"SMB":matched.future[p1>.7].mean()-matched.future[p1<=.3].mean(),
                                   "HML":matched.future[p2>.7].mean()-matched.future[p2<=.3].mean()})
        else:
            for label,frame in zip(STEPS,ladder):
                choice[label]=sort_score(rank_keys(frame))
                quote[label]=len(frame)
        self.pool.append(quote)
        for name in self.orders:
            self.orders[name].append(choice.get(name,blank))

    def finish(self,stage,signal,execution,marks,buy,sell,attrs,benchmarks):
        cfg=self.cfg
        stage.mkdir()
        log={}
        for name,orders in self.orders.items():
            spec=self.spec.get(name)
            if spec is None:
                log[name]=simulate(orders,signal,execution,marks,buy,sell,cfg.n,cfg.fee,attributes=attrs)
            else:
                risk=(cfg.avp_stock_cap,cfg.avp_industry_cap,spec.power) if spec.risk else None
                log[name]=simulate(orders,signal,execution,marks,buy,sell,spec.n,spec.fee,attributes=attrs,
                                   buffer=1.5 if spec.risk else None,risk=risk)
        if any(log[n].empty for n in MATCHED):
            raise ValueError("No AVP common coverage; inspect financial prehistory and factor inputs.")
        rets=pd.DataFrame({k:s.net for k,s in log.items() if not s.empty}).join(benchmarks)
        sample=rets[MATCHED+["CSI300"]].dropna().index
        if not len(sample):
            raise ValueError("No aligned AVP portfolio sample.")
        assert len(sample)==len(rets.loc[sample[0]:sample[-1]])
        perf,excess,expo=[],[],[]
        for phase,keep in periods(sample,cfg).items():
            ids=sample[keep]
            if len(ids)<2:
                continue
            for name,r in rets.loc[ids].items():
                if r.isna().any():
                    continue
                a={"window":phase,"model":name,"first":ids[0],"last":ids[-1],**metrics(r)}
                if name in log:
                    trade=log[name].loc[ids]
                    a["turnover"]=trade.one_way_turnover.mean()
                    exp=trade[["max_industry_weight","max_stock_weight","cash","median_cap","median_amount","blocked_hold"]]
                    expo.append({"window":phase,"model":name,**exp.mean().to_dict(),
                                 "sector_violations":int(exp.max_industry_weight.gt(cfg.avp_industry_cap+1e-8).sum()),
                                 "stock_violations":int(exp.max_stock_weight.gt(cfg.avp_stock_cap+1e-8).sum())})
                if name!="M0":
                    active=r-rets.loc[ids,"M0"]
                    a["ir"]=52*active.mean()/(np.sqrt(52)*active.std()) if active.std()>0 else np.nan
                    low,high=circular_interval(active)
                    exposure={"window":phase,"model":name,**excess_test(active),
                              "relative_cagr":((1+r).prod()/(1+rets.loc[ids,"M0"]).prod())**(52/len(ids))-1,
                              "bootstrap_low":low,"bootstrap_high":high}
                    excess.append(exposure)
                a["calmar"]=a["cagr"]/abs(a["max_drawdown"]) if a["max_drawdown"] else np.nan
                perf.append(a)
        metrics_df=pd.DataFrame(perf)
        et=pd.DataFrame(excess)
        et["holm_p"]=np.nan
        for phase in et.window.unique():
            fam=et.loc[et.window.eq(phase)&et.model.isin(MAIN)].dropna(subset=["hac_p"]).sort_values("hac_p")
            et.loc[fam.index,"holm_p"]=np.minimum(1,np.maximum.accumulate(fam.hac_p.to_numpy()*np.arange(len(fam),0,-1)))
        et.to_csv(stage/"active.csv",index=False)
        metrics_df.to_csv(stage/"performance.csv",index=False)
        pd.DataFrame(expo).to_csv(stage/"exposures.csv",index=False)
        rets.loc[sample].to_csv(stage/"returns.csv",index_label="return_date")
        pd.concat({k:v.loc[v.index.intersection(sample)] for k,v in log.items() if not v.empty},
                  names=["model"]).to_csv(stage/"execution.csv")
        groups=pd.DataFrame(self.groups)
        groups.to_csv(stage/"factor_weekly.csv",index=False)
        totals=[]
        for (scope,name),x in groups.groupby(["scope","factor"]):
            i=x.ic.dropna()
            low,high=circular_interval(x.spread)
            means=x.filter(regex=r"^q\d+$").dropna(how="all",axis=1).mean()
            mono=np.corrcoef(np.arange(1,len(means)+1),means.rank())[0,1]
            totals.append({"scope":scope,"factor":name,"weeks":len(i),"ic":i.mean(),"icir":i.mean()/i.std(),
                           "annual_spread":52*x.spread.mean(),"spread_low":low,"spread_high":high,"monotonicity":mono})
        pd.DataFrame(totals).to_csv(stage/"factors.csv",index=False)
        pd.DataFrame(self.pool).to_csv(stage/"coverage.csv",index=False)
        pd.DataFrame(self.domains).to_csv(stage/"shrinkage.csv",index=False)
        pd.DataFrame(self.weights_log).to_csv(stage/"weights.csv",index=False)
        pd.DataFrame(self.style).to_csv(stage/"style.csv",index=False)
        self.snapshot.to_csv(stage/"domains_example.csv",index=False)
        corr=pd.DataFrame(np.mean([v[2] for v in self.history],axis=0),index=FACTORS,columns=FACTORS)
        corr.to_csv(stage/"factor_correlation.csv")
        style_ret=rets.loc[sample].join(pd.DataFrame(self.style).set_index("return_date")).dropna()
        X=np.column_stack([np.ones(len(style_ret)),style_ret[["CSI300","SMB","HML"]]])
        betas=[]
        for name in ("M0","M3","M9","AVP-4","AVP-Full"):
            y=style_ret[name].to_numpy()
            beta=np.linalg.lstsq(X,y,rcond=None)[0]
            betas.append({"model":name,"annual_intercept":52*beta[0],"market":beta[1],"SMB":beta[2],
                          "HML":beta[3],"r_squared":1-np.sum((y-X@beta)**2)/np.sum((y-y.mean())**2)})
        pd.DataFrame(betas).to_csv(stage/"attribution.csv",index=False)
