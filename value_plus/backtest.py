"""Weekly next-open execution with drift, blocked sells and explicit cash."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .portfolio_opt import risk_rebalance


def one_way(old,target):
    changes=sum(abs(target.get(s,0)-old.get(s,0)) for s in old.keys()|target.keys())
    return (changes+abs(sum(old.values())-sum(target.values())))/2

def rebalance(old, order, can_buy, can_sell, n):
    locked={s:w for s,w in old.items() if not can_sell[s]}
    slots=max(n-len(locked),0)
    chosen=[]
    for s in order:
        s=int(s)
        if len(chosen)==slots:
            break
        if s not in locked and (can_buy[s] or s in old):
            chosen.append(s)
    remaining=max(1-sum(locked.values()),0)
    unit=min(1/n,remaining/max(len(chosen),1))
    target=locked | {s:unit if can_buy[s] else min(unit,old[s]) for s in chosen}
    # A price limit may prohibit a purchase while still permitting a sale.
    return target,one_way(old,target)


def simulate(orders, signal, execution, marks, buy, sell, n, fee, gap=1, attributes=None, buffer=None,
             lag=0, missing_shock=0.0, risk=None):
    pos={}
    rows=[]
    start=next((i for i,o in enumerate(orders[:-1]) if len(o)>=n),None)
    if start is None or start+lag>=len(signal)-1:
        return pd.DataFrame()
    start+=lag
    known_industry={}
    for i in range(start,len(signal)-1):
        turnover=0.
        attrs=attributes[i] if attributes is not None else None
        if (i-start)%gap==0:
            order=orders[i-lag]
            if buffer is not None:
                keep=[s for s in order[:int(np.ceil(n*buffer))] if s in pos]
                keep_set=set(keep)
                order=[*keep,*(s for s in order if s not in keep_set)]
            if len(order):
                if risk is None:
                    pos,turnover=rebalance(pos,order,buy[i],sell[i],n)
                else:
                    target=risk_rebalance(pos,order,buy[i],sell[i],n,attrs,known_industry,risk)
                    turnover=one_way(pos,target)
                    pos=target
        keys=np.fromiter(pos,dtype=int)
        weight=np.fromiter(pos.values(),dtype=float)
        begin=marks[i,keys]
        end=marks[i+1,keys]
        r=np.divide(end,begin,out=np.ones(len(keys)),where=np.isfinite(begin)&np.isfinite(end)&(begin>0))-1
        if missing_shock:
            newly_missing=(buy[i,keys]|sell[i,keys]) & ~(buy[i+1,keys]|sell[i+1,keys])
            r=np.where(newly_missing,r+(1+r)*missing_shock,r)
        gross=weight@r
        if 1+gross<=0:
            raise ValueError("Non-positive wealth; inspect marks.")
        net=gross-fee*turnover
        size=np.nan
        industry_max=np.nan
        value=np.nan
        amount=np.nan
        if attrs is not None and len(keys):
            lookup=attrs.reindex(keys)
            size=lookup.total_mv.median()
            group=lookup.industry.astype("string").fillna("Unknown")
            if risk is not None:
                group=pd.Series([known_industry.get(s,"Unknown") for s in keys],index=lookup.index)
            industry_max=pd.Series(weight).groupby(group.reset_index(drop=True)).sum().max()
            value=lookup.F5.mean()
            if "amount" in lookup:
                amount=lookup.amount.median()
        rows.append({"signal_date":signal[i],"entry_date":execution[i],"return_date":execution[i+1],
                     "net":net,"gross":gross,"one_way_turnover":turnover,"cash":1-weight.sum(),
                     "holdings":len(keys),"blocked_hold":sum(not sell[i,k] for k in keys),
                     "median_cap":size,"max_industry_weight":industry_max,"mean_f5":value,
                     "max_stock_weight":weight.max() if len(weight) else 0.,"median_amount":amount})
        pos={s:w for s,w in zip(keys,weight*(1+r)/(1+gross)) if w>1e-12}
    return pd.DataFrame(rows).set_index("return_date")


def metrics(r):
    r=r.dropna()
    if len(r)<2:
        return {"weeks":len(r),"cagr":np.nan,"volatility":np.nan,"sharpe":np.nan,"max_drawdown":np.nan}
    nav=(1+r).cumprod()
    vol=r.std()*np.sqrt(52)
    return {"weeks":len(r),"cagr":nav.iloc[-1]**(52/len(r))-1,"volatility":vol,
            "sharpe":52*r.mean()/vol if vol>0 else np.nan,"max_drawdown":(nav/nav.cummax().clip(lower=1)-1).min()}


def excess_test(r, lag=4):
    r=r.dropna()
    n=len(r)
    if n<lag+2:
        return {"mean_weekly_excess":np.nan,"annual_excess":np.nan,"hac_p":np.nan,"ci_low":np.nan,"ci_high":np.nan}
    u=(r-r.mean()).to_numpy()
    var=(u@u+2*sum((1-k/(lag+1))*(u[k:]@u[:-k]) for k in range(1,lag+1)))/n
    se=np.sqrt(max(var,0)/n)
    return {"mean_weekly_excess":r.mean(),"annual_excess":52*r.mean(),
            "hac_p":2*norm.sf(abs(r.mean()/se)) if se else np.nan,
            "ci_low":52*(r.mean()-1.96*se),"ci_high":52*(r.mean()+1.96*se),
            "relative_cagr":np.nan}
