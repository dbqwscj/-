"""Quota-aware ranked selection and capped inverse-volatility allocation."""
from collections import Counter, defaultdict

import numpy as np


def capped_weights(desired,upper,industry,budgets,total):
    """Allocate proportionally, freezing names or sectors as their capacity binds."""
    w=np.zeros(len(desired))
    active=np.ones(len(w),dtype=bool)
    while active.any() and total>1e-12:
        mix=np.where(active,desired,0)
        if mix.sum()<=0:
            break
        mix/=mix.sum()
        indices=np.flatnonzero(active)
        step=min(total,np.min((upper[indices]-w[indices])/mix[indices]))
        active_groups=np.unique(industry[active])
        for g in active_groups:
            mask=industry==g
            step=min(step,(budgets[g]-w[mask].sum())/mix[mask].sum())
        step=max(step,0)
        w+=step*mix
        total-=step
        active&=(upper-w)>1e-10
        for g in active_groups:
            mask=industry==g
            if budgets[g]-w[mask].sum()<=1e-10:
                active[mask]=False
    return w


def risk_rebalance(old,order,buy,sell,n,attrs,last_industry,risk):
    stock_cap,industry_cap,power=risk
    # Carry a known category across a non-trading signal date.
    ind=attrs.industry.dropna().to_dict()
    last_industry.update({s:ind[s] for s in old if s in ind})
    locked={s:w for s,w in old.items() if not sell[s]}
    counts=Counter()
    locked_industry=defaultdict(float)
    for s,w in locked.items():
        g=last_industry.get(s,"Unknown")
        locked_industry[g]+=w
        counts[g]+=1
    chosen=[]
    quota=max(1,int(np.floor(n*industry_cap+1e-8)))
    vol=attrs.vol60.to_dict()
    slots=max(0,n-len(locked))
    for s in order:
        s=int(s)
        if len(chosen)==slots:
            break
        sector=ind.get(s)
        if (s in locked or not (buy[s] or s in old) or sector is None or
                not np.isfinite(vol.get(s,np.nan)) or vol[s]<=0):
            continue
        if counts[sector]<quota and locked_industry[sector]<industry_cap-1e-10:
            chosen.append(s)
            counts[sector]+=1
            last_industry[s]=sector
    industry=np.asarray([ind[s] for s in chosen],dtype=str)
    limits=np.asarray([stock_cap if buy[s] else min(stock_cap,old[s]) for s in chosen])
    desired=np.maximum([vol[s] for s in chosen],.005)**(-power)
    allocation=capped_weights(desired,limits,industry,
                              {g:max(industry_cap-locked_industry[g],0) for g in industry},
                              max(1-sum(locked.values()),0))
    return locked | {s:w for s,w in zip(chosen,allocation) if w>1e-12}
