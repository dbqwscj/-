"""Consistently oriented PB-ROE families and quality pool construction."""
import numpy as np
import pandas as pd

from .adaptive_valuation import shrink_domains

def residual(y, columns):
    y=np.asarray(y,dtype=float)
    X=np.column_stack([np.ones(len(y)),*columns])
    coefficient=np.linalg.lstsq(X,y,rcond=None)[0]
    return y-X@coefficient


def dummies(value):
    return list(pd.get_dummies(value,drop_first=True,dtype=float).to_numpy().T)


def free_domain(y, roe, categories, fallback, min_domain, ridge=None):
    out=np.asarray(fallback).copy()
    for _, sub in categories.groupby(categories,sort=False).groups.items():
        i=np.asarray(sub,dtype=int)
        x=roe[i]
        if ridge is None:
            if len(i)>=min_domain and np.std(x)>1e-9:
                out[i]=residual(y[i],[x])
        elif len(i):
            X=np.column_stack([np.ones(len(i)),x])
            beta=np.linalg.solve(X.T@X+ridge*np.eye(2),X.T@fallback[i])
            out[i]-=X@beta
    return out


def value_factors(frame,cfg):
    x=frame.dropna(subset=["roe_q","pe_m250","industry"]).copy()
    if len(x)<cfg.min_sample:
        return x.iloc[:0]
    industry=x.industry.reset_index(drop=True)
    pe=pd.qcut(x.pe_m250.rank(method="first"),3,labels=False).reset_index(drop=True)
    sector=dummies(industry)
    pe_groups=dummies(pe)
    logcap=np.log(x.total_mv.to_numpy())
    y=np.log(x.pb.to_numpy())
    roe=x.roe_q.to_numpy()
    base=residual(y,[roe, *sector, *pe_groups])
    joint=industry.astype(str).str.cat(pe.astype(str),sep="::")
    relative={
        "F3":residual(y,[roe]),"F4":residual(y,[roe,*sector]),"F5":base,
        "F6":free_domain(y,roe,industry,base,cfg.min_domain),
        "F7":free_domain(y,roe,pe,base,cfg.min_domain),
        "F8":free_domain(y,roe,joint,base,cfg.min_domain),
        "F9":free_domain(y,(roe-roe.mean())/max(roe.std(),1e-9),joint,base,cfg.min_domain,cfg.ridge),
    }
    f10,f11,weight,count=shrink_domains(y,roe,joint,base,relative["F8"],cfg.min_domain,cfg.avp_kappa)
    relative["F10"],relative["F11"]=f10,f11
    for k in (25,100):
        custom=np.where(weight>0,count/(count+k),0)
        relative[f"F10_k{k}"]=base+custom*(relative["F8"]-base)
    style=[logcap,*sector]
    x["F1"]=1/x.pb
    x["F2"]=residual(x.F1,style)
    for name,data in relative.items():
        x[name]=-residual(data,style)
    x["resid_n"]=-x.F5
    x["domain_weight"]=weight
    x["domain_n"]=count
    x["pe_group"]=pe.to_numpy()
    assert np.array_equal(x.F5.to_numpy(),-x.resid_n.to_numpy())
    return x


def pools(x):
    # F5 is positive-oriented: large values are cheaper. Raw residual uses the opposite sign.
    low=x.F5.rank(pct=True).gt(.5)
    if low.any() and (~low).any():
        assert x.loc[low,"F5"].min()>=x.loc[~low,"F5"].max()
    known=low & x.roe_yoy.notna() & x.dv_ttm.notna() & x.dv_ttm.ge(0)
    high_g=x.roe_yoy.ge(x.loc[known,"roe_yoy"].median())
    high_d=x.dv_ttm.ge(x.loc[known,"dv_ttm"].median())
    quadrants=pd.Series(pd.NA,index=x.index,dtype="Int8")
    quadrants.loc[known]=(1+2*(~high_g.loc[known]).astype(int)+(~high_d.loc[known]).astype(int)).to_numpy()
    return low,quadrants


def orthogonal(scores):
    v=scores.F5.rank(pct=True)
    bp=scores.F1.rank(pct=True)
    size=(-scores.total_mv).rank(pct=True)
    return pd.Series(residual(v,[bp,size]),index=scores.index)
