"""Shared scoring, diagnostics, quotation-aligned returns and model universes."""
import numpy as np
import pandas as pd

from .valuation import orthogonal, pools, residual, value_factors

F=[f"F{i}" for i in range(1,10)]
M=[f"M{i}" for i in range(10)]
R=[f"R{i}" for i in range(9)]
PLUS=["F5","profit_signed","div_expected","momentum"]
NATURAL=["M0","M1","M2","M3","M4","M5","M6","M7","M8","M9","M9_classic"]
CORE=["F1","F5","profit_assets","profit_signed","div_expected","momentum","total_mv"]


def ranks(frame, columns):
    return frame[columns].rank(pct=True)


def order(score):
    return score.sort_values(ascending=False,kind="stable").index.to_numpy(dtype=np.int32)


def ic_rows(scores, returns, buckets):
    clean=scores.join(returns.rename("__return")).dropna()
    if len(clean)<buckets*3:
        return []
    target=clean.pop("__return")
    corr=clean.rank().corrwith(target.rank())
    groups=np.ceil(clean.rank(method="first",pct=True)*buckets).astype(int)
    out=[]
    for factor in scores:
        avg=target.groupby(groups[factor]).mean().reindex(range(1,buckets+1))
        row={"factor":factor,"ic":corr[factor],"n":len(target),"spread":avg.iloc[-1]-avg.iloc[0]}
        row.update({f"q{i}":avg.at[i] for i in avg.index})
        out.append(row)
    return out


def score_models(common):
    p=ranks(common,CORE)
    p["size"]=(-common.total_mv).rank(pct=True)
    p["orth"]=orthogonal(common).rank(pct=True)
    base=p[["size","F1"]].mean(axis=1)
    orth=p[["size","F1","orth"]].mean(axis=1)
    return {"M0":base,"M1":p[["size","F5"]].mean(axis=1),"M2":p[["size","F1","F5"]].mean(axis=1),
            "M3":orth,"M4":.75*orth+.25*p.profit_assets,"M5":.75*orth+.25*p.div_expected,
            "M6":.75*orth+.25*p.momentum,"M7":.75*orth+.25*p[["profit_assets","div_expected"]].mean(axis=1),
            "M8":.75*orth+.25*p[["profit_assets","div_expected","momentum"]].mean(axis=1)}


def score_r(common, trap, weights):
    p=ranks(common,CORE+["profit_classic_clip"])
    p["profit_classic_clip"]=p.profit_classic_clip.fillna(.5)
    p["size"]=(-common.total_mv).rank(pct=True)
    backbone=["size","F1","F5"]
    extra=["profit_signed","momentum"]
    anchor=.5*p[["size","F1"]].mean(axis=1)+.5*p[["F5",*extra]].mean(axis=1)
    rel=common.groupby("industry")[["F5",*extra]].rank(pct=True).mean(axis=1)
    return {"R0":p[backbone].mean(axis=1),
            "R1":p[backbone+["profit_classic_clip"]].mean(axis=1),
            "R2":p[backbone+["profit_signed"]].mean(axis=1),
            "R3":p[backbone+extra].mean(axis=1),"R4":anchor,
            "R5":anchor.drop(index=anchor.index.intersection(trap)),"R6":anchor,
            "R7":.5*p[["size","F1"]].mean(axis=1)+.5*rel,
            "R8":(p[backbone].sum(axis=1)+p[extra]@weights)/(3+weights.sum())}


def adaptive(history, t):
    keys=["profit_signed","momentum"]
    known=[row for row in history if row["return_date"]<t][-52:]
    if len(known)<52:
        return pd.Series(0.,index=keys)
    history=pd.DataFrame(known)[keys]
    score=np.sqrt(history.count())*history.mean()/history.std()
    return ((score-1)/2).clip(0,1).replace([np.inf,-np.inf],np.nan).fillna(0)


def plus_score(x, classic=False, neutral=True):
    names=["F5","profit_classic" if classic else "profit_signed",
           "div_classic" if classic else "div_expected","momentum"]
    c=x.dropna(subset=names)
    if neutral:
        return c.groupby("industry")[names].rank(pct=True).mean(axis=1)
    return c[names].rank(pct=True).mean(axis=1)


def scenarios(panel, signal, execution, marks, quoted, cfg, avp=None):
    keys=[*("common_"+s for s in M+R),*("natural_"+s for s in NATURAL),*("quad_Q"+str(i) for i in range(1,5))]
    orders={k:[] for k in keys}
    stats=[]
    style=[]
    shapes=[]
    correlations=[]
    attributes=[]
    history=[]
    diagnostics=[]
    all_groups={t:g.set_index("symbol").sort_index() for t,g in panel.groupby("trade_date")}
    for i,t in enumerate(signal):
        if i+1>=len(signal):
            break
        day=all_groups[t]
        raw=day.loc[day.pb.gt(0)&day.adj_close.gt(0)&day.total_mv.gt(0)].copy()
        x=value_factors(raw,cfg)
        va=np.divide(marks[i+1],marks[i],out=np.full(marks.shape[1],np.nan),
                     where=quoted[i]&quoted[i+1]&np.isfinite(marks[i])&(marks[i]>0))-1
        future=pd.Series(va,index=np.arange(len(va)))
        row={"signal_date":t,"return_date":execution[i+1],"market_n":len(day),
             "clean_valuation_inputs":len(raw),"value_n":len(x)}
        selection={}
        quad=None
        selection["natural_M0"]=order(((-raw.total_mv).rank(pct=True)+(1/raw.pb).rank(pct=True))/2)
        if len(x)>=cfg.min_sample:
            low,quad=pools(x)
            good=x.loc[quad.notna()&quad.ne(4)]
            trap=quad.index[quad.eq(4).fillna(False)]
            complete=good.dropna(subset=PLUS)
            row.update({"low_n":int(low.sum()),"quality_n":len(good),"quality_complete_n":len(complete),
                        "unknown_quadrant_n":int((low&quad.isna()).sum()),
                        "div_zero_n":int(x.dv_ttm.eq(0).sum()),
                        "ttm_negative_base_n":int(x.ttm_previous.lt(0).sum()),
                        "ttm_near_zero_n":int(x.ttm_previous.abs().lt(1).sum()),
                        "dividend_cap_n":int(x.div_expected.eq(.30).sum())})
            for q in range(1,5):
                selected=x.loc[quad.eq(q).fillna(False)]
                row[f"Q{q}_n"]=len(selected)
                selection[f"quad_Q{q}"]=order(plus_score(selected))
            selection["natural_M9"]=order(plus_score(good))
            selection["natural_M9_classic"]=order(plus_score(good,classic=True))
            common=x.dropna(subset=CORE)
            row["common_n"]=len(common)
            row["rank_corr_clip"]=x.profit_classic.corr(x.profit_classic_clip,method="spearman")
            row["classic_unique_n"]=x.profit_classic.nunique()
            row["classic_clipped_unique_n"]=x.profit_classic_clip.nunique()
            row["classic_clip_endpoint_fraction"]=x.profit_classic_clip.dropna().abs().eq(2).mean()
            diag_common=x.dropna(subset=F)
            ds={"valuation":ic_rows(diag_common[F],future,10),
                "conditional":ic_rows(complete[PLUS],future,3)}
            for scope,vs in ds.items():
                diagnostics.extend({"scope":scope,"signal_date":t,"return_date":execution[i+1],**v} for v in vs)

            for j,extra in zip(range(1,9),[[],[],[],["profit_assets"],["div_expected"],["momentum"],
                                          ["profit_assets","div_expected"],["profit_assets","div_expected","momentum"]]):
                a=x.dropna(subset=extra)
                if len(a)>=cfg.n:
                    selection[f"natural_M{j}"]=order(score_models(a)[f"M{j}"])
            if len(common)>=cfg.min_sample:
                weights=adaptive(history,int(t))
                current=ranks(common,CORE)
                cross=current.join(future.rename("r")).dropna()
                pair=current.assign(orth=orthogonal(common))
                corr_frame=pair.corr(method="spearman").rename_axis(index="a",columns="b").stack().rename("corr").reset_index()
                correlations.append(corr_frame.assign(signal_date=t))
                rr=cross.rank(pct=True)
                size_control=(-common.total_mv.reindex(rr.index)).rank(pct=True)
                controls=[rr.F1,size_control]
                partial=float(np.corrcoef(residual(rr.F5,controls),residual(rr.r,controls))[0,1])
                stats.append({"signal_date":t,"return_date":execution[i+1],
                              "partial_rank_ic":partial,"bp_value":current.F1.corr(current.F5),
                              "bp_orth":pair.F1.corr(pair.orth,method="spearman"),
                              "growth_weight":weights.profit_signed,"momentum_weight":weights.momentum})
                hist={"return_date":execution[i+1]}
                for a in ("profit_signed","momentum"):
                    hist[a]=cross[a].corr(cross.r,method="spearman")
                history.append(hist)
                inside=good.loc[good.index.intersection(common.index)]
                main=order(plus_score(inside))
                scores=score_models(common)
                rs=score_r(common,trap,weights)
                if len(main)>=cfg.n:
                    selection.update({"common_"+k:order(s) for k,s in (scores|rs).items()})
                    selection["common_M9"]=main
                gammas={}
                for label,p,flip in [("SMB",cross.total_mv,True),("HML",cross.F1,False)]:
                    p=1-p if flip else p
                    gammas[label]=cross.loc[p>=.7,"r"].mean()-cross.loc[p<=.3,"r"].mean()
                style.append({"return_date":execution[i+1],**gammas})
        if avp is not None:
            avp.observe(raw,x,quad,future,t,execution[i+1])
        attributes.append(raw[["total_mv","industry","vol60","amount"]].assign(F5=x.get("F5",pd.Series(dtype=float))))
        for k in orders:
            orders[k].append(selection.get(k,np.empty(0,dtype=np.int32)))
        shapes.append(row)
    return orders,pd.DataFrame(diagnostics),pd.DataFrame(shapes),pd.DataFrame(stats),correlations,pd.DataFrame(style),attributes
