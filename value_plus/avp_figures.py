"""Publication figures for the Adaptive Value Plus experiments."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .avp import MAIN,REVERSE,STEPS,VALS
from .valuation import dummies,residual

COL=["#254d70","#4a8078","#aa7a46","#7d6d90","#b2544f","#999999","#65798a"]
plt.rcParams.update({"pdf.fonttype":42,"savefig.facecolor":"white","axes.spines.top":False,
                     "axes.spines.right":False,"font.size":9,"axes.titleweight":"semibold",
                     "axes.prop_cycle":plt.cycler(color=COL),"axes.axisbelow":True})


def canvas(rows,cols,width=8.4,height=4.6):
    return plt.subplots(rows,cols,figsize=(width,height),layout="constrained",squeeze=False)


def save(fig,out,name):
    fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(out/f"{name}.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def heat(ax,x,scale=1,digits=1,centered=True):
    a=x.to_numpy(dtype=float)
    vmax=max(abs(np.nanmin(a)),abs(np.nanmax(a)),1e-9)
    im=ax.imshow(a,aspect="auto",cmap="RdBu" if centered else "Blues",
                 vmin=-vmax if centered else np.nanmin(a),vmax=vmax if centered else np.nanmax(a))
    ax.set_xticks(range(len(x.columns)),x.columns,rotation=25,ha="right")
    ax.set_yticks(range(len(x)),x.index)
    for i in range(len(x)):
        for j in range(len(x.columns)):
            if np.isfinite(a[i,j]):
                ax.text(j,i,f"{scale*a[i,j]:.{digits}f}",va="center",ha="center",
                        color="white" if abs(a[i,j])>.72*vmax else "#172433",fontsize=8)
    ax.figure.colorbar(im,ax=ax,shrink=.8)


def seq(ax,data,percent=False):
    t=pd.to_datetime(data.index.astype(str),format="%Y%m%d")
    for i,col in enumerate(data):
        ax.plot(t,data[col],label=col,color=COL[i%len(COL)],linewidth=1.25)
    ax.grid(axis="y",alpha=.22)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))


def export_avp(results):
    data=results/"avp"
    out=data/"figures"
    out.mkdir(exist_ok=True)
    perf=pd.read_csv(data/"performance.csv").set_index(["window","model"])
    cov=pd.read_csv(data/"coverage.csv")
    r=pd.read_csv(data/"returns.csv").set_index("return_date")
    factor=pd.read_csv(data/"factors.csv")
    groups=pd.read_csv(data/"factor_weekly.csv")
    w=pd.read_csv(data/"weights.csv").set_index("signal_date")
    styles=pd.read_csv(data/"attribution.csv",index_col="model")
    stages=perf.loc["full"]
    review=perf.loc["review"]

    fig,a=canvas(1,1,height=2.8)
    ax=a[0,0]
    ax.axis("off")
    items=[("Daily & PIT inputs","Calendar + disclosures"),("Adaptive valuation","F5 / F8 + group size"),
           ("Four-signal fusion","ICIR + correlation"),("Portfolio construction","Soft trap + risk caps"),
           ("Evaluation","Ablation + risk")]
    p=np.linspace(.105,.895,len(items))
    for i,(title,txt) in enumerate(items):
        ax.text(p[i],.57,title+"\n"+txt,ha="center",va="center",fontsize=9,
                bbox={"boxstyle":"round,pad=.65","facecolor":"#f1f5f6","edgecolor":COL[0]},
                transform=ax.transAxes)
        if i:
            ax.annotate("",xy=(p[i]-.086,.57),xytext=(p[i-1]+.086,.57),xycoords=ax.transAxes,
                        arrowprops={"arrowstyle":"->","color":COL[0]})
    save(fig,out,"01_workflow")

    fig,a=canvas(1,2,height=3.5)
    z=cov.loc[cov.return_date.isin(r.index)].set_index("signal_date")
    name={"market":"Raw valuation inputs","valuation":"Usable valuation","common":"Matched universe","low":"Low-value pool","hard":"After Q4 exclusion"}
    bars=z[list(name)].median().rename(index=name)
    ax=a[0,0]
    ax.barh(bars.index,bars.values,color=COL[:len(bars)])
    ax.invert_yaxis()
    for i,n in enumerate(bars):
        ax.text(n*1.015,i,f"{n:,.0f}  ({n/bars.iloc[0]:.0%})",va="center",fontsize=8)
    ax.set(xlim=(0,bars.iloc[0]*1.41),title="A. Median weekly universe")
    paths=z[["valuation","common","low","hard"]].div(z.market,axis=0).rename(columns=name)
    seq(a[0,1],paths,True)
    a[0,1].legend(fontsize=7,loc="lower right")
    a[0,1].set_title("B. Coverage relative to raw inputs")
    save(fig,out,"02_coverage")

    example=pd.read_csv(data/"domains_example.csv")
    example["y"]=np.log(example.pb)
    model=example.y-residual(example.y,[example.roe_q,*dummies(example.industry),*dummies(example.pe_group)])
    sample=(example.reset_index().assign(fitted=model).groupby(["industry","pe_group"]).filter(lambda x:len(x)>=30))
    industry,pe=sample.groupby(["industry","pe_group"]).size().idxmax()
    example=sample.loc[sample.industry.eq(industry)&sample.pe_group.eq(pe)].sort_values("roe_q")
    fig,a=canvas(1,2,height=3.5)
    ax=a[0,0]
    ax.scatter(example.roe_q,example.y,s=8,alpha=.25,color=COL[0])
    fit=example.y-residual(example.y,[example.roe_q])
    blended=example.fitted+example.domain_weight*(fit-example.fitted)
    for y,label in [(example.fitted,"F5"),(fit,"F8"),(blended,"F10")]:
        ax.plot(example.roe_q,y,linewidth=1.6,label=label)
    ax.legend(loc="best")
    ax.set(title=f"A. Example industry x PE group (n={len(example)})",xlabel="Quarterly ROE (%)",ylabel="Log PB")
    x=pd.read_csv(data/"shrinkage.csv").groupby("size").agg(stocks=("stocks","sum"),weight=("weight","mean"))
    ax=a[0,1]
    ax.scatter(x.index,x.weight,s=5+90*x.stocks/x.stocks.max(),alpha=.6)
    ax.set(title="B. Observed shrinkage weights",xlabel="Stocks in industry x PE subgroup",ylabel="Weight on independent fit")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,out,"03_shrinkage")

    z=pd.read_csv(results/"factor_summary.csv").query("scope=='valuation'").rename(columns={"icir_weekly":"icir","spread_annualized":"annual_spread"})
    q=factor.query("scope=='valuation' and factor in ['F10','F11']")
    full=pd.concat([z,q]).set_index("factor").loc[[f"F{i}" for i in range(1,12)]]
    fig,a=canvas(1,3,width=10.2,height=3.8)
    ax=a[0,0]
    ax.barh(full.index,full.icir,color=[COL[0]]*9+[COL[1],COL[3]])
    ax.invert_yaxis()
    ax.set(title="A. Weekly ICIR",xlabel="ICIR")
    ax=a[0,1]
    ax.scatter(full.icir,full.annual_spread,s=23)
    for key,t,i in zip(full.index,full.itertuples(),range(len(full))):
        offsets=[(5,3),(4,-8),(4,8),(4,-9),(4,5),(4,5),(4,-9),(4,5),(4,5),(4,-9),(4,5)]
        ax.annotate(key,(t.icir,t.annual_spread),xytext=offsets[i],textcoords="offset points",fontsize=7)
    ax.set(title="B. Stability vs decile spread",xlabel="ICIR",ylabel="Annualized high minus low")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax=a[0,2]
    q=groups.query("scope=='valuation'").groupby("factor")[[f"q{i}" for i in range(1,11)]].mean().loc[VALS]
    ax.plot(range(1,11),(52*q).T,marker="o",markersize=2)
    ax.legend(q.index,fontsize=7)
    ax.set(title="C. Decile returns",xlabel="Low to high score",ylabel="Annualized mean")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,out,"04_valuation")

    fig,a=canvas(2,2,height=5.1)
    z=groups.query("scope=='hard_quality'").groupby("factor")[["q1","q2","q3"]].mean()*52
    interval=factor.query("scope=='hard_quality'").set_index("factor")
    comps=[("Valuation","F5","F10"),("Profit","profit_signed","profit_quality"),
           ("Dividend","D2","D5"),("Momentum","momentum","momentum_robust")]
    for ax,(name,old,new) in zip(a.ravel(),comps):
        t=np.arange(3)
        ax.bar(t-.19,z.loc[old],.36,color=COL[0],label="Original")
        ax.bar(t+.19,z.loc[new],.36,color=COL[1],label="Alternative")
        def form(s):
            rr=interval.loc[s]
            return f"{rr.annual_spread:+.1%} [{rr.spread_low:+.1%}, {rr.spread_high:+.1%}]"
        ax.set(title=name+"  |  high minus low",xticks=t,xticklabels=["Low","Mid","High"])
        ax.text(.01,.96,form(old)+"\n"+form(new),transform=ax.transAxes,va="top",fontsize=7)
        lim=ax.get_ylim()
        ax.set_ylim(lim[0],lim[1]+.36*(lim[1]-lim[0]))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    a[0,1].legend(loc="lower right",fontsize=7)
    save(fig,out,"05_conditional")

    labels=["F10","profit_signed","D5","momentum"]
    corr=pd.read_csv(data/"factor_correlation.csv",index_col=0)
    fig,a=canvas(1,2,height=3.6)
    keep=["F5","F10","profit_signed","D2","D5","momentum"]
    heat(a[0,0],corr.loc[keep,keep],digits=2)
    a[0,0].set_title("A. Correlations of industry-relative ranks")
    ic=groups.query("scope=='quality' and factor in @labels").assign(year=lambda x:x.return_date//10000)
    heat(a[0,1],ic.pivot_table(index="year",columns="factor",values="ic").reindex(columns=labels),digits=3)
    a[0,1].set_title("B. Annual mean Rank IC")
    save(fig,out,"06_information")

    fig,a=canvas(2,2,height=5.0)
    roll=ic.pivot(index="return_date",columns="factor",values="ic").rolling(52).mean()[labels]
    for ax,name in zip(a.ravel(),labels):
        seq(ax,roll[[name]])
        ax.axhline(0,color="#87959f",lw=.75)
        ax.set_title(name)
    save(fig,out,"07_rolling_ic")

    fig,a=canvas(1,2,height=3.55)
    a[0,0].stackplot(pd.to_datetime(w.index.astype(str)),*[w[c] for c in ["valuation","profit","dividend","momentum"]],
                     labels=["Valuation","Profit","Dividend","Momentum"],colors=COL[:4],alpha=.9)
    a[0,0].legend(ncol=2,loc="lower left",fontsize=7)
    a[0,0].set(title="A. Realized adaptive factor allocations",ylim=(0,1))
    a[0,0].yaxis.set_major_formatter(PercentFormatter(1))
    grid=np.linspace(0,1,60)
    risk=(1-grid[:,None])*(1-grid[None,:])
    h=a[0,1].imshow(risk,origin="lower",extent=(0,1,0,1),cmap="YlOrBr",aspect="auto")
    fig.colorbar(h,ax=a[0,1],shrink=.8)
    a[0,1].set(title="B. Continuous trap penalty surface",xlabel="Dividend percentile",ylabel="Growth percentile")
    save(fig,out,"08_weights_trap")

    d=r[["CSI300","M0","M3","M9","AVP-Full"]]
    nav=(1+d).cumprod()
    fig,a=canvas(2,2,height=5.4)
    seq(a[0,0],nav)
    a[0,0].legend(ncol=2,fontsize=7,loc="upper left")
    a[0,0].set_title("A. Net wealth")
    seq(a[0,1],nav.div(nav.M0,axis=0).drop(columns="M0"))
    a[0,1].set_title("B. Relative to Size + BP")
    seq(a[1,0],nav/nav.cummax().clip(lower=1)-1,True)
    a[1,0].set_title("C. Drawdown")
    seq(a[1,1],np.sqrt(52)*d.rolling(52).mean()/d.rolling(52).std())
    a[1,1].set_title("D. 52-week rolling Sharpe")
    save(fig,out,"09_performance")

    fig,a=canvas(1,2,height=4)
    annual=(1+d).groupby(d.index//10000).prod()-1
    heat(a[0,0],annual,scale=100)
    a[0,0].set_title("A. Calendar-year returns (%)")
    x=stages.loc[MAIN,"cagr"]
    y=review.loc[MAIN,"cagr"]
    t=np.arange(len(x))
    a[0,1].bar(t-.18,x,.35,label="Full")
    a[0,1].bar(t+.18,y,.35,label="2023–2025")
    a[0,1].legend(fontsize=8)
    a[0,1].set(title="B. Forward ablation CAGR",xticks=t,xticklabels=x.index)
    a[0,1].tick_params(axis="x",labelrotation=25)
    a[0,1].yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,out,"10_annual_ablation")

    fig,a=canvas(1,2,height=3.8)
    changes=pd.concat([stages.loc[REVERSE,"cagr"]-stages.at["AVP-Full","cagr"],
                       review.loc[REVERSE,"cagr"]-review.at["AVP-Full","cagr"]],axis=1)
    changes.columns=["Full","2023–2025"]
    changes.plot.barh(ax=a[0,0])
    a[0,0].axvline(0,color="#87959f",lw=.8)
    a[0,0].xaxis.set_major_formatter(PercentFormatter(1))
    a[0,0].set_title("A. Removing one module: CAGR change")
    keys=["AVP-Full","IC 26 weeks","IC 104 weeks","Kappa 25","Kappa 100","Trap 0.05","Trap 0.25",
          "Vol power 0","Vol power 1","20 names","50 names","No fee","30 bp","50 bp"]
    c=pd.concat([stages.loc[keys,"cagr"],review.loc[keys,"cagr"]],axis=1)
    c.columns=["Full","2023–2025"]
    heat(a[0,1],c,100,1,False)
    a[0,1].set_title("B. Robustness CAGR (%)")
    save(fig,out,"11_sensitivity")

    fig,a=canvas(1,2,height=4)
    styles[["market","SMB","HML"]].plot.bar(ax=a[0,0],width=.68)
    a[0,0].legend(ncol=3,fontsize=7)
    a[0,0].set(xlabel="",title="A. Descriptive factor exposures")
    a[0,0].tick_params(axis="x",labelrotation=22)
    screen=stages.loc[STEPS,["cagr"]].copy()
    screen.plot.barh(ax=a[0,1],legend=False,color=COL[1])
    a[0,1].invert_yaxis()
    a[0,1].xaxis.set_major_formatter(PercentFormatter(1))
    a[0,1].set(xlabel="Common-calendar CAGR",title="B. Size + BP by screening step")
    save(fig,out,"12_attribution_screening")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    export_avp(p.parse_args().results)
