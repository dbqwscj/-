"""Generate the figures and tables used by the course-paper workflow."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

plt.rcParams["pdf.fonttype"]=42


def _save(ax, folder, stem):
    ax.figure.tight_layout()
    ax.figure.savefig(folder/f"{stem}.pdf",bbox_inches="tight")
    ax.figure.savefig(folder/f"{stem}.png",dpi=160,bbox_inches="tight")
    plt.close(ax.figure)


def _series(frame, ax=None):
    data=frame.copy()
    data.index=pd.to_datetime(data.index.astype(str),format="%Y%m%d")
    return data.plot(ax=ax,figsize=(8,3.5),linewidth=1.05)


def export_figures(stage, common, ic, coverage, cfg, selected):
    folder=stage/"figures"
    folder.mkdir()
    panels={
        "models_three_way":["CSI300","common_M0","common_M3"],
        "rolling_three_way":["CSI300","common_M0","common_R8"],
        "validation_selection":["CSI300","common_M0",selected],
        "core_model_comparison":["common_M0","common_M1","common_M2","common_M3","CSI300"],
        "static_ablation":[f"common_R{i}" for i in range(9)],
    }
    for name,cols in panels.items():
        sample=common[list(dict.fromkeys(cols))]
        nav=(1+sample).cumprod().rename(columns=lambda x:x.replace("common_",""))
        ax=_series(nav)
        ax.set(xlabel="",ylabel="Net asset value")
        ax.grid(alpha=.22)
        _save(ax,folder,name)
        if name=="models_three_way":
            dd=nav/nav.cummax().clip(lower=1)-1
            ax=_series(dd)
            ax.set(xlabel="",ylabel="Drawdown")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            _save(ax,folder,"models_drawdown")
            post=sample.loc[sample.index>=cfg.review]
            if len(post):
                ax=_series((1+post).cumprod().rename(columns=lambda x:x.replace("common_","")))
                ax.set(xlabel="",ylabel="Net asset value")
                _save(ax,folder,"models_review")
    if "CSI500" in common and "common_M9" in common:
        pre=common.loc[common.index<cfg.publication,["common_M9","CSI500"]]
        if len(pre):
            nav=(1+pre).cumprod().rename(columns={"common_M9":"M9"})
            nav["M9 / CSI500"]=nav.M9/nav.CSI500
            ax=_series(nav)
            ax.set(xlabel="",ylabel="Net asset value")
            _save(ax,folder,"report_csi500_overlap")
    for scope,size in [("valuation",10),("conditional",3)]:
        d=ic.loc[ic.scope.eq(scope)]
        if d.empty:
            continue
        q=[f"q{i}" for i in range(1,size+1)]
        grouped=52*d.groupby("factor")[q].mean()
        if scope=="valuation":
            ax=grouped.T.plot(marker="o",figsize=(8,3.6))
        else:
            ax=grouped.plot.bar(rot=0,figsize=(8,3.6))
        ax.set(xlabel="",ylabel="Annualized mean return")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        _save(ax,folder,f"{scope}_groups")
        values=d.pivot(index="return_date",columns="factor",values="ic")
        ax=_series(values.cumsum())
        ax.set(xlabel="",ylabel="Cumulative Rank IC")
        _save(ax,folder,f"{scope}_cum_ic")
        if len(values)>=52:
            rolling=values.rolling(52,min_periods=52)
            fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True)
            _series(rolling.mean(),axes[0])
            _series(rolling.mean()/rolling.std(),axes[1])
            axes[0].set(ylabel="52-week IC",xlabel="")
            axes[1].set(ylabel="52-week ICIR",xlabel="")
            if axes[1].legend_:
                axes[1].legend_.remove()
            _save(axes[1],folder,f"{scope}_rolling")
    cov=coverage.set_index("signal_date")[["market_n","value_n","common_n","quality_complete_n"]]
    ax=_series(cov)
    ax.set(xlabel="",ylabel="Number of stocks")
    _save(ax,folder,"factor_coverage")
    corr=pd.read_csv(stage/"score_correlation.csv",index_col=0)
    fig,ax=plt.subplots(figsize=(7.5,5.6))
    hit=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=30,ha="right")
    ax.set_yticks(range(len(corr.index)),corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(hit,ax=ax,shrink=.82)
    _save(ax,folder,"score_correlation")
    returns=pd.read_csv(stage/"weekly_returns.csv",index_col="return_date")
    quad=returns.filter(regex="^quad_Q").dropna()
    if len(quad):
        ax=_series((1+quad).cumprod().rename(columns=lambda x:x.replace("quad_","")))
        ax.set(xlabel="",ylabel="Net asset value")
        _save(ax,folder,"quadrant_comparison")
    sens=pd.read_csv(stage/"sensitivity.csv")
    st=sens.loc[sens.period.eq("review")&sens.scenario.isin(["baseline","two_weeks","four_weeks"])]
    if len(st):
        ax=(st.pivot(index="model",columns="gap",values="cagr").rename(index=lambda x:x.replace("common_",""))
            .plot.bar(figsize=(8,3.5),rot=0))
        ax.set(xlabel="",ylabel="Review CAGR")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        _save(ax,folder,"rebalance_sensitivity")


def tex_num(x, percent=False):
    if np.isnan(x):
        return "--"
    return f"{100*x:.2f}\\%" if percent else f"{x:.3f}"


def tex_row(items):
    return " & ".join(str(x).replace("_",r"\_") for x in items)+r" \\"


def latex_tables(stage, metrics, active, ic):
    diagnostics=(ic.groupby(["scope","factor"]).agg(weeks=("ic","size"),ic=("ic","mean"),
                   ic_std=("ic","std"),positive=("ic",lambda x:x.dropna().gt(0).mean()),spread=("spread","mean"))
                   .reset_index())
    diagnostics["icir_weekly"]=diagnostics.ic/diagnostics.ic_std
    diagnostics["spread_annualized"]=52*diagnostics.pop("spread")
    diagnostics.to_csv(stage/"factor_summary.csv",index=False)
    year=ic.assign(year=ic.return_date//10000).groupby(["year","scope","factor"])[["ic","spread"]].mean()
    year["spread"]*=52
    year.to_csv(stage/"factor_yearly.csv")
    macros={}
    for scope,label in [("valuation","VTValueRows"),("conditional","VTConditionalRows")]:
        sub=diagnostics.loc[diagnostics.scope.eq(scope)]
        macros[label]=[tex_row([a.factor,a.weeks,tex_num(a.ic),tex_num(a.icir_weekly),tex_num(a.spread_annualized,True)])
                       for a in sub.itertuples()]
    for window,label in [("full","VTModelRows"),("review","VTReviewRows"),("before_report","VTOverlapRows")]:
        sub=metrics.loc[metrics.window.eq(window)&metrics.suite.eq("common")]
        if window=="before_report":
            sub=sub.loc[sub.model.isin(["common_M9","CSI500"])]
        elif window=="full":
            sub=sub.loc[sub.model.str.match(r"common_M[0-9]$|CSI300$|CSI500$")]
        macros[label]=[tex_row([a.model.replace("common_",""),a.weeks,tex_num(a.cagr,True),
                      tex_num(a.volatility,True),tex_num(a.sharpe),tex_num(a.max_drawdown,True)]) for a in sub.itertuples()]
    sub=active.loc[active.suite.eq("common")&active.model.isin(["common_M2","common_M3","common_M9"])&
                   active.comparator.isin(["common_M0","CSI500"])]
    macros["VTExcessRows"]=[tex_row([a.window,a.model.replace("common_",""),a.comparator.replace("common_",""),
                          tex_num(a.annual_excess,True),tex_num(a.hac_p),tex_num(a.holm_p)]) for a in sub.itertuples()]
    (stage/"paper_tables.tex").write_text(
        "\n".join("\\newcommand{\\"+name+"}{%\n"+"\n".join(rows)+"\n}" for name,rows in macros.items())+"\n",
        encoding="utf-8-sig")
