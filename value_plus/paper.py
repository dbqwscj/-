"""Generate the paper's tables and figures from a completed final-study run."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .dependence import FACTORS
from .empirical import export as export_empirical
from .empirical_figures import build_extended_figures
from .final_study import BASE, LABELS, MAIN, MARKET, RESEARCH


def pct(x):
    return f"{x:.2%}".replace("%", r"\%")


def tex_row(*cells):
    return " & ".join(map(str, cells)) + r"\\"


def points(number, signed=False):
    return f"{100 * number:+.2f}" if signed else f"{100 * number:.2f}"


def iso_date(date):
    return pd.to_datetime(str(int(date)), format="%Y%m%d").date().isoformat() if pd.notna(date) else "未恢复"


def dependence_tables(results):
    f = pd.read_csv(results / "factor_correlations.csv").set_index(["window", "left", "right", "method"])
    p = pd.read_csv(results / "portfolio_correlations.csv").set_index(["window", "left", "right"])
    names = ["规模", "BP", "原始 F5", "正交估值", "盈利加速度"]
    matrix = []
    for j, (factor, name) in enumerate(zip(FACTORS, names)):
        cells = [f"{f.at[('full', earlier, factor, 'rank'), 'mean']:.4f}" for earlier in FACTORS[:j]]
        matrix.append(tex_row(name, *cells, "1.0000", *(["—"] * (len(FACTORS) - j - 1))))
    portfolios = []
    portfolio_names = ["研究模型", "Size + BP", "沪深300"]
    for i, j in combinations(range(len(MAIN)), 2):
        pair = (MAIN[i], MAIN[j])
        cells = []
        for window in ["full", "review"]:
            row = p.loc[(window, *pair)]
            cells.extend([f"{row.pearson:.4f}", f"{row.spearman:.4f}"])
        portfolios.append(tex_row(f"{portfolio_names[i]}与{portfolio_names[j]}", *cells))
    commands = {
        "FactorCorrelationRows": "\n".join(matrix),
        "PortfolioCorrelationRows": "\n".join(portfolios),
        "FactorCorrWeeks": int(f.loc[("full", "size", "F1", "rank"), "weeks"]),
        "ReviewCorrWeeks": int(p.loc[("review", RESEARCH, BASE), "weeks"]),
        "PortfolioBasePearson": f"{p.at[('full', RESEARCH, BASE), 'pearson']:.4f}",
        "PortfolioIndexPearson": f"{p.at[('full', RESEARCH, MARKET), 'pearson']:.4f}",
        "ReviewBasePearson": f"{p.at[('review', RESEARCH, BASE), 'pearson']:.4f}",
        "ReviewBaseSpearman": f"{p.at[('review', RESEARCH, BASE), 'spearman']:.4f}",
        "FfiveBPIQR": "--".join(f"{f.at[('full', 'F1', 'F5', 'rank'), stat]:.3f}" for stat in ["q25", "q75"]),
        "OrthBPIQR": "--".join(f"{f.at[('full', 'F1', 'orth', 'rank'), stat]:.3f}" for stat in ["q25", "q75"]),
    }
    for command, left, right in [
        ("FfiveSizeCorr", "size", "F5"), ("FfiveBPCorr", "F1", "F5"),
        ("OrthSizeCorr", "size", "orth"), ("OrthBPCorr", "F1", "orth"),
        ("EarningsSizeCorr", "size", "profit_assets"), ("EarningsBPCorr", "F1", "profit_assets"),
        ("EarningsOrthCorr", "orth", "profit_assets"),
    ]:
        commands[command] = f"{f.at[('full', left, right, 'rank'), 'mean']:.4f}"
    return commands


def extension_tables(results, factors, stress, comparison):
    years = pd.read_csv(results / "empirical_years.csv", index_col="year")
    states = pd.read_csv(results / "empirical_states.csv", index_col="state")
    drawdowns = pd.read_csv(results / "empirical_drawdowns.csv").set_index(["window", "model"])
    costs = pd.read_csv(results / "empirical_costs.csv", index_col="model")
    rolling = pd.read_csv(results / "empirical_rolling.csv", index_col="return_date").vs_baseline
    intervals = pd.read_csv(results / "empirical_state_intervals.csv", index_col="state")
    fee_grid = pd.read_csv(results / "empirical_fee_curve.csv").set_index(["window", "fee_bps"])
    increments = pd.read_csv(results / "empirical_incremental_tests.csv").set_index(["window", "study"])
    up, down = intervals.loc["up"], intervals.loc["nonpositive"]
    labels = {"development": "2017--2019年", "validation": "2020--2022年", "review": "2023--2025年"}
    phases = []
    for window, label in labels.items():
        f = factors.loc[window]
        phases.append(tex_row(label, int(f.at["F5", "weeks"]), f"{f.at['F5', 'ic_mean']:.4f}",
                              f"{f.at['orth', 'ic_mean']:.4f}", f"{f.at['profit_assets', 'ic_mean']:.4f}",
                              points(f.at["profit_assets", "spread"] * 100)))
    year_lines = [tex_row(year, int(row.weeks), pct(row.research), pct(row.baseline), pct(row["index"]),
                          points(row.gap_baseline, signed=True), points(row.cagr_gap_excluding_year, signed=True))
                  for year, row in years.iterrows()]
    state_lines = []
    for state, name in [("up", "沪深300上涨周"), ("nonpositive", "沪深300非上涨周")]:
        r = states.loc[state]
        state_lines.append(tex_row(name, int(r.weeks), pct(r.research_mean), pct(r.baseline_mean),
                                   pct(r.index_mean), points(r.mean_active, signed=True), pct(r.active_win_rate)))
    dd_lines = []
    for window, label in [("full", "全期"), ("review", "后段")]:
        for model, name in zip(MAIN, LABELS):
            r = drawdowns.loc[(window, model)]
            elapsed = f"{r.weeks_to_recover:.0f}" if pd.notna(r.weeks_to_recover) else "—"
            dd_lines.append(tex_row(label, name, pct(r.drawdown), iso_date(r.peak_date),
                                    iso_date(r.trough_date), iso_date(r.recovery_date), elapsed))
    positive = years.log_relative.nlargest(2)
    late = comparison.loc["review", "M3 diagnostic"]
    steps = {"Size+BP+F5": "在基准上加入 F5", "M3 diagnostic": "将 F5 换为正交估值",
             RESEARCH: "在 M3 上加入盈利"}
    increment_lines = []
    for period, label in [("full", "全期"), ("review", "后段")]:
        for model, step in steps.items():
            r = increments.loc[(period, model)]
            ci = f"[{pct(r.ci_low)}, {pct(r.ci_high)}]"
            increment_lines.append(tex_row(label, step, points(r.cagr_gap, signed=True),
                                           pct(r.annual_excess), ci, f"{r.hac_p:.3f}"))
    return {
        "IncrementRows": "\n".join(increment_lines),
        "EarningsFullHAC": f"{increments.at[('full', RESEARCH), 'hac_p']:.3f}",
        "EarningsLateHAC": f"{increments.at[('review', RESEARCH), 'hac_p']:.3f}",
        "EarningsLateCI": f"[{pct(increments.at[('review', RESEARCH), 'ci_low'])}, {pct(increments.at[('review', RESEARCH), 'ci_high'])}]",
        "FactorPhaseRows": "\n".join(phases),
        "CalendarRows": "\n".join(year_lines),
        "MarketStateRows": "\n".join(state_lines),
        "DrawdownRows": "\n".join(dd_lines),
        "AnnualBeatBase": int(years.gap_baseline.gt(0).sum()),
        "AnnualBeatIndex": int(years.gap_index.gt(0).sum()),
        "YearCount": len(years),
        "TopContribution": pct(positive.sum() / years.log_relative.sum()),
        "OmittedMinGain": points(years.cagr_gap_excluding_year.min()),
        "OmittedMinYear": years.cagr_gap_excluding_year.idxmin(),
        "RollingCount": len(rolling),
        "RollingPositive": pct(rolling.gt(0).mean()),
        "RollingLow": pct(rolling.min()),
        "RollingHigh": pct(rolling.max()),
        "RollingLast": pct(rolling.iloc[-1]),
        "UpActive": points(states.at["up", "mean_active"], signed=True),
        "DownActive": points(states.at["nonpositive", "mean_active"], signed=True),
        "UpStateInterval": f"[{points(up.ci_low, signed=True)}, {points(up.ci_high, signed=True)}]",
        "DownStateInterval": f"[{points(down.ci_low, signed=True)}, {points(down.ci_high, signed=True)}]",
        "FeeHundredFull": points(fee_grid.at[("full", 100), "gap_baseline"]),
        "FeeHundredReview": points(fee_grid.at[("review", 100), "gap_baseline"]),
        "GrossResearch": pct(costs.at[RESEARCH, "gross_cagr"]),
        "GrossBase": pct(costs.at[BASE, "gross_cagr"]),
        "AverageWinResearch": pct(costs.at[RESEARCH, "positive_mean"]),
        "AverageWinBase": pct(costs.at[BASE, "positive_mean"]),
        "AverageLossResearch": pct(-costs.at[RESEARCH, "negative_mean"]),
        "AverageLossBase": pct(-costs.at[BASE, "negative_mean"]),
        "CostResearch": points(costs.at[RESEARCH, "annual_arithmetic_cost"]),
        "CostBase": points(costs.at[BASE, "annual_arithmetic_cost"]),
        "LateMThree": pct(late.cagr),
        "LateEarningsGain": points(comparison.at[("review", RESEARCH), "cagr"] - late.cagr),
        "ReviewFeeFiftyGap": points(stress.at[("review", "fee50", RESEARCH), "gap_baseline"]),
        "ReviewLagGap": points(stress.at[("review", "lag1", RESEARCH), "gap_baseline"]),
        "ReviewLagCagr": pct(stress.at[("review", "lag1", RESEARCH), "cagr"]),
        "ReviewBiweeklyGap": points(stress.at[("review", "biweekly", RESEARCH), "gap_baseline"]),
    }


def build_tables(results, paper):
    performance = pd.read_csv(results / "performance.csv").set_index(["window", "model"])
    comparison = pd.read_csv(results / "candidate_comparison.csv").set_index(["window", "model"])
    active = pd.read_csv(results / "active_tests.csv").set_index(["window", "compare"])
    stress = pd.read_csv(results / "stress.csv").set_index(["window", "scenario", "model"])
    coverage = pd.read_csv(results / "coverage.csv")
    execution = pd.read_csv(results / "weekly_execution.csv", usecols=["model", "signal_date", "return_date"])
    factors = pd.read_csv(results / "factor_summary.csv").set_index(["window", "factor"])
    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    winner = json.loads((results / "selection.json").read_text(encoding="utf-8"))["validation_winner"]
    start = int(meta["standard"]["first_return"].replace("-", ""))
    end = int(meta["standard"]["last_return"].replace("-", ""))
    observed_signals = execution.loc[execution.model.eq(RESEARCH) & execution.return_date.between(start, end),
                                     "signal_date"]
    commands = {"FullWeeks": meta["weeks"], "FirstEntry": meta["standard"]["first_entry"],
                "SixFactorCagr": pct(comparison.at[("full", "6F industry equal"), "cagr"]),
                "PreOrthCagr": pct(comparison.at[("full", "Size+BP+F5"), "cagr"]),
                "MThreeCagr": pct(comparison.at[("full", "M3 diagnostic"), "cagr"]),
                "EarningsGain": f"{100 * (comparison.at[('full', RESEARCH), 'cagr'] - comparison.at[('full', 'M3 diagnostic'), 'cagr']):.2f}",
                "WinnerReviewGap": f"{comparison.at[('review', winner[0]), 'gap_baseline'] * 100:.2f}" if winner else "—",
                "ReviewFeeCagr": pct(stress.at[("review", "fee30", RESEARCH), "cagr"]),
                "ReviewFeeGap": f"{stress.at[('review', 'fee30', RESEARCH), 'gap_baseline'] * 100:.2f}",
                "MedianEligible": f"{coverage.loc[coverage.signal_date.isin(observed_signals), 'common'].median():.0f}"}
    for prefix, window in [("Full", "full"), ("Validation", "validation"), ("Review", "review")]:
        s = performance.loc[window]
        c = comparison.loc[window]
        commands.update({
            prefix + "Research": pct(s.at[RESEARCH, "cagr"]),
            prefix + "Base": pct(s.at[BASE, "cagr"]),
            prefix + "Index": pct(s.at[MARKET, "cagr"]),
            prefix + "GapBase": f"{c.at[RESEARCH, 'gap_baseline'] * 100:.2f}",
            prefix + "GapIndex": f"{c.at[RESEARCH, 'gap_index'] * 100:.2f}",
            prefix + "DD": pct(s.at[RESEARCH, "drawdown"]),
            prefix + "BaseDD": pct(s.at[BASE, "drawdown"]),
            prefix + "Vol": pct(s.at[RESEARCH, "volatility"]),
            prefix + "BaseVol": pct(s.at[BASE, "volatility"]),
            prefix + "P": f"{active.at[(window, BASE), 'hac_p']:.3f}",
            prefix + "Turnover": pct(c.at[RESEARCH, "turnover"]),
            prefix + "BaseTurnover": pct(c.at[BASE, "turnover"]),
        })
    phases = {"full": "全期", "validation": "2020--2022年", "review": "2023--2025年"}
    steps = {
        BASE: "Size + BP 基准",
        "6F industry equal": "行业内六因子等权代理",
        "Size+BP+F5": "规模、BP 与原始 F5 等权",
        "M3 diagnostic": "M3 正交估值",
        "M3 15% asset profit": r"M3 + 15\% 资产标准化盈利",
        RESEARCH: r"M3 + 25\% 资产标准化盈利",
        "Value+earnings momentum": "价值、盈利与动量组合",
    }
    commands["StepRows"] = "\n".join(
        tex_row(label, *(pct(comparison.at[(period, name), "cagr"]) for period in phases))
        for name, label in steps.items())
    test_lines = []
    for period, phase in phases.items():
        for model, label in [(BASE, LABELS[1]), (MARKET, LABELS[2])]:
            r = active.loc[(period, model)]
            test_lines.append(tex_row(phase, label, pct(r.mean_weekly_excess), pct(r.annual_excess),
                                      pct(r.relative_cagr), f"[{pct(r.bootstrap_low)}, {pct(r.bootstrap_high)}]",
                                      f"{r.hac_p:.3f}"))
    commands["ActiveRows"] = "\n".join(test_lines)
    factor_lines = []
    for key, label in {"F5": "分域估值残差 F5", "orth": "正交估值残差",
                       "profit_assets": "资产标准化盈利"}.items():
        r = factors.loc[("full", key)]
        factor_lines.append(tex_row(label, int(r.weeks), f"{r.ic_mean:.4f}", f"{r.ic_std:.4f}",
                                    pct(r.ic_positive), pct(r.spread)))
    commands["FactorRows"] = "\n".join(factor_lines)
    commands["FfiveIC"] = f"{factors.at[('full', 'F5'), 'ic_mean']:.4f}"
    commands["OrthIC"] = f"{factors.at[('full', 'orth'), 'ic_mean']:.4f}"
    commands["EarningsIC"] = f"{factors.at[('full', 'profit_assets'), 'ic_mean']:.4f}"
    commands["EarningsSpread"] = pct(factors.at[("full", "profit_assets"), "spread"])
    scenarios = {"standard": "默认（30只、10基点）", "fee30": "30基点",
                 "fee50": "50基点", "top20": "20只", "top50": "50只",
                 "lag1": "信号滞后一周", "biweekly": "双周调仓"}
    stress_lines = []
    for scenario, label in scenarios.items():
        values = []
        for window in ["full", "review"]:
            r = stress.loc[(window, scenario, RESEARCH)]
            values.extend([pct(r.cagr), f"{r.gap_baseline * 100:+.2f}"])
        stress_lines.append(tex_row(label, *values))
    commands["StressRows"] = "\n".join(stress_lines)
    commands.update(extension_tables(results, factors, stress, comparison))
    commands.update(dependence_tables(results))
    (paper / "empirical.tex").write_text("\n".join(r"\newcommand{\%s}{%s}" % item
                                                  for item in commands.items()) + "\n", encoding="utf-8")
    copyfile(results / "performance.tex", paper / "performance.tex")


def set_plot_style():
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    names = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    cjk = next((name for name in names if name in available), None)
    if not cjk:
        raise RuntimeError("Install Microsoft YaHei, SimHei, or Noto Sans CJK SC to render Chinese plots.")
    plt.rcParams.update({"font.family": cjk, "font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#798391", "pdf.fonttype": 42})


def build_figures(results, paper):
    set_plot_style()
    folder = paper / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    weekly = pd.read_csv(results / "weekly_returns.csv", index_col="return_date")[MAIN]
    calendar = pd.to_datetime(weekly.index.astype(str), format="%Y%m%d")
    meta = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    index = pd.DatetimeIndex([pd.Timestamp(meta["standard"]["first_entry"])]).append(calendar)
    nav = pd.concat([pd.DataFrame([np.ones(len(MAIN))], columns=MAIN), (1 + weekly).cumprod()], ignore_index=True)
    drawdown = nav / nav.cummax() - 1
    palette = ["#1b497b", "#ac5c25", "#67747e"]
    styles = ["-", "--", "-."]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 4.8), sharex=True,
                                     height_ratios=[3, 2], layout="constrained")
    for name, label, color, style in zip(MAIN, LABELS, palette, styles):
        top.plot(index, nav[name], color=color, ls=style, lw=1.5, label=label)
        bottom.plot(index, drawdown[name], color=color, ls=style, lw=1.15)
    top.set_ylabel("累计净值")
    top.legend(ncol=3, loc="upper left", frameon=False)
    bottom.set_ylabel("回撤")
    bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bottom.xaxis.set_major_locator(mdates.YearLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for axis in [top, bottom]:
        axis.grid(axis="y", color="#dce1e6", linewidth=.7)
        axis.set_axisbelow(True)
        axis.margins(x=.01)
    fig.savefig(folder / "three_portfolios.pdf")
    plt.close(fig)
    annual = pd.read_csv(results / "annual_returns.csv", index_col="year")[MAIN]
    fig, ax = plt.subplots(figsize=(8.4, 3.0), layout="constrained")
    for i, (name, label, color) in enumerate(zip(MAIN, LABELS, palette)):
        ax.bar(np.arange(len(annual)) + (i - 1) * .23, annual[name], width=.22, color=color, label=label)
    ax.set_xticks(np.arange(len(annual)), annual.index)
    ax.axhline(0, color="#798391", linewidth=.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("累计收益率")
    ax.grid(axis="y", color="#dce1e6", linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="upper left", frameon=False)
    fig.savefig(folder / "calendar_years.pdf")
    plt.close(fig)

    rolling = pd.read_csv(results / "empirical_rolling.csv", index_col="return_date")
    dates = pd.to_datetime(rolling.index.astype(str), format="%Y%m%d")
    active = rolling.vs_baseline.to_numpy()
    fig, ax = plt.subplots(figsize=(8.4, 2.65), layout="constrained")
    ax.plot(dates, active, color=palette[0], linewidth=1.6)
    ax.fill_between(dates, 0, active, where=active >= 0, color=palette[0], alpha=.13, interpolate=True)
    ax.fill_between(dates, 0, active, where=active < 0, color=palette[1], alpha=.19, interpolate=True)
    ax.axhline(0, color="#798391", linewidth=.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("相对累计收益")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce1e6", linewidth=.7)
    ax.set_xlim(dates.min(), dates.max())
    fig.savefig(folder / "rolling_relative.pdf")
    plt.close(fig)
    build_extended_figures(results, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--paper", type=Path, required=True)
    args = parser.parse_args()
    export_empirical(args.results, RESEARCH, BASE, MARKET)
    build_tables(args.results, args.paper)
    build_figures(args.results, args.paper)


if __name__ == "__main__":
    main()
