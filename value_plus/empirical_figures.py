"""Paper figures built from the saved factor and portfolio diagnostics."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FACTOR_LABELS = {"F5": "分域估值 F5", "orth": "正交估值", "profit_assets": "资产标准化盈利"}
FACTOR_COLORS = ("#ac5c25", "#1b497b", "#397a71")
FACTOR_MARKERS = ("o", "s", "^")
POSITIVE, NEGATIVE, GRID = "#1b497b", "#ac5c25", "#dce1e6"


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=.7)
    ax.set_axisbelow(True)


def save(fig, output):
    fig.savefig(output)
    plt.close(fig)


def orthogonalization_plot(results, output):
    weekly = pd.read_csv(results / "factor_correlations_weekly.csv")
    weekly = weekly.loc[weekly.method.eq("rank") & weekly.right.isin(["F5", "orth"])]
    weekly["date"] = pd.to_datetime(weekly.return_date.astype(str), format="%Y%m%d")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.4, 3.65), layout="constrained")
    for ax, (factor, title) in zip(axes, [("F1", "与 BP 的相关"), ("size", "与规模的相关")]):
        panel = weekly.loc[weekly.left.eq(factor)].pivot(index="date", columns="right", values="corr")
        for name, tone in zip(["F5", "orth"], FACTOR_COLORS):
            ax.plot(panel.index, panel[name], color=tone, linewidth=.7, alpha=.2)
            smooth = panel[name].rolling(26, min_periods=26).median()
            ax.plot(panel.index, smooth, color=tone, linewidth=1.8, label=FACTOR_LABELS[name])
        ax.axhline(0, color="#798391", linewidth=.8)
        ax.set_ylabel("Spearman 相关")
        ax.set_title(title, loc="left", fontsize=10)
        grid(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="outside upper center", frameon=False)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(weekly.date.min().replace(month=1, day=1), weekly.date.max())
    save(fig, output)


def factor_sort_plot(results, output):
    stats = pd.read_csv(results / "factor_summary.csv").set_index(["window", "factor"])
    groups = ["q1", "q2", "q3", "q4", "q5"]
    subperiods = ["development", "validation", "review"]
    sublabels = ["2017–2019", "2020–2022", "2023–2025"]
    fig, (quintiles, spreads) = plt.subplots(1, 2, figsize=(8.4, 2.9), layout="constrained")
    for name, tone, marker in zip(FACTOR_LABELS, FACTOR_COLORS, FACTOR_MARKERS):
        quintiles.plot(range(1, 6), stats.loc[("full", name), groups] * 10000,
                       label=FACTOR_LABELS[name], color=tone, marker=marker, linewidth=1.5, markersize=4.5)
        values = [stats.at[(period, name), "spread"] * 10000 for period in subperiods]
        spreads.plot(range(3), values, color=tone, marker=marker, linewidth=1.5, markersize=4.5)
    quintiles.set_title("全期五分组收益", loc="left")
    quintiles.set_xticks(range(1, 6), ["低分组", "第2组", "第3组", "第4组", "高分组"])
    quintiles.set_ylabel("周均收益（基点）")
    spreads.set_title("分阶段高分组减低分组", loc="left")
    spreads.set_xticks(range(3), sublabels)
    for ax in [quintiles, spreads]:
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]), top=max(0, ax.get_ylim()[1]))
        grid(ax)
    fig.legend(ncol=3, loc="outside upper center", frameon=False)
    save(fig, output)


def annual_attribution_plot(results, output):
    years = pd.read_csv(results / "empirical_years.csv")
    flow = years.log_relative.to_numpy() * 100
    end = np.cumsum(flow)
    start = np.r_[0., end[:-1]]
    x = np.arange(len(years))
    width = .65
    fig, ax = plt.subplots(figsize=(8.4, 2.85), layout="constrained")
    ax.bar(x, np.abs(flow), bottom=np.minimum(start, end), width=width,
           color=np.where(flow >= 0, POSITIVE, NEGATIVE))
    ax.hlines(end[:-1], x[:-1] + width / 2, x[1:] - width / 2, color="#798391", linewidth=.8)
    for i in np.argsort(flow)[-2:]:
        ax.annotate(f"{flow[i]:+.2f}", (x[i], end[i]), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9, color=POSITIVE)
    ax.set_xticks(x, years.year)
    ax.set_ylabel("累计对数相对收益（对数点）")
    ax.axhline(0, color="#798391", linewidth=.8)
    ax.margins(y=.16)
    grid(ax)
    save(fig, output)


def market_state_plot(results, output):
    states = pd.read_csv(results / "empirical_state_intervals.csv").set_index("state")
    fig, ax = plt.subplots(figsize=(8.4, 2.25), layout="constrained")
    names = [("up", "沪深300上涨周"), ("nonpositive", "沪深300非上涨周")]
    labels = []
    for y, ((state, name), tone) in enumerate(zip(names, [POSITIVE, NEGATIVE])):
        r = states.loc[state]
        labels.append(f"{name}（{r.weeks:.0f} 周）")
        center, low, high = 100 * r[["mean_active", "ci_low", "ci_high"]]
        ax.hlines(y, low, high, color=tone, linewidth=1.8)
        ax.vlines([low, high], y - .08, y + .08, color=tone, linewidth=1.3)
        ax.scatter(center, y, color=tone, s=42, zorder=3)
        ax.annotate(f"{center:+.2f}", (center, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color=tone)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .55, -.55)
    ax.set_xlabel("研究模型减 Size + BP 的周均收益（百分点）")
    ax.axvline(0, color="#798391", linewidth=.8)
    ax.margins(x=.14)
    grid(ax, "x")
    save(fig, output)


def fee_curve_plot(results, output):
    grid_points = pd.read_csv(results / "empirical_fee_curve.csv")
    fig, ax = plt.subplots(figsize=(8.4, 2.8), layout="constrained")
    periods = [("full", "全样本", POSITIVE), ("review", "2023–2025 年", NEGATIVE)]
    for window, label, tone in periods:
        period = grid_points.loc[grid_points.window.eq(window)]
        ax.plot(period.fee_bps, period.gap_baseline * 100, color=tone, label=label, linewidth=1.8)
        selected = period.loc[period.fee_bps.isin([10, 30, 50, 100])]
        ax.scatter(selected.fee_bps, selected.gap_baseline * 100, color=tone, s=20, zorder=3)
    ax.set_xticks([0, 10, 30, 50, 75, 100])
    ax.set_xlabel("单边费率（基点）")
    ax.set_ylabel("较同费率基准的年化领先（百分点）")
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]), top=max(0, ax.get_ylim()[1]))
    ax.legend(ncol=2, frameon=False)
    grid(ax)
    save(fig, output)


def build_extended_figures(results, folder):
    orthogonalization_plot(results, folder / "orthogonalization_path.pdf")
    factor_sort_plot(results, folder / "factor_quintiles.pdf")
    annual_attribution_plot(results, folder / "yearly_active_attribution.pdf")
    market_state_plot(results, folder / "market_state_intervals.pdf")
    fee_curve_plot(results, folder / "fee_sensitivity_curve.pdf")
