"""Additional descriptive diagnostics using the aligned weekly results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .avp import circular_block_indices, circular_interval
from .backtest import excess_test, metrics


def annual_attribution(weekly, research, baseline, market):
    rows = []
    pair = [research, baseline]
    for year, block in weekly.groupby(weekly.index // 10000):
        cumulative = (1 + block).prod() - 1
        remaining = weekly.loc[weekly.index // 10000 != year, pair]
        other_cagr = [metrics(remaining[name])["cagr"] for name in pair]
        rows.append({
            "year": year, "weeks": len(block), "research": cumulative[research],
            "baseline": cumulative[baseline], "index": cumulative[market],
            "gap_baseline": cumulative[research] - cumulative[baseline],
            "gap_index": cumulative[research] - cumulative[market],
            "log_relative": (np.log1p(block[research]) - np.log1p(block[baseline])).sum(),
            "weeks_excluding_year": len(remaining),
            "cagr_gap_excluding_year": other_cagr[0] - other_cagr[1],
        })
    return pd.DataFrame(rows)


def market_states(weekly, research, baseline, market):
    up = weekly[market].gt(0)
    rows = []
    for name, block in [("up", weekly.loc[up]), ("nonpositive", weekly.loc[~up])]:
        delta = block[research] - block[baseline]
        rows.append({"state": name, "weeks": len(block), "research_mean": block[research].mean(),
                     "baseline_mean": block[baseline].mean(), "index_mean": block[market].mean(),
                     "mean_active": delta.mean(), "active_win_rate": delta.gt(0).mean()})
    return pd.DataFrame(rows)


def market_state_intervals(weekly, research, baseline, market, n_boot=2000, block=8):
    observed = market_states(weekly, research, baseline, market)
    observed[["ci_low", "ci_high"]] = np.nan
    observed["valid_draws"] = 0
    if len(weekly) >= 2 * block:
        positions = circular_block_indices(len(weekly), n_boot, block, seed=20261213)
        delta = (weekly[research] - weekly[baseline]).to_numpy()[positions]
        is_up = weekly[market].gt(0).to_numpy()[positions]
        for row, condition in enumerate([is_up, ~is_up]):
            counts = condition.sum(axis=1)
            valid = counts > 0
            observed.loc[row, "valid_draws"] = valid.sum()
            if valid.any():
                means = np.where(condition, delta, 0).sum(axis=1)[valid] / counts[valid]
                observed.loc[row, ["ci_low", "ci_high"]] = np.quantile(means, [.025, .975])
    return observed[["state", "weeks", "mean_active", "ci_low", "ci_high", "valid_draws"]].assign(
        block_weeks=block, draws=n_boot)


def fee_curve(execution, research, baseline, review_start, fees_bps=range(0, 101, 5)):
    columns = ["window", "fee_bps", "weeks", "research_cagr", "baseline_cagr", "gap_baseline"]
    rows = []
    for window, block in [("full", execution), ("review", execution.loc[execution.return_date.ge(review_start)])]:
        model_logs = {name: block.loc[block.model.eq(name)].set_index("return_date").sort_index()
                      for name in [research, baseline]}
        if not model_logs[research].index.equals(model_logs[baseline].index):
            raise ValueError(f"Execution dates differ between portfolios in {window}.")
        n = len(model_logs[research])
        if n < 2:
            continue
        for bps in fees_bps:
            cagr = {name: metrics(log.gross - bps / 10000 * log.one_way_turnover)["cagr"]
                    for name, log in model_logs.items()}
            rows.append({"window": window, "fee_bps": bps, "weeks": n,
                         "research_cagr": cagr[research], "baseline_cagr": cagr[baseline],
                         "gap_baseline": cagr[research] - cagr[baseline]})
    return pd.DataFrame(rows, columns=columns)


def incremental_tests(weekly, comparisons, review_start):
    rows = []
    review = weekly.loc[weekly.index >= review_start]
    for window, observed in [("full", weekly), ("review", review)]:
        for study, control in comparisons:
            if study not in observed or control not in observed:
                continue
            paired = observed[[study, control]].dropna()
            if len(paired) < 2:
                continue
            spread = paired[study] - paired[control]
            low, high = circular_interval(spread)
            test = excess_test(spread)
            cagr_gap = metrics(paired[study])["cagr"] - metrics(paired[control])["cagr"]
            rows.append({"window": window, "study": study, "control": control, "weeks": len(paired),
                         "cagr_gap": cagr_gap, "annual_excess": test["annual_excess"],
                         "ci_low": low, "ci_high": high, "hac_p": test["hac_p"]})
    columns = ["window", "study", "control", "weeks", "cagr_gap", "annual_excess",
               "ci_low", "ci_high", "hac_p"]
    return pd.DataFrame(rows, columns=columns)


def drawdown_episode(returns, initial_date):
    wealth = pd.concat([pd.Series([1.], index=[initial_date]), (1 + returns).cumprod()])
    drawdown = wealth.div(wealth.cummax()).sub(1.)
    trough = drawdown.idxmin()
    if drawdown.at[trough] == 0:
        return {"drawdown": 0., "peak_date": None, "trough_date": None,
                "recovery_date": None, "weeks_to_recover": None}
    before = wealth.loc[:trough]
    peak = before.index[before.eq(before.max())][-1]
    after = wealth.loc[trough:]
    recovered = after.loc[after.ge(wealth.at[peak])]
    recovery = None if recovered.empty else recovered.index[0]
    elapsed = None if recovery is None else wealth.index.get_loc(recovery) - wealth.index.get_loc(peak)
    return {"drawdown": -drawdown.at[trough], "peak_date": peak, "trough_date": trough,
            "recovery_date": recovery, "weeks_to_recover": elapsed}


def execution_costs(execution, models):
    rows = []
    for name in models:
        log = execution.loc[execution.model.eq(name)]
        cost = log.gross - log.net
        rows.append({"model": name, "weeks": len(log),
                     "mean_turnover": log.one_way_turnover.mean(),
                     "median_turnover": log.one_way_turnover.median(),
                     "annual_arithmetic_cost": 52 * cost.mean(),
                     "gross_cagr": metrics(log.gross)["cagr"], "net_cagr": metrics(log.net)["cagr"],
                     "positive_mean": log.loc[log.net.gt(0), "net"].mean(),
                     "negative_mean": log.loc[log.net.lt(0), "net"].mean()})
    return pd.DataFrame(rows)


def export(results: Path, research, baseline, market):
    """Rebuild supplemental CSV files for both current and earlier final-study runs."""
    models = [research, baseline, market]
    all_weekly = pd.read_csv(results / "weekly_returns.csv", index_col="return_date")
    weekly = all_weekly[models]
    execution = pd.read_csv(results / "weekly_execution.csv")
    execution = execution.loc[execution.return_date.isin(weekly.index)]
    entries = execution.loc[execution.model.eq(research)].set_index("return_date").entry_date
    metadata = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    review_start = metadata["settings"]["review"]
    review = weekly.loc[weekly.index >= review_start]
    episodes = []
    for period, block in [("full", weekly), ("review", review)]:
        if block.empty:
            continue
        initial_date = entries.at[block.index[0]]
        for name in models:
            episodes.append({"window": period, "model": name,
                             **drawdown_episode(block[name], initial_date)})
    log_relative = np.log1p(weekly[[baseline, market]]).rsub(np.log1p(weekly[research]), axis=0)
    rolling = np.expm1(log_relative.rolling(52).sum()).dropna()
    rolling.columns = ["vs_baseline", "vs_index"]
    annual_attribution(weekly, research, baseline, market).to_csv(results / "empirical_years.csv", index=False)
    market_states(weekly, research, baseline, market).to_csv(results / "empirical_states.csv", index=False)
    market_state_intervals(weekly, research, baseline, market).to_csv(
        results / "empirical_state_intervals.csv", index=False)
    fee_curve(execution, research, baseline, review_start).to_csv(results / "empirical_fee_curve.csv", index=False)
    comparisons = [("Size+BP+F5", baseline), ("M3 diagnostic", "Size+BP+F5"), (research, "M3 diagnostic")]
    incremental_tests(all_weekly, comparisons, review_start).to_csv(
        results / "empirical_incremental_tests.csv", index=False)
    pd.DataFrame(episodes).to_csv(results / "empirical_drawdowns.csv", index=False)
    execution_costs(execution, [research, baseline]).to_csv(results / "empirical_costs.csv", index=False)
    rolling.to_csv(results / "empirical_rolling.csv", index_label="return_date")


def main():
    from .final_study import BASE, MARKET, RESEARCH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    export(args.results, RESEARCH, BASE, MARKET)


if __name__ == "__main__":
    main()
