"""Final paper's fixed earnings-enhanced strategy and common-universe tests."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from unicodedata import east_asian_width

import numpy as np
import pandas as pd

from .avp import FACTORS, circular_interval, enrich, ranked_rows
from .backtest import excess_test, metrics, simulate
from .dependence import factor_pairs, portfolio_pairs, summarize_factors
from .empirical import export as export_empirical
from .financial import attach_financial
from .market import load_market
from .pipeline import index_returns
from .valuation import orthogonal, value_factors


BASE = "Size+BP"
RESEARCH = "M3+asset profit"
MARKET = "CSI300"
MAIN = [RESEARCH, BASE, MARKET]
LABELS = ["盈利增强研究模型", "Size + BP 基准", "沪深 300"]
COLUMNS = [
    ("cumulative", "累计收益率"), ("cagr", "年化收益率"),
    ("volatility", "年化波动率"), ("drawdown", "最大回撤"),
    ("sharpe", "夏普率"), ("calmar", "卡玛比率"), ("win_rate", "周胜率"),
]
STRESS = {
    "standard": {},
    "fee30": {"fee": .003},
    "fee50": {"fee": .005},
    "lag1": {"lag": 1},
    "top20": {"n": 20},
    "top50": {"n": 50},
    "biweekly": {"gap": 2},
}


def order(scores):
    return scores.sort_values(ascending=False, kind="stable").index.to_numpy(dtype=np.int32)


def score(frame, reversal):
    values = frame.assign(size=-frame.total_mv, low_vol=-frame.vol60, reversal=reversal)
    fields = ["size", "F1", "F5", "F10", "profit_signed", "profit_assets", "D2", "D5",
              "momentum", "low_vol", "reversal", "orth", "profit_classic_clip", "div_classic"]
    ranks = values[fields].rank(pct=True)
    sector = values.groupby("industry")[fields].rank(pct=True)
    ranks["reversal"] = ranks.reversal.fillna(.5)
    sector["reversal"] = sector.reversal.fillna(.5)
    original = ["size", "F1", "F5", "profit_signed", "D2", "momentum"]
    classic = ["size", "F1", "F5", "profit_classic_clip", "div_classic", "momentum"]
    base = ranks[["size", "F1"]].mean(axis=1)
    m3 = ranks[["size", "F1", "orth"]].mean(axis=1)
    quality = ranks[["profit_assets", "D5"]].mean(axis=1)

    def weighted(mapping):
        return ranks[list(mapping)].dot(pd.Series(mapping)) / sum(mapping.values())

    variants = {
        BASE: base,
        "Industry Size+BP": sector[["size", "F1"]].mean(axis=1),
        "M3 diagnostic": m3,
        "6F industry equal": sector[original].mean(axis=1),
        "6F market equal": ranks[original].mean(axis=1),
        "6F industry legacy": sector[classic].mean(axis=1),
        "6F hybrid rank": .5 * sector[original].mean(axis=1) + .5 * ranks[original].mean(axis=1),
        "6F core 50%": .5 * base + .5 * sector[original[2:]].mean(axis=1),
        "6F core 70%": .7 * base + .3 * sector[original[2:]].mean(axis=1),
        "Size+BP+F5": ranks[["size", "F1", "F5"]].mean(axis=1),
        RESEARCH: .75 * m3 + .25 * ranks.profit_assets,
        "M3 15% asset profit": .85 * m3 + .15 * ranks.profit_assets,
        "Value+earnings": weighted({"size": 2, "F1": 2, "F10": 1, "profit_assets": 1}),
        "Value+earnings momentum": weighted({"size": 2, "F1": 2, "F10": 1, "profit_assets": 1, "momentum": 1}),
        "Size+BP+quality": .7 * base + .3 * quality,
        "Value+size low volatility": weighted({"size": 2, "F1": 2, "F5": 1, "low_vol": 1}),
        "Value+size reversal": weighted({"size": 2, "F1": 2, "F5": 1, "reversal": 1}),
        "Value+earnings reversal": weighted({"size": 2, "F1": 2, "F5": 1, "profit_assets": 1, "reversal": 1}),
        "Industry 6F+reversal": .85 * sector[original].mean(axis=1) + .15 * sector.reversal,
        "M3+asset profit+reversal": .65 * m3 + .20 * ranks.profit_assets + .15 * ranks.reversal,
        "Value+size momentum reversal": weighted({"size": 2, "F1": 2, "F5": 1, "momentum": 1, "reversal": 1}),
    }
    if any(s.isna().any() for s in variants.values()):
        raise ValueError("Incomplete score in the common universe.")
    return {name: order(s) for name, s in variants.items()}, factor_pairs(ranks, values.orth)


def make_orders(panel, signal, execution, marks, quoted, cfg):
    closes = panel.pivot(index="trade_date", columns="symbol", values="adj_close").reindex(signal)
    reversal = 1 - closes / closes.shift(4)
    choices = {}
    coverage = []
    diagnostics = []
    dependence = []
    calendar_slots = {date: i for i, date in enumerate(signal[:-1])}
    for date, frame in panel.groupby("trade_date", sort=True):
        if date == signal[-1]:
            break
        frame = frame.set_index("symbol").sort_index()
        raw = frame.loc[frame.pb.gt(0) & frame.total_mv.gt(0) & frame.adj_close.gt(0)]
        adjusted = value_factors(raw, cfg)
        eligible = adjusted
        if not adjusted.empty:
            eligible = enrich(adjusted).dropna(subset=FACTORS + [
                "vol60", "roe_yoy", "dv_ttm", "profit_classic_clip", "div_classic",
            ])
            eligible = eligible.loc[eligible.vol60.gt(0) & eligible.dv_ttm.ge(0)]
        coverage.append({"signal_date": date, "listed": len(frame), "valuation_inputs": len(raw),
                         "valued": len(adjusted), "common": len(eligible)})
        if len(eligible) >= max(cfg.min_sample, cfg.n):
            i = calendar_slots[date]
            inputs = eligible.assign(orth=orthogonal(eligible))
            choices[date], pairs = score(inputs, reversal.loc[date].reindex(eligible.index))
            stamp = {"signal_date": date, "return_date": execution[i + 1]}
            dependence.extend({**stamp, **row} for row in pairs)
            symbols = eligible.index.to_numpy(dtype=int)
            start, end = marks[i, symbols], marks[i + 1, symbols]
            valid = quoted[i, symbols] & quoted[i + 1, symbols] & (start > 0) & (end > 0)
            forward = pd.Series(np.divide(end, start, out=np.full(len(symbols), np.nan), where=valid) - 1,
                                index=eligible.index)
            diagnostics.extend({**stamp, **row}
                               for row in ranked_rows(inputs, forward, ["F5", "orth", "profit_assets"], 5))
    if not choices:
        raise ValueError("No eligible signal date. Check the raw data and warm-up.")
    names = next(iter(choices.values()))
    empty = np.empty(0, dtype=np.int32)
    return {name: [choices[t][name] if t in choices else empty for t in signal[:-1]]
            for name in names}, pd.DataFrame(coverage), pd.DataFrame(diagnostics), pd.DataFrame(dependence)


def write_factor_summary(stage, diagnostics, cfg):
    diagnostics.to_csv(stage / "factor_weekly.csv", index=False)
    rows = []
    if not diagnostics.empty:
        for period, mask in periods(diagnostics.return_date, cfg).items():
            for factor, g in diagnostics.loc[mask].groupby("factor"):
                rows.append({"window": period, "factor": factor, "weeks": len(g), "median_n": g.n.median(),
                             "ic_mean": g.ic.mean(), "ic_std": g.ic.std(), "ic_positive": g.ic.gt(0).mean(),
                             **g[["q1", "q2", "q3", "q4", "q5", "spread"]].mean().to_dict()})
    pd.DataFrame(rows, columns=["window", "factor", "weeks", "median_n", "ic_mean", "ic_std",
                                "ic_positive", "q1", "q2", "q3", "q4", "q5", "spread"]).to_csv(
        stage / "factor_summary.csv", index=False)


def periods(index, cfg):
    return {"full": index > 0, "development": index < cfg.validation,
            "validation": (index >= cfg.validation) & (index < cfg.review),
            "review": index >= cfg.review}


def summary(r):
    result = metrics(r)
    result["cumulative"] = (1 + r).prod() - 1
    result["drawdown"] = abs(result["max_drawdown"])
    result["calmar"] = result["cagr"] / result["drawdown"] if result["drawdown"] else np.nan
    result["win_rate"] = r.gt(0).mean()
    return result


def dates(block, execution):
    start, end = int(block.index[0]), int(block.index[-1])
    entry = execution[list(execution).index(start) - 1]
    return {key: str(value)[:4] + "-" + str(value)[4:6] + "-" + str(value)[6:8]
            for key, value in {"first_return": start, "last_return": end, "first_entry": int(entry)}.items()}


def pad(cell, width, right=False):
    size = sum(2 if east_asian_width(c) in {"W", "F"} else 1 for c in cell)
    blanks = " " * (width - size)
    return blanks + cell if right else cell + blanks


def display_rows(block):
    def render(number, key):
        if not np.isfinite(number):
            return "—"
        return f"{number:.3f}" if key in {"sharpe", "calmar"} else f"{number:.2%}"
    return [[label] + [render(summary(block[name])[key], key) for key, _ in COLUMNS]
            for name, label in zip(MAIN, LABELS)]


def write_display(stage, weekly, execution, cfg):
    rows = []
    text_blocks = []
    for key, mask in periods(weekly.index, cfg).items():
        block = weekly.loc[mask, MAIN]
        if len(block) < 2:
            continue
        date = dates(block, execution)
        heading = f"评价期：{date['first_return']} 至 {date['last_return']}，共 {len(block)} 个收益周"
        headers = ["组合"] + [label for _, label in COLUMNS]
        rendered = display_rows(block)
        widths = [18, 11, 11, 11, 10, 7, 9, 6]
        text_blocks.append(heading + "\n" + "\n".join(
            "  ".join(pad(cell, width, i > 0) for i, (cell, width) in enumerate(zip(row, widths)))
            for row in [headers, *rendered]))
        for name, label in zip(MAIN, LABELS):
            stats = summary(block[name])
            rows.append({"window": key, **date, "weeks": len(block), "model": name, "label": label,
                         **{metric: stats[metric] for metric, _ in COLUMNS}})
        if key == "full":
            lines = [r"\newcommand{\EvaluationLine}{" + heading + "}",
                     r"\newcommand{\PerformanceRows}{",
                     *[" & ".join(cell.replace("%", r"\%") for cell in row) + r"\\" for row in rendered], "}"]
            (stage / "performance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(stage / "performance.csv", index=False, encoding="utf-8-sig")
    (stage / "performance.txt").write_text("\n\n".join(text_blocks) + "\n", encoding="utf-8")
    print(text_blocks[0], flush=True)


def write_analysis(stage, weekly, logs, cfg):
    rows = []
    active = []
    for window, mask in periods(weekly.index, cfg).items():
        block = weekly.loc[mask]
        if len(block) < 2:
            continue
        base = metrics(block[BASE])["cagr"]
        market = metrics(block[MARKET])["cagr"]
        for model, r in block.items():
            s = summary(r)
            s["turnover"] = logs[model].loc[r.index, "one_way_turnover"].mean() if model in logs else np.nan
            rows.append({"window": window, "model": model, **s, "gap_baseline": s["cagr"] - base,
                         "gap_index": s["cagr"] - market, "hac_p": excess_test(r - block[BASE])["hac_p"]})
        for compare in [BASE, MARKET]:
            delta = block[RESEARCH] - block[compare]
            boot = circular_interval(delta)
            active.append({"window": window, "compare": compare, **excess_test(delta),
                           "bootstrap_low": boot[0], "bootstrap_high": boot[1],
                           "relative_cagr": ((1 + block[RESEARCH]) / (1 + block[compare])).prod() ** (52 / len(block)) - 1})
    results = pd.DataFrame(rows)
    family = results.loc[~results.model.isin([BASE, MARKET, "Industry Size+BP", "M3 diagnostic"])].copy()
    family["holm"] = np.nan
    for _, group in family.groupby("window"):
        group = group.dropna(subset=["hac_p"]).sort_values("hac_p")
        family.loc[group.index, "holm"] = np.minimum(1, np.maximum.accumulate(
            group.hac_p.to_numpy() * np.arange(len(group), 0, -1)))
    results["holm"] = family["holm"].reindex(results.index)
    results.to_csv(stage / "candidate_comparison.csv", index=False)
    pd.DataFrame(active).to_csv(stage / "active_tests.csv", index=False)
    gap = family.pivot(index="model", columns="window", values="gap_baseline").reindex(columns=list(periods(weekly.index, cfg)))
    gap["clears_5pp_full_and_review"] = gap[["full", "review"]].ge(.05).all(axis=1)
    gap.sort_values(["clears_5pp_full_and_review", "review"], ascending=False).to_csv(stage / "candidate_screen.csv")
    eligible = family.loc[family.window.eq("validation") & family.gap_baseline.gt(0) & family.gap_index.gt(0)]
    base_validation = results.loc[results.window.eq("validation") & results.model.eq(BASE)]
    if not base_validation.empty:
        base_stats = base_validation.iloc[0]
        eligible = eligible.loc[eligible.sharpe.ge(base_stats.sharpe)
                                & eligible.max_drawdown.ge(base_stats.max_drawdown - .05)]
    winner = eligible.sort_values("cagr", ascending=False).head(1).model.tolist()
    (stage / "selection.json").write_text(json.dumps(
        {"research": RESEARCH, "exploratory_candidates": len(gap), "validation_winner": winner or None,
         "retrospective_full_and_review_threshold": .05, "independent_holdout": False}, indent=2), encoding="utf-8")
    ((1 + weekly).groupby(weekly.index // 10000).prod() - 1).to_csv(stage / "annual_returns.csv", index_label="year")


def write_stress(stage, orders, args, weekly, cfg):
    results = []
    for scenario, variant in STRESS.items():
        parameters = {"n": cfg.n, "fee": cfg.fee, "gap": 1, "lag": 0} | variant
        logs = {name: simulate(orders[name], *args, **parameters) for name in [RESEARCH, BASE]}
        if any(x.empty for x in logs.values()):
            continue
        observed = pd.DataFrame({name: log.net for name, log in logs.items()}).reindex(weekly.index).dropna()
        for window, mask in periods(observed.index, cfg).items():
            if window == "development" or mask.sum() < 2:
                continue
            block = observed.loc[mask].assign(CSI300=weekly[MARKET])
            base = metrics(block[BASE])["cagr"]
            for name in MAIN:
                r = block[name]
                stats = summary(r)
                results.append({"scenario": scenario, "window": window, "model": name, **parameters,
                                "first_return": r.index[0], "last_return": r.index[-1],
                                **stats, "gap_baseline": stats["cagr"] - base})
    pd.DataFrame(results).to_csv(stage / "stress.csv", index=False)


def run(data, out, cfg):
    data, out = data.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if out == data or data in out.parents or out in data.parents:
        raise ValueError("Output must be independent of the raw data directory.")
    if cfg.start >= cfg.end or cfg.validation >= cfg.review or cfg.n < 2 or not 0 <= cfg.fee < .1:
        raise ValueError("Invalid dates, holding count or fee.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".value_plus_", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        print("Market panel and exchange calendar", flush=True)
        panel, signal, execution, marks, buy, sell, audit = load_market(data, cfg)
        print("Point-in-time financial data", flush=True)
        panel = attach_financial(data, panel)
        print("Common universe and candidate ranks", flush=True)
        orders, coverage, diagnostics, dependence = make_orders(panel, signal, execution, marks, buy | sell, cfg)
        del panel
        coverage.to_csv(stage / "coverage.csv", index=False)
        pd.DataFrame(audit.pop("data_audit")).to_csv(stage / "raw_input_audit.csv", index=False)
        print("Next-open simulation", flush=True)
        args = (signal, execution, marks, buy, sell)
        logs = {key: simulate(scores, *args, cfg.n, cfg.fee) for key, scores in orders.items()}
        if any(log.empty for log in logs.values()):
            raise ValueError("No complete execution window.")
        weekly = pd.DataFrame({name: log.net for name, log in logs.items()})
        weekly[MARKET] = index_returns(data / "index_daily_000300SH.csv", execution)
        weekly = weekly.dropna()
        if len(weekly) < 2:
            raise ValueError("At least two aligned weekly observations are needed.")
        expected = pd.Index(execution[1:])
        expected = expected[(expected >= weekly.index[0]) & (expected <= weekly.index[-1])]
        if not weekly.index.equals(expected):
            raise ValueError("Unexpected gaps in the common return calendar.")
        weekly.to_csv(stage / "weekly_returns.csv", index_label="return_date")
        pd.concat(logs, names=["model"]).to_csv(stage / "weekly_execution.csv")
        if not diagnostics.empty:
            diagnostics = diagnostics.loc[diagnostics.return_date.isin(weekly.index)]
        write_factor_summary(stage, diagnostics, cfg)
        dependence = dependence.loc[dependence.return_date.isin(weekly.index)]
        dependence.to_csv(stage / "factor_correlations_weekly.csv", index=False)
        summarize_factors(dependence, periods(dependence.return_date, cfg)).to_csv(
            stage / "factor_correlations.csv", index=False)
        portfolio_pairs(weekly, periods(weekly.index, cfg), MAIN).to_csv(
            stage / "portfolio_correlations.csv", index=False)
        write_display(stage, weekly, execution, cfg)
        write_analysis(stage, weekly, logs, cfg)
        write_stress(stage, orders, args, weekly, cfg)
        (stage / "run_metadata.json").write_text(json.dumps(
            {"settings": asdict(cfg), "market_audit": audit, "standard": dates(weekly, execution),
             "weeks": len(weekly), "frequency": "weekly", "weeks_per_year": 52},
            indent=2), encoding="utf-8")
        export_empirical(stage, RESEARCH, BASE, MARKET)
        stage.rename(out)

