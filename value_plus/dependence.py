"""Cross-sectional factor dependence and time-series portfolio dependence."""
from itertools import combinations

import pandas as pd


FACTORS = ["size", "F1", "F5", "orth", "profit_assets"]


def factor_pairs(ranks, residual):
    """Measure dependence on the same ranks that the strategy consumes."""
    fields = ranks[FACTORS].assign(raw_orth=residual)
    corr = fields.corr()
    pairs = [(a, b, "rank", corr.at[a, b]) for a, b in combinations(FACTORS, 2)]
    pairs.extend((a, "raw_orth", "residual", corr.at[a, "raw_orth"]) for a in ["size", "F1"])
    return [{"left": a, "right": b, "method": method, "corr": value, "stocks": len(ranks)}
            for a, b, method, value in pairs]


def summarize_factors(rows, windows):
    summary = []
    for window, mask in windows.items():
        filtered = rows.loc[mask]
        for (left, right, method), group in filtered.groupby(["left", "right", "method"], sort=False):
            r = group["corr"].dropna()
            if len(r):
                summary.append({"window": window, "left": left, "right": right, "method": method,
                                "weeks": len(r), "mean": r.mean(), "median": r.median(),
                                "mean_absolute": r.abs().mean(),
                                "q25": r.quantile(.25), "q75": r.quantile(.75)})
    return pd.DataFrame(summary, columns=["window", "left", "right", "method", "weeks",
                                          "mean", "median", "mean_absolute", "q25", "q75"])


def portfolio_pairs(weekly, windows, models):
    rows = []
    for window, mask in windows.items():
        block = weekly.loc[mask, models]
        if len(block) < 2:
            continue
        pearson, spearman = block.corr(), block.corr(method="spearman")
        for a, b in combinations(models, 2):
            rows.append({"window": window, "left": a, "right": b, "weeks": len(block),
                         "pearson": pearson.at[a, b], "spearman": spearman.at[a, b]})
    return pd.DataFrame(rows, columns=["window", "left", "right", "weeks", "pearson", "spearman"])
