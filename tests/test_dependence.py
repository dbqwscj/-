import unittest

import pandas as pd

from value_plus.dependence import factor_pairs, portfolio_pairs, summarize_factors
from value_plus.valuation import orthogonal


class DependenceTest(unittest.TestCase):
    def test_residual_and_ranked_residual_have_distinct_diagnostics(self):
        frame = pd.DataFrame({"total_mv": [1, 2, 3, 4, 5, 6], "F1": [2, 5, 1, 4, 3, 6],
                              "F5": [2, 1, 6, 4, 5, 3], "profit_assets": [2, 4, 1, 5, 6, 3]})
        residual = orthogonal(frame)
        ranks = frame.assign(size=-frame.total_mv, orth=residual).rank(pct=True)
        weekly = pd.DataFrame(factor_pairs(ranks, residual))
        actual = summarize_factors(weekly, {"full": weekly.stocks.ge(1)})
        raw = actual.loc[actual.method.eq("residual")].set_index("left")
        self.assertAlmostEqual(raw.at["size", "mean"], 0.0, places=12)
        self.assertAlmostEqual(raw.at["F1", "mean"], 0.0, places=12)
        ranked = actual.loc[actual.left.eq("size") & actual.right.eq("orth"), "mean"].item()
        self.assertGreater(abs(ranked), .01)

    def test_portfolio_measure_uses_matching_observations(self):
        weekly = pd.DataFrame({"research": [.1, 0., -.1], "base": [0., .02, .08], "index": [0., 1., 2.]})
        actual = portfolio_pairs(weekly, {"full": [True, True, True]}, list(weekly))
        self.assertEqual(actual.weeks.tolist(), [3, 3, 3])
        self.assertAlmostEqual(actual.iloc[0].spearman, -1.0)
        self.assertNotAlmostEqual(actual.iloc[0].pearson, -1.0)
