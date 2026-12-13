import unittest

import numpy as np
import pandas as pd

from value_plus.empirical import (
    annual_attribution, drawdown_episode, fee_curve, incremental_tests, market_state_intervals, market_states,
)


class EmpiricalTest(unittest.TestCase):
    def test_drawdown_uses_initial_wealth_and_actual_recovery_date(self):
        returns = pd.Series([-.2, .1, .2], index=[20240108, 20240115, 20240122])
        actual = drawdown_episode(returns, 20240102)
        self.assertAlmostEqual(actual["drawdown"], .2)
        self.assertEqual(actual["peak_date"], 20240102)
        self.assertEqual(actual["trough_date"], 20240108)
        self.assertEqual(actual["recovery_date"], 20240122)
        self.assertEqual(actual["weeks_to_recover"], 3)
        self.assertIsNone(drawdown_episode(returns.iloc[:2], 20240102)["recovery_date"])

    def test_annual_log_contributions_sum_to_full_relative_growth(self):
        weekly = pd.DataFrame({"study": [.1, -.02, .05, .02], "base": [.02, 0, .08, -.03],
                               "market": [.03, 0, -.05, .02]},
                              index=[20230109, 20230116, 20240108, 20240115])
        years = annual_attribution(weekly, "study", "base", "market")
        relative = (1 + weekly.study).prod() / (1 + weekly.base).prod()
        self.assertAlmostEqual(years.log_relative.sum(), np.log(relative))
        self.assertEqual(years.weeks_excluding_year.tolist(), [2, 2])
        states = market_states(weekly, "study", "base", "market")
        self.assertEqual(states.weeks.tolist(), [2, 2])
        self.assertAlmostEqual(states.loc[0, "mean_active"], .065)
        self.assertAlmostEqual(states.loc[1, "mean_active"], -.025)

    def test_state_interval_resamples_paired_research_and_market_weeks(self):
        weekly = pd.DataFrame({"study": [.03, -.01] * 12, "base": [.01, 0.] * 12,
                               "market": [.01, -.02] * 12})
        result = market_state_intervals(weekly, "study", "base", "market", n_boot=100).set_index("state")
        np.testing.assert_allclose(result.loc["up", ["ci_low", "ci_high"]], [.02, .02])
        np.testing.assert_allclose(result.loc["nonpositive", ["ci_low", "ci_high"]], [-.01, -.01])
        self.assertEqual(result.valid_draws.tolist(), [100, 100])

    def test_fee_curve_reprices_identical_weeks_at_the_same_rate(self):
        execution = pd.DataFrame({"model": ["study"] * 52 + ["base"] * 52,
                                  "return_date": list(range(52)) * 2,
                                  "gross": [.01] * 104, "one_way_turnover": [1.] * 52 + [.25] * 52})
        result = fee_curve(execution, "study", "base", review_start=26, fees_bps=[0, 100])
        full = result.loc[result.window.eq("full")].set_index("fee_bps")
        self.assertAlmostEqual(full.at[0, "gap_baseline"], 0.)
        self.assertAlmostEqual(full.at[100, "research_cagr"], 0.)
        self.assertAlmostEqual(full.at[100, "baseline_cagr"], 1.0075 ** 52 - 1)

    def test_incremental_comparison_uses_the_requested_control(self):
        weekly = pd.DataFrame({"study": [.027, -.01] * 16, "m3": [.02, -.01] * 16,
                               "base": [.01, -.02] * 16})
        actual = incremental_tests(weekly, [("study", "m3")], review_start=16).set_index("window")
        self.assertEqual(actual.loc["full", "control"], "m3")
        self.assertEqual(actual.loc["review", "weeks"], 16)
        self.assertAlmostEqual(actual.loc["full", "annual_excess"], .007 / 2 * 52)
