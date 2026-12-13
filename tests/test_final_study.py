from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from value_plus.final_study import MAIN, display_rows, order, summary, write_display
from value_plus.settings import Settings


class FinalStudyTest(unittest.TestCase):
    def setUp(self):
        self.returns = pd.Series([.10, -.20, 0, .05], index=[20230109, 20230116, 20230123, 20230130])

    def test_weekly_performance_definition(self):
        actual = summary(self.returns)
        wealth = 1.10 * .80 * 1.05
        self.assertAlmostEqual(actual["cumulative"], wealth - 1)
        self.assertAlmostEqual(actual["cagr"], wealth ** (52 / 4) - 1)
        self.assertAlmostEqual(actual["drawdown"], .20)
        self.assertAlmostEqual(actual["calmar"], actual["cagr"] / .20)
        self.assertEqual(actual["win_rate"], .50)

    def test_same_layout_for_text_csv_and_tex(self):
        block = pd.DataFrame({name: self.returns for name in MAIN})
        dates = [20230103, *self.returns.index]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            with redirect_stdout(StringIO()):
                write_display(path, block, dates, Settings())
            text = (path / "performance.txt").read_text(encoding="utf-8")
            tex = (path / "performance.tex").read_text(encoding="utf-8")
            csv = pd.read_csv(path / "performance.csv")
        self.assertIn("2023-01-09 至 2023-01-30，共 4 个收益周", text)
        self.assertIn("周胜率", text)
        self.assertIn(r"50.00\%", tex)
        self.assertEqual(csv.loc[csv.window.eq("full"), "model"].tolist(), MAIN)
        self.assertEqual(csv.first_entry.iloc[0], "2023-01-03")
        self.assertEqual(display_rows(block)[0][-1], "50.00%")

    def test_equal_rank_scores_keep_input_order(self):
        scores = pd.Series([.5, .8, .8], index=[1, 2, 3])
        np.testing.assert_array_equal(order(scores), [2, 3, 1])
