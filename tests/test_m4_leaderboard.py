import io
import unittest

from openpyxl import Workbook

from m4_leaderboard import BASELINES, SHEET, compare, read_rank_table


class LeaderboardTests(unittest.TestCase):
    def test_monthly_columns_rounding_and_numeric_submission_rank(self):
        workbook = Workbook()
        frequency = workbook.active
        frequency.title = SHEET
        frequency.append(["Method", "sMAPE", None, "MASE", None, "OWA", None])
        frequency.append(["User ID", "Yearly", "Monthly", "Yearly", "Monthly", "Yearly", "Monthly"])
        for key in BASELINES.values():
            frequency.append([key, 333, 10.0, 444, 2.0, 555, 1.0])
        frequency.append([42, 333, 10.0, 444, 1.6, 555, 0.9])
        summary = workbook.create_sheet("Point Forecasts-Summary")
        summary.append([42, "Example team"])
        buf = io.BytesIO()
        workbook.save(buf)
        methods, names = read_rank_table(buf.getvalue())
        test_result = {"models": {
            key: {
                "baseline": {"smape": 9.9999, "mase": 2.0004, "owa": 1.0},
                "corrected": {"smape": 9.0, "mase": 1.6, "owa": 0.85},
            }
            for key in BASELINES
        }}
        result = compare(test_result, methods, names)
        self.assertEqual(result["submission_count"], 1)
        self.assertEqual(result["top_3"], [{"id": 42, "name": "Example team", "owa": 0.9}])
        theta = result["models"]["Theta"]
        self.assertTrue(theta["reproduced_at_workbook_precision"])
        self.assertEqual(theta["positions"]["baseline"]["hypothetical_rank"], 2)
        self.assertEqual(theta["positions"]["corrected"]["hypothetical_rank"], 1)


if __name__ == "__main__":
    unittest.main()
