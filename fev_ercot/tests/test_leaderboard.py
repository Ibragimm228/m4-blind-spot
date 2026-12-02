import unittest

from fev_ercot.leaderboard import FINGERPRINT, compare


class LeaderboardTests(unittest.TestCase):
    def test_rank_reports_both_fingerprint_and_same_task(self):
        original = {"SQL": 1.0, "MASE": 1.2, "WQL": 0.05}
        result = {"models": {"Baseline": {
            "baseline": original | {"SQL": 1.0000002},
            "corrected": {"SQL": 0.8, "MASE": 1.0, "WQL": 0.04},
        }}}
        published = {
            "Baseline": original | {"fingerprint": FINGERPRINT, "leaderboard_visible": True},
            "Model A": {"SQL": 0.75, "fingerprint": FINGERPRINT, "leaderboard_visible": True},
            "Model B": {"SQL": 0.5, "fingerprint": "other", "leaderboard_visible": False},
        }
        report = compare(result, published, raw_count=4)
        self.assertTrue(report["models"]["Baseline"]["baseline_match_1e-5"])
        self.assertEqual(report["models"]["Baseline"]["hypothetical_sql_ranks"]["baseline"],
                         {"same_fingerprint": 2, "same_task_settings": 3, "visible_same_task_settings": 2})
        self.assertEqual(report["models"]["Baseline"]["hypothetical_sql_ranks"]["corrected"],
                         {"same_fingerprint": 2, "same_task_settings": 3, "visible_same_task_settings": 2})
        self.assertEqual(report["best_same_fingerprint"], "Model A")
        self.assertEqual(report["best_same_task_settings"], "Model B")
