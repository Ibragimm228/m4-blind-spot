from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa

from screen import (
    bootstrap_correlation,
    correlation,
    correlation_moments,
    daily_dev_prefixes,
    evaluate_window,
    fev_prior_four_week_drift,
    gift_prior_calendar_change,
    m4_prior_annual_drift,
    m4_windows,
    rolling_origins,
    seasonal_naive,
)


class ScreenTest(unittest.TestCase):
    def test_seasonal_naive_repeats_final_season(self):
        np.testing.assert_array_equal(
            seasonal_naive(np.array([9, 1, 2, 3]), 7, 3), [1, 2, 3, 1, 2, 3, 1]
        )

    def test_expected_causal_residual_and_mase(self):
        sample = np.array([1, 2, 3, 5, 6, 7, -999])

        def feature(past, horizon):
            np.testing.assert_array_equal(past, sample[:4])
            self.assertEqual(horizon, 2)
            return 4

        self.assertEqual(evaluate_window(sample, 4, 2, 2, feature), (1.6, 1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "development prefix"):
            evaluate_window(sample[:6], 5, 2, 2, feature)

    def test_undefined_scale_and_invalid_labels(self):
        feature = lambda past, horizon: 1
        self.assertIsNone(evaluate_window(np.ones(6), 4, 2, 1, feature))
        self.assertEqual(
            evaluate_window(np.array([0.0, 1.0, 2.0, np.nan, 4.0]), 3, 2, 1, feature),
            (1.0, 2.0, 2.0),
        )

    def test_test_suffix_is_not_a_dev_label(self):
        for test_suffix in ([1000, 2000, 3000, 4000], [-1, -2, -3, -4]):
            archive = pa.array([[0, 1, 2, 3, 4, 5, 6, *test_suffix]])
            dev, = daily_dev_prefixes(archive, test_size=4)
            np.testing.assert_array_equal(dev, np.arange(7))
            self.assertEqual(list(rolling_origins(len(dev), 2, 2)), [3, 5])

    def test_m4_uses_train_only_and_final_18_train_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "monthly-train.csv"
            path.write_text("id,series\nM1," + ",".join(map(str, range(54))) + ",,\nM2,0,1,,\n")
            values, attempted, block, split = m4_windows(path)
        self.assertEqual((attempted, block, split["horizon"]), (2, 1, 18))
        np.testing.assert_allclose(values, [[[1, 4 / 3, 4 / 3]]])

    def test_features_ignore_all_values_used_by_each_baseline(self):
        for feature, length, horizon, period, expected in (
            (m4_prior_annual_drift, 36, 18, 12, 12),
            (gift_prior_calendar_change, 1855, 30, 1, 30),
            (fev_prior_four_week_drift, 35, 28, 7, 14),
        ):
            with self.subTest(feature=feature.__name__):
                past = np.arange(length, dtype=float)
                past[-period:] = -1e6
                self.assertEqual(feature(past, horizon), expected)

    def test_moment_estimator_and_paired_blocks(self):
        x = np.arange(1, 25, dtype=float).reshape(12, 2)
        y = x.copy()
        values = np.stack([x, y], axis=-1)
        values[0, 0, 1] = np.nan
        moments = correlation_moments(values)
        self.assertEqual(moments[0, 0], 1)
        self.assertAlmostEqual(correlation(moments.sum(axis=0)), 1)
        np.testing.assert_allclose(bootstrap_correlation(moments, 4, 99), [1, 1])


if __name__ == "__main__":
    unittest.main()
