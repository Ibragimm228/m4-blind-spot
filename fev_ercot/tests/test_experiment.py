import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from fev_ercot import experiment as exp


class ERCOTTests(unittest.TestCase):
    def test_sql_mase_and_wql_aggregate_like_fev(self):
        actual = np.array([[10.0], [100.0]])
        forecast = np.broadcast_to(np.array([[[8.0]], [[110.0]]]), (2, 1, 10))
        aggregate, zonal = exp.score(actual, forecast, np.array([2.0, 5.0]))
        np.testing.assert_allclose(aggregate, [1.5, 1.5, 12 / 110])
        np.testing.assert_allclose(zonal, [[1, 1, 0.2], [2, 2, 0.1]])

    def test_shift_preserves_quantile_width_and_order(self):
        x = np.zeros((2, exp.H, 4))
        prediction = np.tile(np.arange(10), (2, exp.H, 1))
        weights = np.zeros((exp.H, 5))
        weights[:, 0] = 1
        config = {"coefficients": weights, "strength": 0.5}
        adjusted = exp.corrected(prediction, x, np.array([2.0, 4.0]), config)
        np.testing.assert_array_equal(adjusted[0] - prediction[0], 1)
        np.testing.assert_array_equal(adjusted[1] - prediction[1], 2)
        np.testing.assert_array_equal(np.diff(adjusted), np.diff(prediction))

    def test_replay_passes_only_past_windows_to_forecaster(self):
        history = np.arange(1.0, 1001.0).reshape(1, -1)
        first = np.full((1, exp.H), 2000.0)
        future = np.full((1, exp.H), 3000.0)
        snapshots = []

        def predictor(past, name):
            snapshots.append(past.copy())
            return np.broadcast_to(past[:, -1, None, None], (1, exp.H, 10)), 0

        exp.rolling_replay(
            history, np.stack([first, future]), {"test": {"strength": 0}}, predictor
        )
        np.testing.assert_array_equal(snapshots[0], history)
        np.testing.assert_array_equal(snapshots[1], np.concatenate([history, first], axis=1))

    def test_no_test_read_before_freeze_and_no_second_test_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            manifest = folder / "freeze.json"
            ids = ["ZONE"]
            prefix = np.arange(1.0, 1001.0).reshape(1, -1)
            raw = exp.json_bytes({
                "source_sha256": exp.contract_hashes(),
                "statsforecast": exp.version("statsforecast"),
                "ids": ids, "prefix_sha256": exp.digest(prefix.tobytes()),
                "models": {"Seasonal Naive": {"strength": 0}},
            })
            manifest.with_suffix(".sha256").write_text(exp.digest(raw) + "\n")
            held_out = Mock(return_value=np.full((exp.TEST, 1, exp.H), 1010.0))
            with (
                patch.object(exp, "fetch", return_value=folder / "placeholder") as fetch,
                patch.object(exp, "pretest_archive", return_value=(ids, prefix)),
                redirect_stdout(io.StringIO()),
            ):
                manifest.write_bytes(raw + b" ")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    exp.evaluate(folder, folder, manifest, folder / "test.json", held_out)
                held_out.assert_not_called()
                fetch.assert_not_called()
                manifest.write_bytes(raw)
                exp.evaluate(folder, folder, manifest, folder / "test.json", held_out)
                with self.assertRaises(FileExistsError):
                    exp.evaluate(folder, folder, manifest, folder / "other.json", held_out)
                held_out.assert_called_once()


if __name__ == "__main__":
    unittest.main()
