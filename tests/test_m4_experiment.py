from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import m4_experiment as experiment
from m4_metrics import paired_assessment, point_errors, scores
from screen import seasonal_naive


class M4ExperimentTests(unittest.TestCase):
    def test_rolling_inputs_do_not_include_validation_or_future_labels(self):
        original = np.arange(1.0, 91.0)
        altered = original.copy()
        altered[-18:] = 9999
        x, scale, targets = experiment.rolling_examples([original])
        altered_x, altered_scale, altered_targets = experiment.rolling_examples([altered])
        np.testing.assert_array_equal(x[:, :-1], altered_x[:, :-1])
        np.testing.assert_array_equal(scale[:, :-1], altered_scale[:, :-1])
        np.testing.assert_array_equal(targets[:, :2], altered_targets[:, :2])
        np.testing.assert_array_equal(targets[0, 0], original[36:54])
        np.testing.assert_array_equal(targets[0, 1], original[54:72])
        np.testing.assert_array_equal(targets[0, 2], original[-18:])
        np.testing.assert_array_equal(altered_targets[0, 2], altered[-18:])

    def test_prepare_uses_only_train_data_and_locks_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            train = folder / "train.csv"
            histories = [np.arange(1.0, 101.0), np.arange(101.0, 201.0)]
            train.write_text("id,y\n" + "\n".join(
                f"M{i}," + ",".join(map(str, y)) for i, y in enumerate(histories, 1)
            ))
            baseline = np.stack([
                [
                    np.tile(seasonal_naive(y[:len(y) - offset], 18, 12), (len(experiment.MODELS), 1))
                    for offset in experiment.OFFSETS
                ]
                for y in histories
            ])
            baseline.astype("<f8").tofile(folder / "baselines.bin")
            with (
                patch.object(experiment, "SERIES_COUNT", 2),
                patch.object(experiment, "fetch", return_value=train) as fetch,
                patch.object(experiment, "urlopen", side_effect=AssertionError("Unexpected test access")),
                redirect_stdout(io.StringIO()),
            ):
                experiment.prepare(folder, folder, folder, 1)
            fetch.assert_called_once_with("m4", folder)
            self.assertFalse((folder / "test-opened.json").exists())
            manifest = (folder / "m4-freeze.json").read_bytes()
            self.assertEqual(
                (folder / "m4-freeze.sha256").read_text().split()[0], experiment.digest(manifest)
            )
            self.assertTrue((folder / "locked-input.npz").exists())

    def test_test_read_once_and_only_after_both_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            artifact_path = folder / "locked-input.npz"
            output = folder / "results.json"
            np.savez_compressed(
                artifact_path, ids=["M1", "M2"], scales=[1.0, 2.0],
                predictions=np.full((2, len(experiment.MODELS), 2, 18), 5.0),
            )
            artifact = artifact_path.read_bytes()
            manifest = experiment.json_bytes({
                "source_sha256": experiment.source_hashes(),
                "locked_input_sha256": experiment.digest(artifact),
                "bootstrap_draws": 31,
                "bootstrap_seed": 42,
            })
            manifest_file = folder / "m4-freeze.json"
            (folder / "m4-freeze.sha256").write_text(experiment.digest(manifest) + "\n")
            read_test = Mock(return_value=(
                "id,y\nM2," + ",".join(["7"] * 18) + "\nM1," + ",".join(["6"] * 18)
            ).encode())
            manifest_file.write_bytes(manifest + b" ")
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                experiment.evaluate(folder, folder, output, read_test)
            manifest_file.write_bytes(manifest)
            artifact_path.write_bytes(artifact + b" ")
            with self.assertRaisesRegex(ValueError, "predictions hash mismatch"):
                experiment.evaluate(folder, folder, output, read_test)
            read_test.assert_not_called()
            self.assertFalse((folder / "test-opened.json").exists())
            artifact_path.write_bytes(artifact)
            with redirect_stdout(io.StringIO()):
                experiment.evaluate(folder, folder, output, read_test)
            with self.assertRaises(FileExistsError):
                experiment.evaluate(folder, folder, folder / "alternative.json", read_test)
            read_test.assert_called_once_with()
            self.assertTrue(output.exists())


class M4MetricTests(unittest.TestCase):
    def test_official_aggregation_and_pairing(self):
        errors = point_errors(
            np.array([[4.0, 0.0]]), np.array([[2.0, 0.0]]), np.array([2.0])
        )
        np.testing.assert_allclose(errors, [[100 / 3, 0.5]])
        np.testing.assert_allclose(scores(np.array([2.0, 4.0]), np.array([4.0, 4.0])), [2, 4, 0.75])
        vanilla = np.array([[2.0, 5.0], [3.0, 6.0], [4.0, 7.0]])
        paired = np.stack([vanilla, vanilla / 2], axis=1)[:, None]
        row = paired_assessment(paired, ["Naive2"], 0, 99, 7)["Naive2"]
        self.assertEqual(row["baseline"]["owa"], 1.0)
        self.assertEqual(row["corrected"]["owa"], 0.5)
        self.assertEqual(row["delta_ci_99"]["owa"], [-0.5, -0.5])
        self.assertEqual(row["fraction_improved"], {"smape": 1, "mase": 1, "owa": 1})


if __name__ == "__main__":
    unittest.main()
