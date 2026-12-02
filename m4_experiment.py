import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import numpy as np

from m4_metrics import named_metrics, paired_assessment, point_errors, scores
from screen import M4_ROOT, fetch


HORIZON = 18
PERIOD = 12
MIN_HISTORY = 36
OFFSETS = (54, 36, 18, 0)
MODELS = ("SNaive", "Naive2", "Theta", "Comb")
FEATURES = ("annual_drift", "recent_yoy", "phase_yoy", "last_yoy_surprise")
ALPHAS = (0.001, 0.01, 0.1, 1.0)
STRENGTHS = (0.125, 0.25, 0.5, 1.0)
FEATURE_CLIP = 4
TARGET_CLIP = 6
BOOTSTRAP_DRAWS = 9999
SEED = 52401
SERIES_COUNT = 48000
FILES = ("m4_experiment.py", "m4_metrics.py", "m4_baselines.R", "screen.py", "requirements.txt")
ROOT = Path(__file__).resolve().parent
TEST_URL = M4_ROOT + "Dataset/Test/Monthly-test.csv"
FORECAST_LIBRARY = "forecast 8.2"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_hashes():
    return {f: digest((ROOT / f).read_bytes()) for f in FILES}


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def monthly_rows(source):
    rows = csv.reader(source)
    next(rows)
    for item, *fields in rows:
        while fields and not fields[-1]:
            fields.pop()
        values = np.asarray(fields, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite input in {item}")
        yield item, values


def causal_features(history):
    seasonal_difference = history[PERIOD:] - history[:-PERIOD]
    scale = np.abs(seasonal_difference).mean()
    if len(history) < MIN_HISTORY or scale <= 0:
        return scale, np.full((HORIZON, len(FEATURES)), np.nan)
    latest_yoy = seasonal_difference[-PERIOD:]
    raw = np.column_stack([
        np.repeat(seasonal_difference[-24:-12].mean(), HORIZON),
        np.repeat(latest_yoy[-3:].mean(), HORIZON),
        np.resize(latest_yoy, HORIZON),
        np.repeat(latest_yoy[-1] - latest_yoy[-4:-1].mean(), HORIZON),
    ])
    return scale, np.clip(raw / scale, -FEATURE_CLIP, FEATURE_CLIP)


def rolling_examples(histories):
    n = len(histories)
    features = np.full((n, len(OFFSETS), HORIZON, len(FEATURES)), np.nan)
    scales = np.full((n, len(OFFSETS)), np.nan)
    targets = np.full((n, len(OFFSETS) - 1, HORIZON), np.nan)
    for i, series in enumerate(histories):
        for j, offset in enumerate(OFFSETS):
            origin = len(series) - offset
            if origin < MIN_HISTORY:
                continue
            scales[i, j], features[i, j] = causal_features(series[:origin])
            if offset:
                targets[i, j] = series[origin:origin + HORIZON]
    return features, scales, targets


def residual_fit(features, scaled_residual, alpha):
    x = np.concatenate((np.ones((*features.shape[:2], 1)), features), axis=-1)
    y = np.clip(scaled_residual, -TARGET_CLIP, TARGET_CLIP)
    gram = np.einsum("nhf,nhg->hfg", x, x) / len(x)
    moment = np.einsum("nhf,nh->hf", x, y) / len(x)
    penalty = np.eye(x.shape[-1]) * alpha
    penalty[0, 0] = 0
    return np.linalg.solve(gram + penalty, moment[..., None])[..., 0]


def corrected_forecast(baseline, features, scales, coeff, strength):
    if strength == 0:
        return baseline.copy()
    shift = coeff[:, 0] + np.einsum("nhf,hf->nh", features, coeff[:, 1:])
    result = np.maximum(baseline + strength * scales[:, None] * shift, 0)
    return np.where(np.isfinite(shift), result, baseline)


def tune_and_refit(features, scales, targets, forecasts):
    history_ok = np.isfinite(features).all(axis=(2, 3))
    inner = history_ok[:, :2]
    dev = history_ok[:, 2]
    all_train = history_ok[:, :-1]
    dev_x, dev_scale, dev_y = features[dev, 2], scales[dev, 2], targets[dev, 2]
    reference = point_errors(dev_y, forecasts[dev, 2, MODELS.index("Naive2")], dev_scale).mean(axis=0)
    final = []
    configurations = {}
    for index, name in enumerate(MODELS):
        baseline = forecasts[:, :, index, :]
        dev_base = baseline[dev, 2]
        search = []
        initial = scores(point_errors(dev_y, dev_base, dev_scale).mean(axis=0), reference)
        search.append({"alpha": None, "strength": 0.0, "dev": named_metrics(initial)})
        inner_x = features[:, :2][inner]
        inner_y = (targets[:, :2][inner] - baseline[:, :2][inner]) / scales[:, :2][inner, None]
        for alpha in ALPHAS:
            weight = residual_fit(inner_x, inner_y, alpha)
            for strength in STRENGTHS:
                pred = corrected_forecast(dev_base, dev_x, dev_scale, weight, strength)
                dev_score = scores(point_errors(dev_y, pred, dev_scale).mean(axis=0), reference)
                search.append({"alpha": alpha, "strength": strength, "dev": named_metrics(dev_score)})
        chosen = min(search, key=lambda candidate: candidate["dev"]["owa"])
        coeff = None
        if chosen["strength"]:
            x_train = features[:, :-1][all_train]
            y_train = (targets[all_train] - baseline[:, :-1][all_train]) / scales[:, :-1][all_train, None]
            coeff = residual_fit(x_train, y_train, chosen["alpha"])
        updated = corrected_forecast(baseline[:, -1], features[:, -1], scales[:, -1], coeff, chosen["strength"])
        configurations[name] = {
            "selected": chosen, "candidates": search,
            "final_coefficients": coeff.tolist() if coeff is not None else None,
        }
        final.append(np.stack([baseline[:, -1], updated], axis=1))
    return np.stack(final, axis=1), configurations, dict(
        inner_examples=int(inner.sum()), dev_series=int(dev.sum()), final_examples=int(all_train.sum()),
    )


def prepare(run_dir, data_dir, manifest_dir, workers):
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "m4-freeze.json"
    stamp = manifest_dir / "m4-freeze.sha256"
    if manifest.exists() or stamp.exists() or (run_dir / "test-opened.json").exists():
        raise FileExistsError("Use an empty manifest directory and a run without test access")
    run_dir.mkdir(parents=True, exist_ok=True)
    path = fetch("m4", data_dir)
    cache = run_dir / "baselines.bin"
    if not cache.exists():
        part = cache.with_suffix(".part")
        subprocess.run(["Rscript", ROOT / "m4_baselines.R", path, part, str(workers)], check=True)
        part.replace(cache)
    with path.open(newline="") as source:
        ids, histories = zip(*monthly_rows(source))
    if len(ids) != SERIES_COUNT or len(set(ids)) != SERIES_COUNT:
        raise ValueError("Expected 48,000 unique M4 Monthly train series")
    inputs = rolling_examples(histories)
    forecasts = np.fromfile(cache, dtype="<f8").reshape(len(ids), len(OFFSETS), len(MODELS), HORIZON)
    predicted, configurations, counts = tune_and_refit(*inputs, forecasts)
    scales = inputs[1][:, -1]
    if not (np.isfinite(predicted).all() and np.isfinite(scales).all() and (scales > 0).all()):
        raise ValueError("Non-finite final forecasts or undefined scale")
    locked = run_dir / "locked-input.npz"
    np.savez_compressed(locked, ids=np.asarray(ids), predictions=predicted, scales=scales)
    config = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": source_hashes(),
        "train_sha256": digest(path.read_bytes()),
        "baseline_cache_sha256": digest(cache.read_bytes()),
        "locked_input_sha256": digest(locked.read_bytes()),
        "baseline_library": FORECAST_LIBRARY,
        "test_url": TEST_URL,
        "series_count": len(ids),
        "horizon": HORIZON, "period": PERIOD, "min_history": MIN_HISTORY,
        "origins_months_before_train_end": OFFSETS,
        "features": FEATURES, "feature_clip": FEATURE_CLIP, "target_clip": TARGET_CLIP,
        "selection": "minimum dev OWA, ties favor the first candidate (vanilla first)",
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": SEED,
        "counts": counts, "models": configurations,
    }
    manifest.write_bytes(json_bytes(config))
    stamp.write_text(f"{digest(manifest.read_bytes())}  {manifest.name}\n")
    print(f"FROZEN {stamp.read_text().strip()}")
    for name, details in configurations.items():
        print(f"{name}: {details['selected']}")
    print(f"examples: {counts}")


def download_test():
    with urlopen(TEST_URL, timeout=60) as stream:
        return stream.read()


def evaluate(run_dir, manifest_dir, output, read_test=download_test):
    manifest_path = manifest_dir / "m4-freeze.json"
    manifest = manifest_path.read_bytes()
    expected = (manifest_dir / "m4-freeze.sha256").read_text().split()[0]
    if digest(manifest) != expected:
        raise ValueError("Freeze manifest hash mismatch")
    config = json.loads(manifest)
    if config["source_sha256"] != source_hashes():
        raise ValueError("Source changed after freeze")
    artifact = (run_dir / "locked-input.npz").read_bytes()
    if digest(artifact) != config["locked_input_sha256"]:
        raise ValueError("Locked predictions hash mismatch")
    with np.load(io.BytesIO(artifact), allow_pickle=False) as data:
        ids, forecasts, scales = (data[key] for key in ("ids", "predictions", "scales"))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Official result already exists")
    with (run_dir / "test-opened.json").open("x") as stamp:
        stamp.write(json_bytes({
            "freeze_sha256": expected, "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        }).decode())
    raw_test = read_test()
    rows = list(monthly_rows(io.StringIO(raw_test.decode())))
    test = dict(rows)
    if len(rows) != len(test) or set(test) != set(ids) or any(len(y) != HORIZON for y in test.values()):
        raise ValueError("Official test IDs or horizon do not match locked forecasts")
    actual = np.stack([test[item] for item in ids])
    errors = point_errors(actual[:, None, None, :], forecasts, scales[:, None, None])
    result = {
        "freeze_sha256": expected, "test_sha256": digest(raw_test), "series_count": len(ids),
        "test_opened": json.loads((run_dir / "test-opened.json").read_text()),
        "bootstrap_draws": config["bootstrap_draws"], "bootstrap_seed": config["bootstrap_seed"],
        "models": paired_assessment(
            errors, MODELS, MODELS.index("Naive2"), config["bootstrap_draws"], config["bootstrap_seed"]
        ),
    }
    output.write_bytes(json_bytes(result))
    for name, row in result["models"].items():
        print(f"{name}: {row['baseline']} -> {row['corrected']}")


def main():
    parser = argparse.ArgumentParser(description="Freeze and open the M4 Monthly experiment")
    parser.add_argument("stage", choices=("prepare", "test"))
    parser.add_argument("--run-dir", type=Path, default=Path("data/m4-run"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/m4-test.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.run_dir, args.data_dir, args.manifest_dir, args.workers)
    else:
        evaluate(args.run_dir, args.manifest_dir, args.output)


if __name__ == "__main__":
    main()
