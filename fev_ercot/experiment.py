import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import warnings

import numpy as np
import pyarrow.parquet as pq
from statsforecast.models import AutoETS, AutoTheta, SeasonalNaive

from m4_experiment import ALPHAS, STRENGTHS, digest, json_bytes, residual_fit
from screen import daily_dev_prefixes, fetch


H, PERIOD, TEST, DEV, INNER = 28, 7, 20, 20, 80
CONTEXT = 1000
QUANTILES = np.arange(1, 10) / 10
LEVELS = [0, 20, 40, 60, 80]
MODELS = {"Seasonal Naive": SeasonalNaive, "AutoETS": AutoETS, "AutoTheta": AutoTheta}
METRICS = ("SQL", "MASE", "WQL")
DRAWS, SEED, BLOCK = 9999, 164, 4
ROOT = Path(__file__).resolve().parents[1]


def contract_hashes():
    paths = ("fev_ercot/experiment.py", "fev_ercot/requirements.txt", "m4_experiment.py", "screen.py")
    return {p: digest((ROOT / p).read_bytes()) for p in paths}


def pretest_archive(path):
    table = pq.read_table(path, columns=["id", "timestamp", "target"])
    ids = table["id"].to_pylist()
    y = np.stack(list(daily_dev_prefixes(table["target"], H * TEST)))
    dates = [np.asarray(ts.values.slice(0, y.shape[1]), dtype="datetime64[D]") for ts in table["timestamp"]]
    if len(set(ids)) != len(ids) or not all(np.array_equal(x, dates[0]) for x in dates):
        raise ValueError("ERCOT zones must share a single daily grid")
    if not np.all(np.diff(dates[0]) == np.timedelta64(1, "D")) or not np.isfinite(y).all():
        raise ValueError("Incomplete development grid")
    return ids, y


def official_targets(path, ids):
    table = pq.read_table(path, columns=["id", "target"])
    if table["id"].to_pylist() != ids:
        raise ValueError("Unexpected ERCOT IDs")
    return np.stack([
        np.asarray(y.values.slice(len(y) - H * TEST), dtype=float) for y in table["target"]
    ], axis=1).reshape(TEST, H, len(ids)).transpose(0, 2, 1)


def features(y):
    scale = np.abs(y[:, PERIOD:] - y[:, :-PERIOD]).mean(axis=1)
    span = np.arange(H)
    last = y.shape[1]
    annual = np.median(np.stack([
        y[:, last - lag + span] - y[:, last - lag - PERIOD:last - lag].mean(axis=1)[:, None]
        for lag in (364, 728)
    ]), axis=0)
    x = np.stack([
        np.repeat((y[:, -21:-7].mean(axis=1) - y[:, -35:-21].mean(axis=1))[:, None], H, axis=1),
        np.repeat((y[:, -7:].mean(axis=1) - y[:, -28:-7].mean(axis=1))[:, None], H, axis=1),
        (y[:, -7:] - y[:, -14:-7])[:, span % PERIOD],
        annual,
    ], axis=-1)
    return np.clip(x / scale[:, None, None], -4, 4), scale


def baseline_forecast(history, name):
    result = []
    fallback = 0
    for series in history[:, -CONTEXT:]:
        # StatsForecast's fev adapter passes float32 targets and uses seasonal naive as fallback.
        series = series.astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                f = MODELS[name](season_length=PERIOD).forecast(series, h=H, level=LEVELS)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                fallback += 1
                f = SeasonalNaive(season_length=PERIOD).forecast(series, h=H, level=LEVELS)
        suffixes = [f"lo-{int(round(100 - 200 * q))}" if q < 0.5 else f"hi-{int(round(200 * q - 100))}"
                    for q in QUANTILES]
        result.append(np.stack([f["mean"]] + [f[s] for s in suffixes], axis=1))
    out = np.asarray(result, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite {name} predictions")
    return out, fallback


def corrected(pred, x, scale, config):
    if config["strength"] == 0:
        return pred
    weights = np.asarray(config["coefficients"])
    shift = weights[:, 0] + np.einsum("...hf,hf->...h", x, weights[:, 1:])
    return pred + (config["strength"] * scale[..., None] * shift)[..., None]


def score(actual, forecast, scale):
    # The last forecast axis is point prediction, q=.1, ..., q=.9.
    residual = actual[..., None] - forecast[..., 1:]
    loss = 2 * np.abs(residual * ((residual <= 0) - QUANTILES))
    sql = loss.mean(axis=(-2, -1)) / scale
    mase = np.abs(actual - forecast[..., 0]).mean(axis=-1) / scale
    q_loss = loss.mean(axis=(-2, -1))
    magnitude = np.abs(actual).mean(axis=-1)
    wql_zone = q_loss / np.maximum(1, magnitude)
    wql_window = q_loss.mean(axis=-1) / np.maximum(1, magnitude.mean(axis=-1))
    zonal = np.stack([sql, mase, wql_zone], axis=-1)
    return np.stack([sql.mean(axis=-1), mase.mean(axis=-1), wql_window], axis=-1), zonal


def fit(x, units, y, baseline, alpha):
    residual = (y - baseline[..., 0]) / units[..., None]
    return residual_fit(x.reshape(-1, H, x.shape[-1]), residual.reshape(-1, H), alpha).tolist()


def train(prefix):
    starts = range(prefix.shape[1] - H * (INNER + DEV), prefix.shape[1], H)
    x, scale, actual = [], [], []
    for origin in starts:
        fx, unit = features(prefix[:, :origin])
        x.append(fx)
        scale.append(unit)
        actual.append(prefix[:, origin:origin + H])
    x, scale, actual = map(np.stack, (x, scale, actual))
    models = {}
    for name in MODELS:
        forecasts, fallback = zip(*(baseline_forecast(prefix[:, :origin], name) for origin in starts))
        pred = np.stack(forecasts)
        a, u, j = actual[INNER:], scale[INNER:], x[INNER:]
        p = pred[INNER:]
        vanilla = score(a, p, u)[0].mean(axis=0)
        candidates = [{"alpha": None, "strength": 0.0, "dev_metrics": dict(zip(METRICS, vanilla))}]
        for alpha in ALPHAS:
            weights = fit(x[:INNER], scale[:INNER], actual[:INNER], pred[:INNER], alpha)
            for strength in STRENGTHS:
                config = dict(coefficients=weights, strength=strength)
                metric = score(a, corrected(p, j, u, config), u)[0].mean(axis=0)
                candidates.append(dict(alpha=alpha, strength=strength, dev_metrics=dict(zip(METRICS, metric))))
        selected = min(candidates, key=lambda row: row["dev_metrics"]["SQL"])
        coefficients = fit(x, scale, actual, pred, selected["alpha"]) if selected["strength"] else None
        models[name] = {**selected, "coefficients": coefficients, "candidates": candidates,
                        "train_fallback": sum(fallback)}
        print(f"{name}: vanilla dev SQL {vanilla[0]:.6f}; selected {selected}; fallbacks {sum(fallback)}", flush=True)
    return models


def prepare(data_dir, run, manifest):
    if manifest.exists() or manifest.with_suffix(".sha256").exists() or (run / "test-opened.json").exists():
        raise FileExistsError("Use a fresh run directory and manifest")
    path = fetch("fev", data_dir)
    ids, y = pretest_archive(path)
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": contract_hashes(),
        "data_sha256": digest(path.read_bytes()), "prefix_sha256": digest(y.tobytes()), "ids": ids,
        "statsforecast": version("statsforecast"), "dataset": "ercot_1D",
        "horizon": H, "period": PERIOD, "test_windows": TEST, "dev_windows": DEV, "inner_windows": INNER,
        "context": CONTEXT, "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "bootstrap_block": BLOCK,
        "models": train(y),
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(json_bytes(config))
    checksum = digest(manifest.read_bytes())
    manifest.with_suffix(".sha256").write_text(f"{checksum}  {manifest.name}\n")
    print(f"FROZEN {checksum}", flush=True)


def rolling_replay(prefix, targets, models, predictor=baseline_forecast):
    windows, zones, fallback = [], [], {name: 0 for name in models}
    for actual in targets:
        x, u = features(prefix)
        step, zonal = {}, {}
        for name, model in models.items():
            p, count = predictor(prefix, name)
            fallback[name] += count
            original, z_original = score(actual, p, u)
            updated, z_updated = score(actual, corrected(p, x, u, model), u)
            step[name], zonal[name] = np.stack([original, updated]), np.stack([z_original, z_updated])
        windows.append(step)
        zones.append(zonal)
        prefix = np.concatenate([prefix, actual], axis=1)
    return windows, zones, fallback


def summarize(windows, zones, models, draws=DRAWS, seed=SEED, block=BLOCK):
    n = len(windows)
    starts = np.random.default_rng(seed).integers(n, size=(draws, (n + block - 1) // block, 1))
    indices = ((starts + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    summary = {}
    for name in models:
        w = np.stack([row[name] for row in windows])
        z = np.stack([row[name] for row in zones])
        delta, delta_z = w[:, 1] - w[:, 0], z[:, 1] - z[:, 0]
        ci = np.quantile(delta[indices].mean(axis=1), [0.005, 0.995], axis=0).T
        names = lambda x: dict(zip(METRICS, np.asarray(x).tolist()))
        summary[name] = dict(
            baseline=names(w[:, 0].mean(axis=0)), corrected=names(w[:, 1].mean(axis=0)),
            delta=names(delta.mean(axis=0)), delta_ci_99=names(ci),
            windows_improved=names((delta < 0).mean(axis=0)),
            zone_windows_improved=names((delta_z < 0).mean(axis=(0, 1))),
            zones_improved=names((delta_z.mean(axis=0) < 0).mean(axis=0)),
        )
    return summary


def evaluate(data_dir, run, manifest, output, read_targets=official_targets):
    raw = manifest.read_bytes()
    checksum = manifest.with_suffix(".sha256").read_text().split()[0]
    if digest(raw) != checksum:
        raise ValueError("Freeze hash mismatch")
    config = json.loads(raw)
    if (config["source_sha256"] != contract_hashes()
            or config["statsforecast"] != version("statsforecast")):
        raise ValueError("Source or dependency changed since freeze")
    path = fetch("fev", data_dir)
    ids, prefix = pretest_archive(path)
    if ids != config["ids"] or digest(prefix.tobytes()) != config["prefix_sha256"]:
        raise ValueError("Frozen data prefix mismatch")
    if output.exists():
        raise FileExistsError("Test output already exists")
    run.mkdir(parents=True, exist_ok=True)
    opened = {"freeze_sha256": checksum, "opened_utc": datetime.now(timezone.utc).isoformat()}
    with (run / "test-opened.json").open("xb") as stamp:
        stamp.write(json_bytes(opened))
    targets = read_targets(path, ids)
    if targets.shape != (TEST, len(ids), H) or not np.isfinite(targets).all():
        raise ValueError("Unexpected ERCOT holdout shape or missing values")
    windows, zones, fallback = rolling_replay(prefix, targets, config["models"])
    result = {
        "holdout_opened": opened, "zones": ids, "windows": TEST,
        "test_sha256": digest(targets.tobytes()), "test_fallback": fallback,
        "models": summarize(windows, zones, config["models"]),
        "bootstrap": {"draws": DRAWS, "seed": SEED, "block": BLOCK},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(json_bytes(result))
    for name, row in result["models"].items():
        print(f"{name}: {row['baseline']} -> {row['corrected']}; fallbacks {fallback[name]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="FEV-bench ERCOT 1D frozen rolling evaluation")
    parser.add_argument("stage", choices=("prepare", "test"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, default=Path("data/fev-run"))
    parser.add_argument("--manifest", type=Path, default=Path("fev_ercot/results/freeze.json"))
    parser.add_argument("--output", type=Path, default=Path("fev_ercot/results/test.json"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data_dir, args.run_dir, args.manifest)
    else:
        evaluate(args.data_dir, args.run_dir, args.manifest, args.output)


if __name__ == "__main__":
    main()
