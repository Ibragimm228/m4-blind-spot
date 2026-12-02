import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


M4_ROOT = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/6c1067e5a57161249b17289a565178dc7a3fb3ca/"
GIFT_ROOT = "https://huggingface.co/datasets/Salesforce/GiftEval/resolve/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0/"
FEV_ROOT = "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/d3e7e720f4158eab03ebcb021f1cce779cd92acc/"
SOURCES = {
    "m4": (
        "m4_monthly_train.csv",
        M4_ROOT + "Dataset/Train/Monthly-train.csv",
        "63aaa56198b4a22279a2fec541f56921f3bed6d8e0f84e550206df9276f2e9b9",
    ),
    "gift": (
        "gift_saugeen_daily.arrow",
        GIFT_ROOT + "saugeenday/D/data-00000-of-00001.arrow",
        "94d1adf6571e606c8d22784253335b38cb23854983b9c374d04285a233f8d0e7",
    ),
    "fev": (
        "fev_ercot_daily.parquet",
        FEV_ROOT + "ercot/1D/train-00000-of-00001.parquet",
        "baf5391e56bb971f1eb40d7580f233f518837889fbae76afbb48804f3e7366bc",
    ),
}


def fetch(name, data_dir):
    filename, url, expected = SOURCES[name]
    path = data_dir / filename
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response, path.with_suffix(".part").open("wb") as out:
            shutil.copyfileobj(response, out)
        path.with_suffix(".part").replace(path)
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Download checksum mismatch: {path}; remove it and retry.")
    return path


def seasonal_naive(history, horizon, period):
    if len(history) < period:
        raise ValueError("History shorter than one season")
    return np.resize(history[-period:], horizon)


def m4_prior_annual_drift(history, horizon):
    return np.mean(history[-24:-12] - history[-36:-24])


def gift_prior_calendar_change(history, horizon):
    # Approximate same calendar phase in previous years; neither side uses the last observation.
    changes = []
    for years_back in range(1, 6):
        at = len(history) - 365 * years_back
        changes.append(np.mean(history[at:at + horizon]) - np.mean(history[at - horizon:at]))
    return np.median(changes)


def fev_prior_four_week_drift(history, horizon):
    return np.mean(history[-21:-7]) - np.mean(history[-35:-21])


def evaluate_window(dev, origin, horizon, period, feature):
    if origin < 0 or origin + horizon > len(dev):
        raise ValueError("Window exceeds the development prefix")
    past = dev[:origin]
    future = dev[origin:origin + horizon]
    forecast = seasonal_naive(past, horizon, period)
    scale = np.nanmean(np.abs(past[period:] - past[:-period]))
    x = feature(past, horizon) / scale if scale > 0 else np.nan
    residual = (future - forecast) / scale if scale > 0 else np.full(horizon, np.nan)
    valid = np.isfinite(residual)
    if not (np.isfinite(x) and valid.any()):
        return None
    return x, residual[valid].mean(), np.abs(residual[valid]).mean()


def load_m4(path):
    with path.open(newline="") as source:
        rows = csv.reader(source)
        next(rows)
        for _, *row in rows:
            while row and not row[-1]:
                row.pop()
            yield np.asarray(row, dtype=float)


def daily_dev_prefixes(targets, test_size):
    for full in targets:
        dev_length = len(full) - test_size
        if dev_length <= 0:
            raise ValueError("No observations before official test windows")
        yield np.asarray(full.values.slice(0, dev_length), dtype=float)


def rolling_origins(dev_length, min_history, horizon):
    first = dev_length - ((dev_length - min_history) // horizon) * horizon
    return range(first, dev_length, horizon) if dev_length >= min_history else range(0)


def m4_windows(path):
    results = []
    attempted = 0
    for dev in load_m4(path):
        attempted += 1
        if len(dev) >= 36 + 18:
            window = evaluate_window(dev, len(dev) - 18, 18, 12, m4_prior_annual_drift)
            if window is not None:
                results.append(window)
    values = np.asarray(results)[:, None, :]
    return values, attempted, 1, {"horizon": 18, "period": 12, "min_history": 36}


def daily_windows(name, path):
    if name == "gift":
        with pa.ipc.open_stream(path) as source:
            targets = source.read_all()["target"]
        horizon, period = 30, 1
        test_windows = min(20, max(1, math.ceil(0.1 * min(map(len, targets)) / horizon)))
        min_history = 5 * 365 + horizon
        feature = gift_prior_calendar_change
    elif name == "fev":
        table = pq.read_table(path, columns=["target", "timestamp"])
        targets = table["target"]
        horizon, period, test_windows = 28, 7, 20
        min_history = 35
        feature = fev_prior_four_week_drift
        dev_length = len(targets[0]) - test_windows * horizon
        dates = np.asarray(table["timestamp"][0].values.slice(0, dev_length), dtype="datetime64[D]")
        if len(dates) != dev_length or not np.all(np.diff(dates) == np.timedelta64(1, "D")):
            raise ValueError("ERCOT must have a daily grid")
        for ts in table["timestamp"]:
            prefix_dates = np.asarray(ts.values.slice(0, dev_length), dtype="datetime64[D]")
            if not np.array_equal(prefix_dates, dates):
                raise ValueError("ERCOT zones must share a daily grid for joint resampling")
    else:
        raise ValueError(name)
    devs = list(daily_dev_prefixes(targets, horizon * test_windows))
    if len(set(map(len, devs))) != 1:
        raise ValueError("Expected equal-length series for aligned windows")
    origins = rolling_origins(len(devs[0]), min_history, horizon)
    values = np.full((len(origins), len(devs), 3), np.nan)
    for i, origin in enumerate(origins):
        for j, dev in enumerate(devs):
            window = evaluate_window(dev, origin, horizon, period, feature)
            if window is not None:
                values[i, j] = window
    return values, len(origins) * len(devs), round(365 / horizon), {
        "horizon": horizon, "period": period, "min_history": min_history,
        "reserve_test_windows": test_windows, "pre_test_observations": len(devs[0]),
    }


def correlation_moments(values):
    x, y = np.moveaxis(np.arcsinh(values[..., :2]), -1, 0)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(valid, x, 0), np.where(valid, y, 0)
    return np.stack([valid, x, y, x * x, y * y, x * y], axis=-1).sum(axis=1)


def correlation(totals):
    n, sx, sy, sxx, syy, sxy = np.moveaxis(totals, -1, 0)
    return (sxy - sx * sy / n) / np.sqrt((sxx - sx**2 / n) * (syy - sy**2 / n))


def bootstrap_correlation(moments, block, draws, seed=42):
    n = len(moments)
    if not 1 <= block <= n:
        raise ValueError("Invalid bootstrap block length")
    rng = np.random.default_rng(seed)
    result = np.empty(draws)
    batch = max(1, min(64, 1_000_000 // n))
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        # Circular moving blocks keep consecutive origins and every zone together.
        starts = rng.integers(n, size=(size, math.ceil(n / block), 1))
        indices = ((starts + np.arange(block)) % n).reshape(size, -1)[:, :n]
        result[start:start + size] = correlation(moments[indices].sum(axis=1))
    if not np.isfinite(result).all():
        raise ValueError("Undefined correlation in bootstrap replicate")
    return np.quantile(result, [0.005, 0.995]).tolist()


def summarize(values, attempted, block, split, draws):
    moments = correlation_moments(values)
    x, y, mase = np.moveaxis(values, -1, 0)
    r = correlation(moments.sum(axis=0))
    ci = bootstrap_correlation(moments, block, draws)
    return {
        "split": split, "objects_attempted": attempted, "objects_scored": int(np.isfinite(mase).sum()),
        "resampling_units": len(values), "block_length": block,
        "baseline_dev_mase": float(np.nanmean(mase)), "correlation": float(r),
        "correlation_ci_99": ci, "positive_signal": ci[0] > 0,
        "mean_scaled_bias_when_feature_negative": float(y[x < 0].mean()),
        "mean_scaled_bias_when_feature_positive": float(y[x > 0].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Screen causal residual features on development data only")
    parser.add_argument("benchmarks", metavar="{m4,gift,fev}", nargs="*")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if set(args.benchmarks) - SOURCES.keys():
        parser.error("benchmarks must be m4, gift or fev")
    draws = 4999
    for name in args.benchmarks or SOURCES:
        path = fetch(name, args.data_dir)
        windows = m4_windows(path) if name == "m4" else daily_windows(name, path)
        result = summarize(*windows, draws)
        result["bootstrap_draws"] = draws
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"{name}: n={result['objects_scored']}/{result['objects_attempted']}, "
              f"dev MASE={result['baseline_dev_mase']:.4f}, "
              f"r={result['correlation']:.4f}, 99% CI={result['correlation_ci_99']}")


if __name__ == "__main__":
    main()
