import numpy as np


METRICS = ("smape", "mase", "owa")


def point_errors(actual, forecast, scale):
    delta = np.abs(actual - forecast)
    size = np.abs(actual) + np.abs(forecast)
    smape = np.divide(200 * delta, size, out=np.zeros_like(delta), where=size != 0)
    return np.stack([smape.mean(axis=-1), delta.mean(axis=-1) / scale], axis=-1)


def scores(mean_errors, reference):
    return np.concatenate(
        [mean_errors, (mean_errors / reference).mean(axis=-1, keepdims=True)], axis=-1
    )


def named_metrics(values):
    return dict(zip(METRICS, np.asarray(values).tolist()))


def paired_assessment(errors, models, reference_index, draws, seed):
    # Axes: series, model, vanilla/corrected, metric (sMAPE/MASE).
    if not np.isfinite(errors).all():
        raise ValueError("Official test comparison requires finite errors for all series")
    vanilla = errors[:, :, 0]
    corrected = errors[:, :, 1]
    means = errors.mean(axis=0)
    reference = means[reference_index, 0]
    aggregates = scores(means, reference)
    unit_delta = scores(corrected - vanilla, reference)
    intervals = np.empty((draws, len(models), len(METRICS)))
    n = len(errors)
    rng = np.random.default_rng(seed)
    flat = errors.reshape(n, -1)
    for start in range(0, draws, 64):
        batch = min(draws - start, 64)
        indices = rng.integers(0, n, size=(batch, n), dtype=np.int32)
        multiplicities = np.stack([np.bincount(indices_row, minlength=n) for indices_row in indices])
        sample_means = (multiplicities @ flat / n).reshape(batch, *means.shape)
        sample_reference = sample_means[:, reference_index, 0, None, :]
        intervals[start:start + batch] = scores(
            sample_means[:, :, 1] - sample_means[:, :, 0], sample_reference
        )
    low, high = np.quantile(intervals, [0.005, 0.995], axis=0)
    return {
        name: {
            "baseline": named_metrics(aggregates[i, 0]),
            "corrected": named_metrics(aggregates[i, 1]),
            "delta": named_metrics(aggregates[i, 1] - aggregates[i, 0]),
            "delta_ci_99": dict(zip(METRICS, np.stack([low[i], high[i]], axis=-1).tolist())),
            "fraction_improved": named_metrics((unit_delta[:, i] < 0).mean(axis=0)),
            "fraction_tied": named_metrics((unit_delta[:, i] == 0).mean(axis=0)),
        }
        for i, name in enumerate(models)
    }
