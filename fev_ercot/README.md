# fev-bench: ERCOT 1D

Does a cheap residual correction help only Seasonal Naive, or also AutoETS and
AutoTheta? This follow-up to the M4 experiment uses the official
[`ercot_1D` task][task], eight Texas electricity demand zones, with 20
consecutive 28-day rolling test windows and nine quantiles (0.1–0.9).

## Result

**Seasonal Naive improves on all three metrics at the 99% interval level.**
AutoETS and AutoTheta improve on average, but their 99% intervals include
zero on every metric. They are more expressive comparators, not better
vanilla SQL baselines on this particular task.

| Baseline | SQL, original → corrected | MASE, original → corrected | WQL, original → corrected | Task SQL rank, original → corrected |
| --- | ---: | ---: | ---: | ---: |
| Seasonal Naive | 1.33827 → 1.22867 | 1.59877 → 1.46761 | 0.10449 → 0.09499 | 40 → 39 |
| AutoETS | 1.38204 → 1.34073 | 1.59527 → 1.53948 | 0.10275 → 0.09880 | 41 → 41 |
| AutoTheta | 1.41870 → 1.37692 | 1.58019 → 1.52875 | 0.10553 → 0.10194 | 44 → 41 |

| Baseline | Δ SQL [99% CI] | Δ MASE [99% CI] | Δ WQL [99% CI] | SQL improved: windows / window×zone pairs / zones |
| --- | --- | --- | --- | ---: |
| Seasonal Naive | −0.10959 [−0.18543, −0.04395] | −0.13116 [−0.19913, −0.05176] | −0.00950 [−0.01723, −0.00321] | 14/20 / 107/160 / 8/8 |
| AutoETS | −0.04132 [−0.16659, +0.11046] | −0.05579 [−0.22414, +0.19341] | −0.00395 [−0.01580, +0.00982] | 13/20 / 95/160 / 5/8 |
| AutoTheta | −0.04177 [−0.15469, +0.11117] | −0.05145 [−0.21479, +0.19201] | −0.00359 [−0.01435, +0.01013] | 13/20 / 91/160 / 5/8 |

The three original methods reproduce their published SQL, MASE and WQL
within 0.000001. The task ranks compare each variant with the 44 visible
models with matching task settings in the pinned
[fev-bench snapshot][published]. The stricter 23-model comparison using
the original baselines' dataset fingerprint gives 19 → 18, 20 → 20 and
23 → 20 respectively. These are hypothetical ranks on **one task**, not
official positions on the aggregate leaderboard. The best visible task
score was TimesFM-3 at SQL 0.77955.

The manifest was pushed in `1c4e5af` before the holdout was accessed.
SHA-256: `6b7d2cc53cd4d26313a92678d4640358ce49754003bce35401cdc5c4e7f9043d`.
[Full metrics and fractions](results/test.json) ·
[Archived score comparison](results/leaderboard.json) ·
[Issue draft](ISSUE_DRAFT.md)

## Protocol

- Reproduce the [official statistical wrapper][stats] with StatsForecast
  2.0.1, season length 7, and a 1,000-point history cap for the baseline.
  No foundation-model downloads are needed.
- Fit the same horizon-wise ridge model on each baseline's signed point
  residual, scaled by its zone's historical lag-7 absolute error. Four
  past-only features: the change between two older two-week means, the last
  week's difference from the previous three weeks, the latest same-weekday
  change, and the expected seasonal movement from 364/728-day-old analogues.
  Shift the point forecast and all nine quantiles by the same correction;
  this preserves interval widths and order.
- Fit candidates on 80 earlier 28-day windows, then select the penalty and
  strength by SQL on the 20 windows immediately preceding the holdout.
  The grid includes no change. Refit coefficients using all 100 pre-test
  windows at the chosen settings.
- Commit the configuration, coefficients and hashes before accessing test
  targets. The public Parquet contains the full series; preparation uses only
  the pre-test prefix. In the official rolling replay, each history receives
  labels of the **previously completed** window only after that window is
  scored. No test data updates the correction parameters.
- Use fev's [official formulas][metrics]: average over the windows of SQL,
  point MASE, and WQL with epsilon 1. Paired percentile 99% intervals use 9,999
  circular moving-block replicates (blocks of four consecutive windows; the
  eight zones move together). With 20 windows, the intervals are exploratory,
  not evidence of transfer to other datasets or weather regimes.

## Reproduction

From the repository root, using a new directory so the original run remains
unchanged:

```sh
python -m pip install -r fev_ercot/requirements.txt -r fev_ercot/leaderboard-requirements.txt
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover -s fev_ercot/tests -v
python -m fev_ercot.experiment prepare --run-dir data/fev-repro --manifest data/fev-repro/freeze.json
(cd data/fev-repro && sha256sum --check freeze.sha256)
python -m fev_ercot.experiment test --run-dir data/fev-repro --manifest data/fev-repro/freeze.json --output data/fev-repro/test.json
python -m fev_ercot.leaderboard --test data/fev-repro/test.json --output data/fev-repro/leaderboard.json
```

[task]: https://github.com/autogluon/fev/blob/29b66612f057697a5bfc1d36966f269ba1a1f258/benchmarks/fev_bench/tasks.yaml
[stats]: https://github.com/autogluon/fev/blob/f323f6c/models/statsforecast/model.py
[metrics]: https://github.com/autogluon/fev/blob/29b66612f057697a5bfc1d36966f269ba1a1f258/src/fev/metrics.py
[published]: https://github.com/autogluon/fev/tree/29b66612f057697a5bfc1d36966f269ba1a1f258/benchmarks/fev_bench
