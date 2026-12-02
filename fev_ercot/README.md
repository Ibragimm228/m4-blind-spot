# fev-bench: ERCOT 1D

Does a cheap residual correction help only Seasonal Naive, or also AutoETS and
AutoTheta? This follow-up to the M4 experiment uses the official
[`ercot_1D` task][task], eight Texas electricity demand zones, with 20
consecutive 28-day rolling test windows and nine quantiles (0.1–0.9).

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
python -m pip install -r fev_ercot/requirements.txt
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
