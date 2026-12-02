# ERCOT 1D: a dev-tuned residual shift over fev-bench statistical baselines

Would an example of evaluating an inexpensive residual correction on a single
task be useful in the fev documentation? This is a task-level replication
study, not a submission to the aggregate fev-bench leaderboard.

We use the official `ercot_1D` task (8 ERCOT zones, 20 rolling 28-day windows,
quantiles 0.1–0.9) and reproduce the StatsForecast 2.0.1 Seasonal Naive, AutoETS
and AutoTheta wrappers. The same four-feature model estimates a location shift
from history at each horizon; it shifts all quantiles and the point forecast
without changing interval widths. The penalty and shift strength are chosen
only on the 20 pre-test development windows. The frozen manifest predates any
test-target access, and the forecast for each test window can use observations
only from completed windows.

The main score is SQL, with MASE and WQL reported separately. The uncertainty
analysis uses paired 99% intervals with moving blocks of four consecutive
windows and keeps all eight zones together. With only one dataset and 20
windows, task-specific results should not be read as evidence of benchmark-wide
improvement. We compare task SQL with the archived published scores without
implying a new overall leaderboard rank.

| Baseline | Original → corrected SQL | Δ SQL [paired 99% CI] | Windows improved |
| --- | ---: | ---: | ---: |
| Seasonal Naive | 1.33827 → 1.22867 | −0.10959 [−0.18543, −0.04395] | 14/20 |
| AutoETS | 1.38204 → 1.34073 | −0.04132 [−0.16659, +0.11046] | 13/20 |
| AutoTheta | 1.41870 → 1.37692 | −0.04177 [−0.15469, +0.11117] | 13/20 |

The original methods match the archived SQL, MASE and WQL within 0.000001.
The 99% intervals exclude zero for Seasonal Naive on all three metrics, but
not for AutoETS or AutoTheta. No benchmark-wide performance claim is made.

Code, frozen settings, leakage checks and results:
<https://github.com/Ibragimm228/m4-blind-spot/tree/main/fev_ercot>.

If this is useful, is there a preferred place for links to reproducible
single-task calibration examples or replication reports?
