# M4 Monthly: a train-only residual check improves sNaive but not Theta

Would you be interested in linking a reproducible residual diagnostic for the
classical Monthly benchmarks? This is not a leaderboard submission or a claim
of a new best model. Its main result is that a correction which helps sNaive
does not transfer to Theta, Naive2 or Com on the official OWA metric.

### Setup

- All 48,000 Monthly series, forecast horizon 18. We reproduced the reference
  R forecasts with `forecast` 8.2. Our unmodified Naive2 (sMAPE 14.427,
  MASE 1.063) and Theta (13.002, 0.970) match the Monthly columns in
  [Evaluation and Ranks.xlsx](https://github.com/Mcompetitions/M4-methods/blob/master/Evaluation%20and%20Ranks.xlsx).
  OWA also matches when computed from the workbook's three-decimal inputs.
- Identical horizon-wise ridge residual model over sNaive, Naive2, Theta and
  Com. Features are four year-over-year summaries available at each origin.
  We chose penalties and correction weights only on the final 18
  observations of the official train series, with candidates fitted on
  earlier cutoffs. We refit on train, including the validation examples
  under fixed hyperparameters. The configuration and prediction hash were
  committed before the test labels were fetched.
- Test OWA always uses *unmodified* Naive2. The intervals are paired 99%
  series-bootstrap intervals for corrected minus baseline OWA.

| Baseline | Original → corrected OWA | Δ OWA [99% CI] | Series improved on fixed-reference OWA contribution |
| --- | ---: | ---: | ---: |
| sNaive | 1.14645 → 0.99458 | −0.15187 [−0.15812, −0.14558] | 64.53% |
| Naive2 | 1.00000 → 1.00394 | +0.00394 [+0.00093, +0.00693] | 49.85% |
| Theta | 0.90651 → 0.91368 | +0.00717 [+0.00543, +0.00885] | 48.02% |
| Com | 0.91993 → 0.94711 | +0.02718 [+0.02515, +0.02922] | 46.73% |

For Theta, MASE decreases from 0.96953 to 0.96571 but sMAPE increases from
13.00226 to 13.26101. Although dev OWA selected a nonzero correction in
every case, the gain on the official test was confined to sNaive. This is
consistent with sNaive missing trend; it is not evidence of a useful
correction beyond the stronger baselines.

Code, leakage tests, frozen manifest and all metric deltas:
<https://github.com/Ibragimm228/m4-blind-spot>.

If a diagnostic link would be useful, is there a preferred place in
M4-methods for external replication studies with negative results?
