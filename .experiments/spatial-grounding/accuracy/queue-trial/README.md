# Offline queue evaluation

From accuracy/ with the project benchmark environment, fresh output paths only:
1. Run queue_trial.py for the side-by-side grouping baseline and negative controls.
2. Run queue_runs.py queue_evidence to recompute checks on the new memberships; do not reuse the original direct-checks.csv. Keep direct.csv paired with its source run.
3. Run ../calibration/network_reports.py network_export --offline-checks queue-trial/direct.csv 330. Writes ../network-pass/330/map-offline; the regular map is not replaced.
4. Run queue_runs.py queue_validation for hidden-edges.csv, extent.csv and extent.mp4.

Queue CSV: span_m measures centres. visible_m remains subject to the existing checks. estimated_m measures geometry separately, including 41 speed conflicts and 13 incomplete motion checks; never coalesce this into visible_m. See test, motion_dispute and edge_basis. The geometry estimate is CSV only. A bracket requires a continuous queued piece in one band, each supporting view within half a second and offsets agreeing within 15%. No centre is synthesized. GeoJSON retains the existing visible-end policy.

337 offline groups vs 236 original; 143 vs 149 with visible_m. These are not paired populations. Offline dwell uses future observations and the 1.25 m motorcycle clearance is a development choice. 185 direct and 11 bracketed geometric spans; 107 lack edges and 34 cross survey limits. Seven negative instants produced no groups.

Four lane snapshots from one previously seen event: mean absolute length discrepancy against visual extent 515 px original centres, 283 regrouped centres, 154 estimated ends. All four still short. This compares image lengths, not endpoint locations or surveyed metre accuracy. Direct offsets at 39 of 42 image marks averaged 2.64 rectified pixels absolute error. With each measured offset hidden in turn, 1352/1673 could be estimated (95th percentile discrepancy 0.109 model metres, maximum 1.327); those are comparisons to other algorithm measurements, not ground truth. The 21 recovered image marks averaged 2.89 rectified pixels absolute error.

Keep opt-in until independently annotated positive recordings validate membership, false queues, and endpoint accuracy. No real-time claim.

## Temporal comparisons

From accuracy/ use the benchmark interpreter and a fresh output directory.
These historical trials require the private calibration inputs, tracks, visual
marks, bounded map tables and (for videos) original Intersection recording.

| Earlier runner | Replacement |
| --- | --- |
| wait_eval.py | `python temporal_trial.py waiting evaluate --output queue-trial/run1` |
| wait_video.py | `python temporal_trial.py waiting video --output queue-trial/run1` |
| zero_eval.py | `python temporal_trial.py zero evaluate --output queue-trial/run1` |
| zero_review.py | `python temporal_trial.py zero video --output queue-trial/run1` |

Evaluate before rendering. Waiting compares against bounded-1 on outer marks,
allowing four trailing samples to change in the prefix test. Its video checks
identity-only replay against that baseline. Zero compares against bounded-0,
requires immediate availability, and includes interior marks with the original
reviewed exclusion. Do not compare aggregate scores as if the labels were identical.
Both keep the original negative controls and use 40-pixel assignment gating.
See [lag](lag.md) and [intersection](intersection.md) for the study context.
