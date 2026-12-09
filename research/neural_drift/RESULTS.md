# NEURAL-01: synthetic research checkpoint

Date: 2026-12-09. Branch: research/neural-drift-compensation.
Evidence: operator-provided Mac execution logs; raw CSV and JSON artifacts remain on the operator's Mac and were not independently inspected. No learned correction has been integrated into the estimator.

## Results

All ATE figures are means of per-route position RMSE, common initial pose alignment (no fitted trajectory alignment). Distances are in metres. The frozen-increment experiments are open-loop learned correction experiments, not corrected-map or closed-loop estimator qualification.

| Experiment | Control | Candidate | Outcome |
|---|---|---|---|
| Adaptive, varied synthetic motion, seeds 16001..16024 | b | adaptive Ridge / GRU | Mean ATE improved in both test groups; exploratory |
| Matched classical comparison, 17001..17024 | b | rank / obs-diag / obs-project | Overall ATE 1.2226 / 1.2226 / 1.2226 / 1.2225; no material benefit in these scenarios |
| Frozen adaptive models, 17019..17024 | b | Ridge / GRU | Mean ATE improved, but 22/90 and 26/90 material regressions; FAIL |
| Directional projection, same seeds | b | Ridge / GRU | 16/90 and 15/90 material regressions; FAIL |
| Physical reference shifts, same seeds | b | IMU prediction / constant velocity | No reduction in mean ATE |
| Initial truth-assisted orientation and gravity, same seeds | b | gravity-oracle / gravity-static | Mean ATE improved in full estimator with map feedback; not qualification |

Gravity ablation on 90 routes: baseline ATE 1.0175, P95 3.8315; gravity-oracle .5275, P95 2.0526; gravity-static .6191, P95 2.4437. Static mode had 14/90 material regressions. Calibration uses a separate simulated known-stationary window of 400 samples and is not a continuous stop-to-motion trajectory. Gravity initialization is a candidate classical improvement, not a qualified production change.

### Residual learning on calibrated baseline (dd62ac1)

Seeds 18001..18024: 14 training, 4 validation, 6 test. Test groups 72 motion and 18 geometry routes. Geometry families have been inspected in earlier experiments; fresh seeds do not establish independent real-world generalization. Frozen model SHA256: 9e95e8acbb5bf15c237e5091bd4edf66db0eb420bd6d0936fe8c68e31bfcb9c3 (reported by operator).

| Model | Motion ATE | Motion P95 | Geometry ATE | Geometry P95 | Regressions vs calibrated (motion/geometry) |
|---|---:|---:|---:|---:|---:|
| b | 1.0391 | 4.2205 | 1.5425 | 3.5718 | 25/14 |
| gravity-static | .7161 | 4.1408 | .5846 | 1.1908 | 0/0 |
| ridge_old | .8080 | 4.1408 | 1.0935 | 2.0859 | 16/11 |
| ridge_rich | 1.8540 | 14.9304 | .9096 | 1.6479 | 16/11 |
| gru_step | .7637 | 4.1408 | .7642 | 1.1625 | 17/10 |
| gru_sequence | .7583 | 4.1408 | .7428 | 1.1339 | 18/10 |

All four learned candidates FAIL. Predeclared material regression tolerance is max(0.02 m, 5% of reference ATE). The sequence model does slightly better than the step model on mean ATE but does not beat the calibrated control. Validation loss rises from 4.1556 at epoch 1 to 8.7420 at epoch 30 for sequence model. The best-validation weights were saved; poor held-out performance remains. The rich Ridge has plane mean ATE 15.3044 m versus .9571 m calibrated. Parallel geometry remains a major classical failure case (4.6442 m calibrated on this test motion group).

Interpretation: earlier improvements are consistent with learning some systematic errors of the uncalibrated estimator; this is a hypothesis, not proof of the learned mechanism. Improving the classical baseline exposes the lack of demonstrated incremental benefit from these learned models. No evidence that this approach prevents all drift, replaces loop closure, or works on real data.

## Decision and next gate

Stop tuning the scalar gate and retraining these same models on variations of the same generator. Keep the results and experimental weights; do not merge learned correction into main, ESKF, or map integration.

Before another learned experiment:
1. Inventory available real timestamped LiDAR + IMU sequences and independent reference poses (not a trajectory produced by FAST-LIVO2, OUR-LIO, or the evaluated map).
2. Record coordinate frame conventions, sensor calibration/extrinsics, clock synchronization, reference accuracy and coverage. Verify static prefix before using static gravity estimation. No assumption of stationarity during sustained acceleration.
3. Choose and pin a current classical baseline revision and configuration; separately evaluate existing initialization and the gravity-static candidate, including uncertainty/consistency, on held-out routes. Do not mix the frozen V2 research baseline with main without a new comparison.
4. Split by entire recordings/environments and acquisition sessions. Include varied motion, stops, turns and mixed geometry; report coverage, ATE, RPE, terminal drift, tail errors, runtime. Keep final test isolated from fitting, gating and model selection.
5. If no independent reference is available, use recordings only for functional, map-quality and repeatability checks, not absolute accuracy or supervised labels.
6. Only reconsider learned residuals after establishing a residual signal and an independent benefit over the qualified classical baseline. Closed-loop correction must preserve filter/state/map consistency and be explicitly opt-in.

Artifacts to retain locally: residual-baseline.csv, residual-gravity-static.csv, residual-model.json, residual-comparison.json, gravity.json, initialization.json, physics.json, directional.json, frozen-model.json, frozen-comparison.json, classical-comparison.json and earlier screening reports. Model and reports are not present in this commit.
