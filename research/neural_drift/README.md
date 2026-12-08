# NEURAL-01 — Neural drift compensation

Issue: #8. Frozen baseline: V2 C7 `761461c8c41d80078984c98e9d357845615e52af`.
Status: protocol only; no training or qualification results yet.

## Hypothesis
A causal learned model can reduce predictable incremental pose bias, not recover unobservable motion. No loop closure, external localization, ground truth input at inference, or future measurements. Preserve LiDAR/IMU rate and original disabled behavior. Compare against both zero correction and a linear model before choosing GRU.

## Phase 0: baseline (macOS arm64, 8 GiB)
Dependencies: CMake >= 3.20, C++20, Eigen3. ROS 2 optional and disabled. Use clean clone, no modifications to existing working trees.

```sh
cmake -S . -B build-neural -DCMAKE_BUILD_TYPE=Release -DOUR_LIO_BUILD_ROS2=OFF
cmake --build build-neural --parallel 2
ctest --test-dir build-neural --output-on-failure
mkdir -p results-neural
/usr/bin/time -l build-neural/pose_consistency_benchmark 1 10 37101 > results-neural/baseline-smoke.csv 2> results-neural/baseline-smoke.time.txt
```

The existing benchmark runs multiple maps and variants. Only `map=live` is eligible as primary end-to-end comparison; oracle/surveyed are diagnostic controls. Select and freeze exact baseline variant before model training (C7 is a revision, not a single variant). Keep timestamps, unsuccessful corrections, and invalid rows in reports. This short run is a smoke test, not a training dataset or long-distance test. Existing benchmark supports at most 100 scans; extend trajectories separately for drift study.

## Phase 1: data
Export scan-time causal features (IMU history, relative estimated motion, residuals, match count, information spectrum, covariance and validity flags) and separate labels. Benchmark currently exports several scalar error metrics but not a sufficient signed SE(3) target. Add explicit timestamped relative truth and estimate transforms in a separate diagnostic path. Do not feed oracle metrics, truth, seed IDs, or scenario labels to the model. For body-frame right corrections use increments D_est=T_est_prev^-1 T_est_cur, D_gt=T_gt_prev^-1 T_gt_cur; target Log(D_est^-1 D_gt). Document tangent ordering, frames and units; verify Exp/Log on synthetic fixtures. Ground truth only for labels and scoring. Split by entire routes, environment families and random seeds before windowing; hold out new motions and sensor bias distributions. Fit scaling only on training split.

## Phase 2: models
Zero correction; ridge regression; causal compact GRU (e.g. 32–64 hidden units) with six signed output components and calibrated uncertainty. History 10–30 scans as a starting hypothesis. Offline one-step prediction is a screening experiment, not evidence of closed-loop drift reduction.

## Phase 3: integration
In `src/estimation/tightly_coupled_lio_odometry.cpp`, the existing filter correction branches converge before step 6 (persist complete corrected state), followed by post-fit evidence and step 8 (local map update). Investigate a consistent correction at this boundary, or a learned bias in the residual model before correction. Do not add a second independent measurement from the same observations without modeling correlations. Preserve state/covariance consistency, error-state reset Jacobian, rejection handling and valid timestamps. Never modify only the exported pose. Bound/reject unreliable correction; disabled and unavailable model must retain original behavior. Tests: identity correction equivalence, finite state/PSD covariance, rejection/fallback, frame convention, map insertion consistency.

## Phase 4: evaluation
Identical input and initialization, no future information or loop closure. Evaluate closed-loop map updates. Report ATE with fixed initial gauge, relative pose error, terminal translation/rotation error, drift normalized by ground-truth distance, vertical drift, map geometry and rejection rate; report per-sequence distributions, latency p95 and peak RSS. Compare long unseen paths and real recordings with independent ground truth. Report failures and no-improvement cases, not only favorable sequences. Do not claim drift elimination from synthetic results.
