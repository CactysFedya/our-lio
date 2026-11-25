#include "our_lio/common/scan_profile.hpp"
#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

namespace our_lio {

TightlyCoupledLioOdometry::TightlyCoupledLioOdometry(
    TightlyCoupledLioOptions options
)
    : options_(options),
      map_(options.voxel_size, options.finalize_mode, options.plane_validity),
      covariance_(options.initial_covariance) {}

PointCloud
TightlyCoupledLioOdometry::transformCloud(
    const PointCloud& cloud,
    const Pose& pose
) {
    PointCloud output;

    output.reserve(
        cloud.size()
    );

    for (const auto& point : cloud) {
        Point transformed;

        transformed.position =
            pose.transform(
                point.position
            );

        transformed.timestamp_ns =
            point.timestamp_ns;

        output.push_back(
            transformed
        );
    }

    return output;
}

void
TightlyCoupledLioOdometry::initialize(
    const PointCloud& reference_cloud,
    const ImuState& initial_state
) {
    map_.clear();

    state_ =
        initial_state;

    covariance_ =
        options_.initial_covariance;

    next_stability_scan_id_ =
        1;

    const PointCloud world_cloud =
        transformCloud(
            reference_cloud,
            state_.pose
        );

    map_.insert(
        world_cloud
    );

    map_.finalize();

    initialized_ = true;
}

TightlyCoupledLioResult
TightlyCoupledLioOdometry::process(
    const PointCloud& raw_scan,
    const std::vector<ImuSample>& imu_samples,
    const std::uint64_t reference_timestamp_ns
) {
    TightlyCoupledLioResult result;

    if (
        !initialized_ ||
        raw_scan.empty() ||
        imu_samples.size() < 2
    ) {
        return result;
    }

    const bool iterated = options_.iterated.max_iterations != 0;
    const bool checked = options_.checked_correction || iterated;
    if (checked &&
        (imu_samples.front().timestamp_ns!=state_.timestamp_ns ||
         imu_samples.back().timestamp_ns!=reference_timestamp_ns ||
         reference_timestamp_ns<=state_.timestamp_ns)) {
        result.correction_status=CorrectionStatus::invalid_prediction;
        return result;
    }
    if (checked) {
        for (std::size_t i=0;i<imu_samples.size();++i) {
            const auto& sample=imu_samples[i];
            if (!sample.acceleration_mps2.allFinite() || !sample.angular_velocity_rps.allFinite() ||
                (i && sample.timestamp_ns<=imu_samples[i-1].timestamp_ns)) {
                result.correction_status=CorrectionStatus::invalid_prediction;
                return result;
            }
        }
    }

    /*
     * ------------------------------------------------
     * 1. Persistent state -> local ESKF instance
     * ------------------------------------------------
     */

    ErrorStateFilter filter(
        state_,
        covariance_,
        options_.eskf_noise,
        options_.imu_model
    );

    PoseHistory pose_history;

    pose_history.add(
        imu_samples.front().timestamp_ns,
        state_.pose
    );

    /*
     * ------------------------------------------------
     * 2. IMU propagation
     * ------------------------------------------------
     */

    ScanTimer imu_timer(ScanPhase::imu);
    for (
        std::size_t i = 1;
        i < imu_samples.size();
        ++i
    ) {
        filter.predict(
            imu_samples[i - 1],
            imu_samples[i]
        );

        pose_history.add(
            filter.state().timestamp_ns,
            filter.state().pose
        );
    }

    imu_timer.stop();
    if (checked && !filter.validPrediction()) {
        result.correction_status=CorrectionStatus::invalid_prediction;
        return result;
    }
    const auto retainPrediction = [&] {
        if (!checked) return;
        state_=filter.state();
        covariance_=filter.covariance();
        result.covariance=covariance_;
        result.prediction_committed=true;
        result.map_voxels=map_.voxelCount();
        result.map_candidate_voxels=map_.candidateCount();
    };

    result.predicted_pose =
        filter.state().pose;

    /*
     * ------------------------------------------------
     * 3. LiDAR deskew
     * ------------------------------------------------
     */

    ScanTimer deskew_timer(ScanPhase::deskew);
    result.deskew =
        Deskewer::deskew(
            raw_scan,
            pose_history,
            reference_timestamp_ns
        );

    deskew_timer.stop();
    if (
        result.deskew.cloud.empty() ||
        result.deskew.dropped_points != 0
    ) {
        result.correction_status=CorrectionStatus::deskew_rejected;
        retainPrediction();
        return result;
    }

    /*
     * ------------------------------------------------
     * 4. Raw point-to-plane measurement model
     *
     * Important:
     *
     * There is NO standalone ICP pose solution here.
     *
     * LiDAR residuals are linearized directly around
     * the predicted ESKF state.
     * ------------------------------------------------
     */

    if (iterated) {
        ScanTimer timer(ScanPhase::eskf);
        if (options_.lidar_measurement.project_degenerate_directions ||
            options_.lidar_measurement.correlation != CorrelationMode::iid ||
            options_.lidar_measurement.observability != ObservabilityMode::legacy) {
            result.correction_status = CorrectionStatus::invalid_measurement;
        } else {
            const Pose prior = filter.state().pose;
            const Mat6 p = filter.covariance().topLeftCorner<6,6>();
            result.correction_status = filter.correctIterated([&](const Pose& pose) {
                ScanTimer registration(ScanPhase::registration);
                return PointToPlaneMeasurement::makeIteratedModel(
                    result.deskew.cloud, map_, pose, prior, options_.lidar_measurement, &p);
            }, options_.iterated, options_.min_correspondences, result.iteration_report);
        }
        if (result.correction_status != CorrectionStatus::accepted) {
            retainPrediction();
            return result;
        }
        auto& linearization = result.lidar_linearization;
        linearization.normal_matrix = result.iteration_report.final_system.information;
        linearization.gradient = result.iteration_report.final_system.gradient;
        linearization.pose_information = linearization.normal_matrix.topLeftCorner<6,6>();
        linearization.correspondences = result.iteration_report.correspondences;
        const auto& system = result.iteration_report.final_system;
        if (linearization.correspondences != 0) {
            const double count = static_cast<double>(linearization.correspondences);
            linearization.mean_absolute_residual = system.residual_abs_sum / count;
            linearization.mean_effective_std = system.variance_std_sum / count;
            linearization.mean_stability_weight = system.stability_sum / count;
        }
        const Eigen::SelfAdjointEigenSolver<Mat6> eigen(linearization.pose_information,
                                                      Eigen::EigenvaluesOnly);
        if (eigen.info() == Eigen::Success) {
            linearization.pose_information_eigenvalues = eigen.eigenvalues();
            const double max = eigen.eigenvalues().maxCoeff();
            if (max > 0.) {
                const double threshold = options_.lidar_measurement.degeneracy_relative_threshold * max;
                linearization.observable_directions = (eigen.eigenvalues().array() > threshold).count();
                linearization.degenerate = linearization.observable_directions < 6;
                linearization.information_condition_ratio = std::max(0., eigen.eigenvalues()[0]) / max;
            }
        }
    } else {
        ScanTimer registration_timer(ScanPhase::registration);
        const Mat6 p = filter.covariance().topLeftCorner<6,6>();
        result.lidar_linearization =
            PointToPlaneMeasurement::linearize(
                result.deskew.cloud,
                map_,
                filter.state().pose,
                options_.lidar_measurement,
                &p
            );

        registration_timer.stop();
        if (
            result.lidar_linearization.correspondences <
            options_.min_correspondences
        ) {
            result.correction_status=CorrectionStatus::insufficient_correspondences;
            retainPrediction();
            return result;
        }

        /*
         * ------------------------------------------------
         * 5. Direct LiDAR residual -> ESKF update
         * ------------------------------------------------
         */

        ScanTimer legacy_eskf_timer(ScanPhase::eskf);
        if (options_.checked_correction) {
            result.correction_status=filter.correctChecked(result.lidar_linearization.normal_matrix,
                                                           result.lidar_linearization.gradient,
                                                           options_.reset_covariance);
            if (result.correction_status!=CorrectionStatus::accepted) {
                retainPrediction();
                return result;
            }
        } else if (options_.reset_covariance) {
            result.correction_status=filter.correctResetOnly(result.lidar_linearization.normal_matrix,
                                                             result.lidar_linearization.gradient);
            if (result.correction_status!=CorrectionStatus::accepted) return result;
        } else {
            filter.correctLinearizedLeastSquares(result.lidar_linearization.normal_matrix,
                                                 result.lidar_linearization.gradient);
            result.correction_status=CorrectionStatus::accepted;
        }

    }

    /*
     * ------------------------------------------------
     * 6. Persist complete corrected state
     * ------------------------------------------------
     */

    state_ =
        filter.state();

    covariance_ =
        filter.covariance();

    if (active_scan_profile && active_scan_profile->paired_diagnostics) {
        for (const auto& pair:active_scan_profile->fixed_pairs) {
            active_scan_profile->fixed_postfit_abs_sum_m+=
                std::abs(pair.normal.dot(state_.pose.transform(pair.local)-pair.center));
        }
    }
    result.corrected_pose =
        state_.pose;

    result.estimated_gyro_bias =
        state_.gyro_bias;

    result.estimated_accel_bias =
        state_.accel_bias;

    result.covariance =
        covariance_;

    /*
     * ------------------------------------------------
     * 7. POST-FIT temporal evidence
     * ------------------------------------------------
     *
     * Critical causal ordering:
     *
     * stability(k-1)
     *      -> LiDAR information for scan k
     *      -> ESKF correction
     *      -> post-fit residual
     *      -> stability(k)
     *
     * Therefore prediction error itself is not
     * immediately interpreted as dynamics.
     */

    /*
     * One identity for the complete physical LiDAR
     * scan. HMM, persistence and candidate probation
     * must share this exact time index.
     */
    if (options_.frozen_map) {
        ++next_stability_scan_id_;
        result.map_voxels=map_.voxelCount();
        result.map_candidate_voxels=map_.candidateCount();
        result.success=true;
        return result;
    }

    const std::uint64_t current_scan_id =
        next_stability_scan_id_;
    map_.setObservationScan(current_scan_id);

    if (
        options_.update_temporal_stability
    ) {
        ScanTimer evidence_timer(ScanPhase::evidence);
        const SurfelEvidenceAccumulator evidence =
            PointToPlaneMeasurement::
                collectStabilityEvidence(
                    result.deskew.cloud,
                    map_,
                    state_.pose,
                    options_.lidar_measurement
                );

        evidence_timer.stop();
        result.stability_evidence_voxels =
            evidence.size();

        map_.applyStabilityEvidence(
            evidence,
            current_scan_id,
            options_.temporal_stability,
            options_.map_persistence
        );

    }

    /*
     * ------------------------------------------------
     * 8. Update local geometry map
     * ------------------------------------------------
     */

    ScanTimer transform_timer(ScanPhase::transform);
    const PointCloud world_cloud =
        transformCloud(
            result.deskew.cloud,
            state_.pose
        );

    /*
     * ------------------------------------------------
     * Map geometry update
     * ------------------------------------------------
     *
     * Two intentionally separate modes are kept for
     * later ablation:
     *
     * 1. hard stability gate;
     * 2. probabilistic weighted fusion.
     *
     * They are not stacked on top of each other.
     */
    transform_timer.stop();
    ScanTimer fusion_timer(ScanPhase::fusion);
    if (
        options_.use_stability_map_fusion
    ) {
        const MapFusionResult fusion =
            map_.insertStabilityAware(
                world_cloud,
                current_scan_id,
                options_.stability_map_fusion
            );

        result.mean_map_fusion_weight =
            fusion.mean_geometry_weight;

        result.map_fusion_matched_points =
            fusion.matched_points;

        result.map_fusion_unmatched_points =
            fusion.unmatched_points;

        result.map_fusion_candidate_points =
            fusion.candidate_points;

        result.map_fusion_promoted_candidates =
            fusion.promoted_candidates;

        result.map_fusion_expired_candidates =
            fusion.expired_candidates;

        result.map_update_accepted_points =
            world_cloud.size();

        result.map_update_rejected_points =
            0;
    } else {
        const StabilityMapUpdateResult
            map_update =
                map_.filterMapUpdateCloud(
                    world_cloud,
                    options_
                        .lidar_measurement
                        .max_plane_distance,
                    options_
                        .stability_map_update
                );

        result.map_update_accepted_points =
            map_update.accepted_cloud.size();

        result.map_update_rejected_points =
            map_update.rejected_points;

        map_.insert(
            map_update.accepted_cloud
        );
    }

    fusion_timer.stop();
    map_.finalize();

    /*
     * Advance physical LiDAR time only after every
     * causal consumer of this scan has finished.
     */
    ++next_stability_scan_id_;

    result.map_voxels =
        map_.voxelCount();

    result.map_candidate_voxels =
        map_.candidateCount();

    result.success = true;

    return result;
}

const ImuState&
TightlyCoupledLioOdometry::state() const noexcept {
    return state_;
}

const Mat15&
TightlyCoupledLioOdometry::covariance() const noexcept {
    return covariance_;
}

const VoxelMap&
TightlyCoupledLioOdometry::map() const noexcept {
    return map_;
}

bool
TightlyCoupledLioOdometry::initialized() const noexcept {
    return initialized_;
}

}  // namespace our_lio
