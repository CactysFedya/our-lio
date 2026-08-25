#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

namespace our_lio {

namespace {

Vec3 canonicalMotionNormal(
    Vec3 normal
) {
    Eigen::Index dominant_axis = 0;

    normal
        .cwiseAbs()
        .maxCoeff(
            &dominant_axis
        );

    if (
        normal[
            dominant_axis
        ] < 0.0
    ) {
        normal =
            -normal;
    }

    return normal;
}

}  // namespace

TightlyCoupledLioOdometry::TightlyCoupledLioOdometry(
    TightlyCoupledLioOptions options
)
    : options_(options),
      map_(options.voxel_size),
      normal_motion_tracks_(
          options.normal_motion_tracks
      ),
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

    normal_motion_tracks_.clear();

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

    /*
     * ------------------------------------------------
     * 1. Persistent state -> local ESKF instance
     * ------------------------------------------------
     */

    ErrorStateFilter filter(
        state_,
        covariance_,
        options_.eskf_noise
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

    result.predicted_pose =
        filter.state().pose;

    /*
     * ------------------------------------------------
     * 3. LiDAR deskew
     * ------------------------------------------------
     */

    result.deskew =
        Deskewer::deskew(
            raw_scan,
            pose_history,
            reference_timestamp_ns
        );

    if (
        result.deskew.cloud.empty() ||
        result.deskew.dropped_points != 0
    ) {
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

    result.lidar_linearization =
        PointToPlaneMeasurement::linearize(
            result.deskew.cloud,
            map_,
            filter.state().pose,
            options_.lidar_measurement
        );

    if (
        result.lidar_linearization.correspondences <
        options_.min_correspondences
    ) {
        return result;
    }

    /*
     * ------------------------------------------------
     * 5. Direct LiDAR residual -> ESKF update
     * ------------------------------------------------
     */

    filter.correctLinearizedLeastSquares(
        result.lidar_linearization.normal_matrix,
        result.lidar_linearization.gradient
    );

    /*
     * ------------------------------------------------
     * 6. Persist complete corrected state
     * ------------------------------------------------
     */

    state_ =
        filter.state();

    covariance_ =
        filter.covariance();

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
    const std::uint64_t current_scan_id =
        next_stability_scan_id_;

    /*
     * Collect the expensive post-fit correspondence
     * evidence only once, then feed independent
     * temporal consumers from that exact evidence.
     */
    if (
        options_.update_temporal_stability ||
        options_.update_normal_motion_tracks
    ) {
        const SurfelEvidenceAccumulator evidence =
            PointToPlaneMeasurement::
                collectStabilityEvidence(
                    result.deskew.cloud,
                    map_,
                    state_.pose,
                    options_.lidar_measurement
                );

        result.stability_evidence_voxels =
            evidence.size();

        /*
         * ------------------------------------------------
         * V2-A.2 migrating normal-motion tracks
         * ------------------------------------------------
         *
         * Observer only.
         *
         * It uses the map geometry and corrected
         * post-fit residual BEFORE this physical scan
         * modifies either HMM state or map geometry.
         *
         * Motion identity therefore remains separate
         * from VoxelKey/map identity.
         */
        if (
            options_.update_normal_motion_tracks
        ) {
            std::vector<
                NormalMotionTrackObservation
            > observations;

            observations.reserve(
                evidence.size()
            );

            for (
                const auto& [
                    key,
                    observation
                ] :
                evidence.entries()
            ) {
                if (
                    observation.correspondences ==
                    0
                ) {
                    continue;
                }

                const auto surfel =
                    map_.findSurfel(
                        key
                    );

                if (
                    !surfel.has_value() ||
                    !surfel->valid
                ) {
                    continue;
                }

                const Vec3 normal =
                    canonicalMotionNormal(
                        surfel->normal
                    );

                /*
                 * Point-to-plane observable surface
                 * proxy:
                 *
                 *     p_obs = mu + n * mean(r)
                 *
                 * It deliberately models only motion
                 * along the observable surfel normal.
                 */
                const Vec3 observed_position =
                    surfel->mean +
                    normal *
                    observation
                        .meanSignedResidual();

                NormalMotionTrackObservation
                    track_observation;

                track_observation.key =
                    key;

                track_observation.position =
                    observed_position;

                track_observation.normal =
                    normal;

                /*
                 * V2-A.4 telemetry-only observation
                 * uncertainty.
                 */
                if (
                    observation.correspondences >= 2
                ) {
                    const double normal_position_std_m =
                        observation
                            .meanSignedResidualStd();

                    if (
                        std::isfinite(
                            normal_position_std_m
                        )
                    ) {
                        track_observation
                            .normal_position_std_m =
                            normal_position_std_m;

                        track_observation
                            .has_normal_position_std =
                            true;
                    }
                }

                track_observation.timestamp_ns =
                    reference_timestamp_ns;

                observations.push_back(
                    track_observation
                );
            }

            const auto track_result =
                normal_motion_tracks_.update(
                    observations,
                    reference_timestamp_ns
                );

            result.normal_motion_track_observations =
                track_result.observations;

            result.normal_motion_track_matched =
                track_result.matched;

            result.normal_motion_track_created =
                track_result.created;

            result.normal_motion_track_expired =
                track_result.expired;

            result.normal_motion_track_active =
                track_result.active;
        }

        /*
         * Historical P/T/D state remains a completely
         * separate consumer of the same evidence.
         */
        if (
            options_.update_temporal_stability
        ) {
            map_.applyStabilityEvidence(
                evidence,
                current_scan_id,
                options_.temporal_stability,
                options_.map_persistence,
                reference_timestamp_ns
            );
        }
    }

    /*
     * ------------------------------------------------
     * 8. Update local geometry map
     * ------------------------------------------------
     */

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

const NormalMotionTrackBank&
TightlyCoupledLioOdometry::
normalMotionTracks() const noexcept {
    return normal_motion_tracks_;
}

bool
TightlyCoupledLioOdometry::initialized() const noexcept {
    return initialized_;
}

}  // namespace our_lio
