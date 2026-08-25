#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/lidar/deskewer.hpp"
#include "our_lio/map/voxel_map.hpp"
#include "our_lio/motion/normal_motion_track_bank.hpp"
#include "our_lio/motion/pose_history.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace our_lio {

struct TightlyCoupledLioOptions {
    double voxel_size = 0.40;

    EskfNoise eskf_noise;

    Mat15 initial_covariance =
        Mat15::Identity() * 1e-3;

    PointToPlaneMeasurementOptions lidar_measurement;

    /*
     * Evidence update is independent from weighting.
     *
     * This allows:
     *
     * false/false -> frozen V3.2 baseline
     * true/false  -> observe stability only
     * true/true   -> stability-aware LIO
     */
    bool update_temporal_stability = false;

    TemporalStabilityOptions temporal_stability;

    /*
     * V2-A.2 observer-only migrating motion tracks.
     *
     * Completely independent from whether the track
     * state is ever used by registration.
     *
     * false preserves all existing behavior.
     */
    bool update_normal_motion_tracks = false;

    NormalMotionTrackOptions normal_motion_tracks;

    /*
     * Slow-timescale confidence policy for
     * persistent map geometry.
     */
    MapPersistenceOptions map_persistence;

    StabilityMapUpdateOptions stability_map_update;

    /*
     * Alternative to the hard map-update gate.
     *
     * false:
     *     use existing StabilityMapUpdateOptions
     *
     * true:
     *     fuse geometry continuously according to
     *     temporal stability probabilities.
     */
    bool use_stability_map_fusion = false;

    StabilityMapFusionOptions stability_map_fusion;

    std::size_t min_correspondences = 100;
};

struct TightlyCoupledLioResult {
    bool success = false;

    Pose predicted_pose;
    Pose corrected_pose;

    Vec3 estimated_gyro_bias =
        Vec3::Zero();

    Vec3 estimated_accel_bias =
        Vec3::Zero();

    DeskewResult deskew;

    PointToPlaneLinearization lidar_linearization;

    Mat15 covariance =
        Mat15::Zero();

    std::size_t map_voxels = 0;

    std::size_t stability_evidence_voxels = 0;

    /*
     * V2-A.2 observer-only diagnostics.
     */
    std::size_t normal_motion_track_observations = 0;

    std::size_t normal_motion_track_matched = 0;

    std::size_t normal_motion_track_created = 0;

    std::size_t normal_motion_track_expired = 0;

    std::size_t normal_motion_track_active = 0;

    std::size_t map_update_accepted_points = 0;

    std::size_t map_update_rejected_points = 0;

    double mean_map_fusion_weight = 1.0;

    std::size_t map_fusion_matched_points = 0;

    /*
     * Candidate/probation observability.
     *
     * These are diagnostics only and do not affect
     * estimation or map policy.
     */
    std::size_t map_fusion_unmatched_points = 0;

    std::size_t map_fusion_candidate_points = 0;

    std::size_t map_fusion_promoted_candidates = 0;

    std::size_t map_fusion_expired_candidates = 0;

    std::size_t map_candidate_voxels = 0;
};

class TightlyCoupledLioOdometry {
public:
    explicit TightlyCoupledLioOdometry(
        TightlyCoupledLioOptions options = {}
    );

    void initialize(
        const PointCloud& reference_cloud,
        const ImuState& initial_state
    );

    [[nodiscard]]
    TightlyCoupledLioResult process(
        const PointCloud& raw_scan,
        const std::vector<ImuSample>& imu_samples,
        std::uint64_t reference_timestamp_ns
    );

    [[nodiscard]]
    const ImuState& state() const noexcept;

    [[nodiscard]]
    const Mat15& covariance() const noexcept;

    [[nodiscard]]
    const VoxelMap& map() const noexcept;

    [[nodiscard]]
    const NormalMotionTrackBank&
    normalMotionTracks() const noexcept;

    [[nodiscard]]
    bool initialized() const noexcept;

private:
    [[nodiscard]]
    static PointCloud transformCloud(
        const PointCloud& cloud,
        const Pose& pose
    );

    TightlyCoupledLioOptions options_;

    VoxelMap map_;

    /*
     * Separate from persistent map identity.
     *
     * Observer-only in V2-A.2.
     */
    NormalMotionTrackBank normal_motion_tracks_;

    ImuState state_;

    Mat15 covariance_;

    std::uint64_t next_stability_scan_id_ = 1;

    bool initialized_ = false;
};

}  // namespace our_lio
