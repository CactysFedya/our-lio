#pragma once

#include "our_lio/map/voxel_map.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace our_lio {

/*
 * One observer-only local surface-motion observation.
 *
 * position:
 *     local observed surface proxy in world frame.
 *
 * normal:
 *     deterministic / canonical surface normal.
 *
 * key:
 *     current map association identity.
 *
 * The track identity itself is independent from key.
 */
struct NormalMotionTrackObservation {
    VoxelKey key;

    Vec3 position =
        Vec3::Zero();

    Vec3 normal =
        Vec3::Zero();

    /*
     * V2-A.4 observer-only uncertainty.
     *
     * Standard error of the scan-aggregated normal
     * coordinate / signed residual mean.
     */
    double normal_position_std_m = 0.0;

    bool has_normal_position_std = false;

    std::uint64_t timestamp_ns = 0;
};

struct NormalMotionTrackOptions {
    /*
     * Search only spatially local previous identities.
     *
     * radius=1 means the 3x3x3 neighborhood.
     */
    int voxel_neighbor_radius = 1;

    /*
     * Maximum Euclidean prediction error.
     *
     * This is deliberately independent from the
     * point-to-plane association threshold.
     */
    double max_position_distance_m = 0.60;

    /*
     * |n_old^T n_new| must exceed this value.
     */
    double minimum_normal_alignment = 0.90;

    /*
     * Normal disagreement contribution to matching.
     */
    double normal_score_weight = 1.0;

    /*
     * Valid temporal continuation range.
     */
    double minimum_dt_s = 1e-6;
    double maximum_dt_s = 0.50;

    /*
     * Short-lived tracks are allowed to survive a few
     * temporarily missing observations.
     */
    std::size_t maximum_missed_updates = 3;

    /*
     * Recursive velocity estimate.
     */
    double velocity_alpha = 0.20;

    /*
     * Direct predictability state:
     *
     * EMA(|v_obs - v_hat_prior|)
     *
     * Unlike the experimental V2-A variance, this
     * measures prediction innovation directly.
     */
    double innovation_alpha = 0.20;
};

struct NormalMotionTrack {
    std::uint64_t id = 0;

    VoxelKey key;

    Vec3 position =
        Vec3::Zero();

    Vec3 normal =
        Vec3::Zero();

    std::uint64_t last_timestamp_ns = 0;

    double last_velocity_observation_mps = 0.0;

    /*
     * V2-A.4 telemetry only.
     *
     * Previous/current scan-level normal-position
     * uncertainty propagated through finite difference.
     */
    double last_velocity_observation_std_mps = 0.0;

    bool has_velocity_observation_std = false;

    double last_normal_position_std_m = 0.0;

    bool has_normal_position_std = false;

    double normal_velocity_mps = 0.0;

    /*
     * Direct EW absolute innovation.
     *
     * Small:
     *     currently predictable normal motion.
     *
     * Large:
     *     currently surprising / inconsistent motion.
     */
    double mean_abs_velocity_innovation_mps = 0.0;

    std::size_t age_updates = 0;

    std::size_t velocity_updates = 0;

    std::size_t missed_updates = 0;

    bool velocity_initialized = false;
};

struct NormalMotionTrackUpdateResult {
    std::size_t observations = 0;

    std::size_t matched = 0;

    std::size_t created = 0;

    std::size_t expired = 0;

    std::size_t active = 0;
};

/*
 * Observer-only short-lived normal-motion association.
 *
 * Important:
 *
 * - no ESKF feedback;
 * - no HMM feedback;
 * - no map-fusion feedback;
 * - no object semantics;
 * - no clustering;
 * - no velocity term in association score yet.
 *
 * Association currently uses:
 *
 *     spatial prediction
 *     +
 *     normal compatibility
 *     +
 *     temporal continuity
 *
 * Track identity may therefore migrate:
 *
 *     voxel A -> voxel B -> voxel C
 */
class NormalMotionTrackBank {
public:
    explicit NormalMotionTrackBank(
        NormalMotionTrackOptions options = {}
    );

    void clear();

    [[nodiscard]]
    NormalMotionTrackUpdateResult update(
        const std::vector<
            NormalMotionTrackObservation
        >& observations,
        std::uint64_t timestamp_ns
    );

    [[nodiscard]]
    const std::vector<NormalMotionTrack>&
    tracks() const noexcept;

private:
    NormalMotionTrackOptions options_;

    std::vector<NormalMotionTrack> tracks_;

    std::uint64_t next_track_id_ = 1;
};

}  // namespace our_lio
