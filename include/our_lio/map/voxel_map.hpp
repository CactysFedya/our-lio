#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/map/candidate_voxel.hpp"
#include "our_lio/stability/temporal_stability.hpp"
#include "our_lio/stability/map_persistence.hpp"

#include <Eigen/Eigenvalues>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace our_lio {

struct VoxelKey {
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator==(const VoxelKey&) const = default;
};

struct VoxelKeyHash {
    std::size_t operator()(
        const VoxelKey& key
    ) const noexcept;
};

/*
 * Observer-only V2-A state.
 *
 * This state is NOT used by registration, HMM,
 * map fusion or pose estimation.
 *
 * It estimates the signed motion of local geometry
 * along the canonical surfel normal.
 */
struct NormalMotionState {
    /*
     * Mean signed point-to-plane residual observed
     * during the latest physical LiDAR scan.
     */
    double last_signed_residual_m = 0.0;

    /*
     * Latest finite-difference velocity observation:
     *
     *   v_obs = (r_k - r_{k-1}) / dt
     */
    double last_velocity_observation_mps = 0.0;

    /*
     * Recursive estimate of surface normal velocity.
     */
    double normal_velocity_mps = 0.0;

    /*
     * Observer uncertainty only.
     *
     * V2-A does not feed this value back into LIO.
     */
    double normal_velocity_variance = 1.0;

    std::uint64_t last_timestamp_ns = 0;

    std::size_t residual_updates = 0;

    std::size_t velocity_updates = 0;

    bool initialized = false;
};

struct Surfel {
    Vec3 mean = Vec3::Zero();

    Mat3 covariance = Mat3::Zero();

    Vec3 normal = Vec3::Zero();

    std::size_t observations = 0;

    /*
     * Effective number of geometric observations
     * after stability-aware weighting.
     *
     * For ordinary insert():
     *
     * effective_observations == observations.
     */
    double effective_observations = 0.0;

    double planarity = 0.0;

    bool valid = false;

    /*
     * Temporal state is copied from persistent
     * voxel storage when geometry is finalized.
     *
     * Surfel itself remains a lightweight snapshot.
     */
    StabilityProbabilities stability;

    std::size_t stability_updates = 0;

    /*
     * Slow-timescale confidence that this
     * map element belongs to persistent
     * geometry.
     */
    double map_persistence_trust = 1.0;

    std::size_t map_persistence_updates = 0;

    /*
     * Observer-only V2-A motion state.
     */
    NormalMotionState normal_motion;
};

struct SurfelMatch {
    VoxelKey key;

    Surfel surfel;
};

/*
 * Evidence accumulated during ONE LiDAR scan
 * for ONE map element.
 *
 * Important:
 *
 * correspondences != temporal observations.
 *
 * 1000 point correspondences with the same surfel
 * during one scan still produce one temporal update.
 */
struct SurfelEvidence {
    double normalized_residual_sum = 0.0;

    /*
     * V2-A observer channel.
     *
     * Unlike normalized_residual_sum, this preserves
     * point-to-plane residual sign.
     */
    double signed_residual_sum_m = 0.0;

    /*
     * V2-A.4 observer-only uncertainty channel.
     *
     * Second raw moment of signed post-fit residuals
     * collected for this surfel during one LiDAR scan.
     */
    double signed_residual_sq_sum_m2 = 0.0;

    std::size_t correspondences = 0;

    void add(
        double residual_m,
        double effective_std_m
    );

    [[nodiscard]]
    double meanNormalizedResidual() const noexcept;

    [[nodiscard]]
    double meanSignedResidual() const noexcept;

    /*
     * Unbiased within-scan sample variance of the
     * signed residuals.
     *
     * Returns zero when fewer than two samples exist.
     */
    [[nodiscard]]
    double signedResidualSampleVariance() const noexcept;

    /*
     * Standard error of the scan-aggregated signed
     * residual mean:
     *
     *     sqrt(sample_variance / N)
     */
    [[nodiscard]]
    double meanSignedResidualStd() const noexcept;
};

class SurfelEvidenceAccumulator {
public:
    void clear();

    void add(
        const VoxelKey& key,
        double residual_m,
        double effective_std_m
    );

    [[nodiscard]]
    std::size_t size() const noexcept;

    [[nodiscard]]
    const std::unordered_map<
        VoxelKey,
        SurfelEvidence,
        VoxelKeyHash
    >& entries() const noexcept;

private:
    std::unordered_map<
        VoxelKey,
        SurfelEvidence,
        VoxelKeyHash
    > evidence_;
};

struct StabilityMapUpdateOptions {
    /*
     * Disabled by default:
     *
     * frozen V3.2 behavior remains unchanged.
     */
    bool enabled = false;

    /*
     * Before enough temporal observations exist,
     * treat geometry neutrally and allow insertion.
     */
    std::size_t warmup_updates = 3;

    /*
     * Existing surfels must be sufficiently
     * persistent before new points are allowed to
     * modify their geometric statistics.
     */
    double minimum_persistent_probability = 0.50;

    /*
     * Completely new geometry currently enters the
     * map normally.
     *
     * A candidate/probation layer will later replace
     * this simple policy.
     */
    bool allow_unmatched_points = true;
};

struct StabilityMapUpdateResult {
    PointCloud accepted_cloud;

    std::size_t matched_points = 0;

    std::size_t unmatched_points = 0;

    std::size_t rejected_points = 0;
};

struct SurfelAssociationOptions {
    /*
     * false preserves the frozen historical matcher:
     *
     * score =
     *     plane_distance +
     *     0.05 * center_distance
     */
    bool use_normalized_tangent_metric = false;

    /*
     * Weight of in-plane locality in the normalized
     * association metric.
     */
    double tangent_weight = 0.25;
};

struct StabilityMapFusionOptions {
    /*
     * Fresh/untrained surfels are fused normally.
     */
    std::size_t warmup_updates = 3;

    /*
     * When enabled, long-term geometry fusion uses
     * slow map persistence G_t instead of the fast
     * P(P/T/D) mixture.
     *
     * Disabled by default to preserve the historical
     * stability-aware fusion behavior.
     */
    bool use_map_persistence_trust = false;

    /*
     * Conservative dual-timescale fusion:
     *
     *   w_map = min(w_fast, G_t)
     *
     * Fast temporal evidence can suppress geometry
     * immediately, while slow persistence prevents
     * premature recovery.
     *
     * Disabled by default.
     */
    bool cap_with_map_persistence_trust = false;

    /*
     * Experimental identity-consistent fusion.
     *
     * false:
     *     stability comes from match->key,
     *     geometry is accumulated into point_key.
     *
     * true:
     *     a matched point is accumulated back into
     *     the exact surfel identity that supplied its
     *     stability state and fusion confidence.
     *
     * Disabled by default to preserve historical
     * behavior.
     */
    bool fuse_to_matched_surfel_key = false;

    /*
     * Experimental destination-aware confidence cap.
     *
     * Association confidence belongs to match->key,
     * while geometry remains stored in point_key.
     *
     * If point_key already has persistent temporal
     * state, its own map trust additionally limits
     * how strongly that geometry may be modified.
     *
     * This avoids transferring trust from a nearby
     * surfel into a different destination voxel.
     *
     * Disabled by default.
     */
    bool cap_with_destination_persistence_trust = false;

    /*
     * Instantaneous geometric innovation protection.
     *
     * Unlike temporal stability, this reacts within
     * the current physical LiDAR scan.
     *
     * For a matched surfel:
     *
     *   r = n^T (p - mu)
     *
     *   z = |r| / sigma
     *
     *   w_innovation =
     *       exp(
     *           -0.5 *
     *           (z / innovation_scale_sigma)^2
     *       )
     *
     * Final geometry fusion is capped by this weight.
     *
     * Disabled by default to preserve all historical
     * behavior.
     */
    bool use_innovation_weight = false;

    double innovation_measurement_std = 0.02;

    double innovation_map_covariance_scale = 0.0;

    double innovation_min_variance = 1e-8;

    double innovation_max_variance = 1.0;

    double innovation_scale_sigma = 1.5;

    /*
     * Persistent state has implicit weight 1.
     */
    double transient_geometry_scale = 0.20;

    double dynamic_geometry_scale = 0.01;

    double minimum_geometry_weight = 0.01;

    /*
     * New geometry without an existing map
     * correspondence is currently allowed normally.
     *
     * Later this must be improved using free-space /
     * novelty evidence.
     */
    double unmatched_geometry_weight = 1.0;

    /*
     * When enabled, unmatched geometry does NOT enter
     * the authoritative persistent map immediately.
     *
     * It is accumulated in a probationary candidate
     * layer and promoted only after independent scan
     * confirmations.
     *
     * Disabled by default to preserve all historical
     * behavior.
     */
    bool enable_candidate_probation = false;

    GeometryCandidateOptions candidate;

    double max_match_plane_distance = 0.30;

    SurfelAssociationOptions association;
};

struct MapFusionResult {
    std::size_t points = 0;

    std::size_t matched_points = 0;

    std::size_t unmatched_points = 0;

    std::size_t candidate_points = 0;

    std::size_t promoted_candidates = 0;

    std::size_t expired_candidates = 0;

    double mean_geometry_weight = 0.0;
};


/*
 * Read-only map element with stable voxel identity.
 *
 * Intended for diagnostics / analysis only.
 */
struct SurfelSnapshotEntry {
    VoxelKey key;
    Surfel surfel;
};

class VoxelMap {
public:
    explicit VoxelMap(
        double voxel_size
    );

    void clear();

    void insert(
        const PointCloud& cloud
    );

    /*
     * Fuse corrected LiDAR geometry using the
     * CURRENT temporal state of matched surfels.
     *
     * Call this only after post-fit evidence has
     * updated stability for the scan.
     */
    [[nodiscard]]
    MapFusionResult insertStabilityAware(
        const PointCloud& cloud,
        const StabilityMapFusionOptions& options = {}
    );

    /*
     * Scan-aware API required by candidate probation.
     *
     * scan_id must identify the same physical LiDAR
     * scan used by temporal stability evidence.
     */
    [[nodiscard]]
    MapFusionResult insertStabilityAware(
        const PointCloud& cloud,
        std::uint64_t scan_id,
        const StabilityMapFusionOptions& options
    );

    void finalize();

    /*
     * Compatibility API used by existing
     * registration and measurement code.
     */
    [[nodiscard]]
    std::optional<Surfel> findBestSurfel(
        const Vec3& point_world,
        double max_plane_distance
    ) const;

    /*
     * Stability-aware correspondence API.
     *
     * Returns the map identity together with the
     * surfel snapshot.
     */
    [[nodiscard]]
    std::optional<SurfelMatch> findBestSurfelMatch(
        const Vec3& point_world,
        double max_plane_distance,
        const SurfelAssociationOptions& association = {}
    ) const;

    /*
     * Read one exact map element by identity.
     */
    [[nodiscard]]
    std::optional<Surfel> findSurfel(
        const VoxelKey& key
    ) const;

    /*
     * Apply aggregated evidence from one scan.
     *
     * Each voxel may transition at most once for
     * one scan_id.
     */
    void applyStabilityEvidence(
        const SurfelEvidenceAccumulator& evidence,
        std::uint64_t scan_id,
        const TemporalStabilityOptions& options = {},
        const MapPersistenceOptions& persistence_options = {},
        std::uint64_t reference_timestamp_ns = 0
    );

    /*
     * Filter a world-frame cloud before it modifies
     * persistent map geometry.
     *
     * Uses CURRENT stability state, normally S(k)
     * after post-fit temporal evidence was applied.
     */
    [[nodiscard]]
    StabilityMapUpdateResult filterMapUpdateCloud(
        const PointCloud& world_cloud,
        double max_plane_distance,
        const StabilityMapUpdateOptions& options
    ) const;

    /*
     * Read-only finalized map snapshot.
     *
     * Intended for diagnostics / visualization.
     * It does not expose mutable map storage.
     */
    [[nodiscard]]
    std::vector<Surfel> surfelSnapshot() const;

    /*
     * Same finalized surfels as surfelSnapshot(),
     * but preserving their stable voxel identity.
     */
    [[nodiscard]]
    std::vector<SurfelSnapshotEntry>
    surfelEntriesSnapshot() const;


    [[nodiscard]]
    std::size_t voxelCount() const noexcept;

    [[nodiscard]]
    std::size_t candidateCount() const noexcept;

    [[nodiscard]]
    double voxelSize() const noexcept;

private:
    struct Accumulator {
        Vec3 sum = Vec3::Zero();

        Mat3 sum_outer = Mat3::Zero();

        std::size_t count = 0;

        /*
         * Sum of geometric fusion weights.
         *
         * Ordinary insertion contributes 1.0.
         */
        double weight_sum = 0.0;

        /*
         * Derived geometry snapshot.
         */
        Surfel surfel;

        /*
         * Persistent temporal state.
         *
         * Unlike surfel geometry, this MUST survive
         * finalize().
         */
        StabilityProbabilities stability;

        std::size_t stability_updates = 0;

        /*
         * Slow-timescale confidence that this
         * map element belongs to persistent
         * geometry.
         */
        double map_persistence_trust = 1.0;

        std::size_t map_persistence_updates = 0;

        bool has_stability_scan = false;

        std::uint64_t last_stability_scan = 0;

        /*
         * Persistent V2-A observer state.
         *
         * This is copied into the exposed Surfel
         * snapshot but does not affect geometry.
         */
        NormalMotionState normal_motion;
};

    [[nodiscard]]
    VoxelKey keyFromPoint(
        const Vec3& point
    ) const;

    double voxel_size_;

    std::unordered_map<
        VoxelKey,
        Accumulator,
        VoxelKeyHash
    > voxels_;

    /*
     * Probationary geometry is deliberately separated
     * from the authoritative persistent map.
     */
    std::unordered_map<
        VoxelKey,
        CandidateVoxel,
        VoxelKeyHash
    > candidates_;
};

}  // namespace our_lio
