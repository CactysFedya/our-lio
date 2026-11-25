#pragma once

#include <cstddef>
#include <cstdint>

namespace our_lio {

/*
 * Probation policy for geometry that has no trusted
 * correspondence in the persistent map yet.
 *
 * Important:
 *
 * one physical LiDAR scan counts as at most one
 * confirmation, regardless of how many points from
 * that scan fall into the candidate voxel.
 *
 * This is intentionally a simple deterministic
 * baseline, not yet a probabilistic dynamic model.
 */
struct GeometryCandidateOptions {
    /*
     * Number of distinct scan observations required
     * before candidate geometry may be promoted.
     */
    std::size_t required_observation_scans = 3;

    /*
     * Number of completely missed scans tolerated
     * between two observations of the same candidate.
     */
    std::uint64_t max_missed_scans = 1;
};

class GeometryCandidateState {
public:
    explicit GeometryCandidateState(
        const GeometryCandidateOptions& options = {}
    );

    void reset();

    /*
     * Record one observation from scan_id.
     *
     * Returns true ONLY when this call causes the
     * candidate to transition into promoted state.
     *
     * Duplicate or out-of-order scan IDs do not add
     * support.
     */
    [[nodiscard]]
    bool observe(
        std::uint64_t scan_id
    );

    /*
     * True when the candidate has accumulated enough
     * independent scan support for promotion.
     */
    [[nodiscard]]
    bool promoted() const noexcept;

    /*
     * Check whether an unpromoted candidate has gone
     * unseen for too long.
     */
    [[nodiscard]]
    bool expired(
        std::uint64_t current_scan_id
    ) const noexcept;

    [[nodiscard]]
    std::size_t observationScans() const noexcept;

    [[nodiscard]]
    bool hasObservation() const noexcept;

    [[nodiscard]]
    std::uint64_t lastSeenScan() const noexcept;

private:
    friend class VoxelMap;
    GeometryCandidateOptions options_;

    bool has_observation_ = false;

    std::uint64_t last_seen_scan_ = 0;

    std::size_t observation_scans_ = 0;

    bool promoted_ = false;
};

}  // namespace our_lio
