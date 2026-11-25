#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/map/geometry_candidate.hpp"

#include <cstddef>
#include <cstdint>

namespace our_lio {

/*
 * Geometric accumulator for one probationary voxel.
 *
 * Candidate geometry is intentionally kept outside
 * the authoritative persistent map until enough
 * independent LiDAR scans confirm it.
 */
class CandidateVoxel {
public:
    explicit CandidateVoxel(
        const GeometryCandidateOptions& options = {}
    );

    /*
     * Begin/update observation from one physical scan.
     *
     * Multiple points with the same scan_id improve
     * geometric statistics but count as ONE temporal
     * confirmation.
     *
     * Returns true only when this scan promotes the
     * candidate.
     */
    [[nodiscard]]
    bool observePoint(
        const Vec3& point,
        std::uint64_t scan_id,
        double weight = 1.0
    );

    [[nodiscard]]
    bool promoted() const noexcept;

    [[nodiscard]]
    bool expired(
        std::uint64_t current_scan_id
    ) const noexcept;

    [[nodiscard]]
    std::size_t observationScans() const noexcept;

    [[nodiscard]]
    std::size_t pointCount() const noexcept;

    [[nodiscard]]
    double effectiveObservations() const noexcept;

    [[nodiscard]]
    Vec3 mean() const;

    [[nodiscard]]
    Mat3 covariance() const;

private:
    friend class VoxelMap;
    void resetGeometry();

    GeometryCandidateOptions options_;

    GeometryCandidateState state_;

    bool has_scan_ = false;

    std::uint64_t last_scan_id_ = 0;

    Vec3 sum_ =
        Vec3::Zero();

    Mat3 sum_outer_ =
        Mat3::Zero();

    double weight_sum_ = 0.0;

    std::size_t point_count_ = 0;
};

}  // namespace our_lio
