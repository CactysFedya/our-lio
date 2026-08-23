#include "our_lio/map/candidate_voxel.hpp"

#include <algorithm>

namespace our_lio {

CandidateVoxel::CandidateVoxel(
    const GeometryCandidateOptions& options
)
    : options_(options),
      state_(options) {}

void CandidateVoxel::resetGeometry() {
    sum_ =
        Vec3::Zero();

    sum_outer_ =
        Mat3::Zero();

    weight_sum_ =
        0.0;

    point_count_ =
        0;
}

bool CandidateVoxel::observePoint(
    const Vec3& point,
    const std::uint64_t scan_id,
    const double weight
) {
    /*
     * Out-of-order data belongs neither to the current
     * temporal sequence nor to its geometry.
     */
    if (
        has_scan_ &&
        scan_id <
            last_scan_id_
    ) {
        return false;
    }

    /*
     * Before accepting the first point of a new scan,
     * detect whether candidate continuity has already
     * been lost.
     *
     * Temporal support and geometric statistics must
     * restart together.
     */
    if (
        has_scan_ &&
        scan_id >
            last_scan_id_
    ) {
        const std::uint64_t missed_scans =
            scan_id -
            last_scan_id_ -
            1;

        if (
            missed_scans >
            options_.max_missed_scans
        ) {
            state_.reset();

            resetGeometry();

            has_scan_ =
                false;

            last_scan_id_ =
                0;
        }
    }

    const double safe_weight =
        std::max(
            0.0,
            weight
        );

    /*
     * Geometry accumulation is point-level.
     */
    if (safe_weight > 0.0) {
        sum_ +=
            safe_weight *
            point;

        sum_outer_ +=
            safe_weight *
            point *
            point.transpose();

        weight_sum_ +=
            safe_weight;
    }

    ++point_count_;

    /*
     * Duplicate points from one physical scan improve
     * geometry but do not create temporal support.
     */
    if (
        has_scan_ &&
        scan_id ==
            last_scan_id_
    ) {
        return false;
    }

    has_scan_ =
        true;

    last_scan_id_ =
        scan_id;

    return
        state_.observe(
            scan_id
        );
}

bool
CandidateVoxel::promoted() const noexcept {
    return
        state_.promoted();
}

bool CandidateVoxel::expired(
    const std::uint64_t current_scan_id
) const noexcept {
    return
        state_.expired(
            current_scan_id
        );
}

std::size_t
CandidateVoxel::observationScans() const noexcept {
    return
        state_.observationScans();
}

std::size_t
CandidateVoxel::pointCount() const noexcept {
    return
        point_count_;
}

double
CandidateVoxel::effectiveObservations() const noexcept {
    return
        weight_sum_;
}

Vec3 CandidateVoxel::mean() const {
    if (
        weight_sum_ <= 0.0
    ) {
        return
            Vec3::Zero();
    }

    return
        sum_ /
        weight_sum_;
}

Mat3 CandidateVoxel::covariance() const {
    if (
        weight_sum_ <= 0.0
    ) {
        return
            Mat3::Zero();
    }

    const Vec3 mu =
        mean();

    Mat3 covariance =
        sum_outer_ /
            weight_sum_ -
        mu *
            mu.transpose();

    covariance =
        0.5 *
        (
            covariance +
            covariance.transpose()
        );

    return covariance;
}

}  // namespace our_lio
