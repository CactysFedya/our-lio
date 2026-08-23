#include "our_lio/estimation/lio_odometry.hpp"

namespace our_lio {

LioOdometry::LioOdometry(
    LioOdometryOptions options
)
    : options_(options),
      map_(options.voxel_size),
      registration_(options.registration) {}

PointCloud LioOdometry::transformCloud(
    const PointCloud& cloud,
    const Pose& pose
) {
    PointCloud transformed;

    transformed.reserve(
        cloud.size()
    );

    for (const auto& point : cloud) {
        Point output;

        output.position =
            pose.transform(
                point.position
            );

        output.timestamp_ns =
            point.timestamp_ns;

        transformed.push_back(
            output
        );
    }

    return transformed;
}

void LioOdometry::initialize(
    const PointCloud& reference_cloud,
    const ImuState& initial_state
) {
    map_.clear();

    state_ =
        initial_state;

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

LioProcessResult LioOdometry::process(
    const PointCloud& raw_scan,
    const std::vector<ImuSample>& imu_samples,
    const std::uint64_t reference_timestamp_ns
) {
    LioProcessResult result;

    if (
        !initialized_ ||
        raw_scan.empty() ||
        imu_samples.size() < 2
    ) {
        return result;
    }

    /*
     * --------------------------------------------
     * 1. IMU prediction
     * --------------------------------------------
     */

    const ImuIntegrationResult imu_result =
        ImuIntegration::integrate(
            state_,
            imu_samples
        );

    result.predicted_pose =
        imu_result.final_state.pose;

    /*
     * --------------------------------------------
     * 2. Motion compensation
     * --------------------------------------------
     */

    result.deskew =
        Deskewer::deskew(
            raw_scan,
            imu_result.pose_history,
            reference_timestamp_ns
        );

    if (
        result.deskew.cloud.empty() ||
        result.deskew.dropped_points != 0
    ) {
        return result;
    }

    /*
     * --------------------------------------------
     * 3. Scan-to-map correction
     * --------------------------------------------
     */

    result.registration =
        registration_.align(
            result.deskew.cloud,
            map_,
            result.predicted_pose
        );

    if (
        result.registration.correspondences < 20
    ) {
        return result;
    }

    result.corrected_pose =
        result.registration.pose;

    /*
     * --------------------------------------------
     * 4. Correct propagated state
     *
     * V1 corrects pose only.
     *
     * Velocity and IMU biases remain the propagated
     * values. A tightly-coupled error-state filter
     * will replace this later.
     * --------------------------------------------
     */

    state_ =
        imu_result.final_state;

    state_.pose =
        result.corrected_pose;

    /*
     * --------------------------------------------
     * 5. Insert corrected static scan into map
     * --------------------------------------------
     */

    const PointCloud world_cloud =
        transformCloud(
            result.deskew.cloud,
            state_.pose
        );

    map_.insert(
        world_cloud
    );

    map_.finalize();

    result.map_voxels =
        map_.voxelCount();

    result.success = true;

    return result;
}

const ImuState&
LioOdometry::state() const noexcept {
    return state_;
}

const VoxelMap&
LioOdometry::map() const noexcept {
    return map_;
}

bool
LioOdometry::initialized() const noexcept {
    return initialized_;
}

}  // namespace our_lio
