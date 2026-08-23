#include "our_lio/estimation/eskf_lio_odometry.hpp"

namespace our_lio {

EskfLioOdometry::EskfLioOdometry(
    EskfLioOdometryOptions options
)
    : options_(options),
      map_(options.voxel_size),
      registration_(options.registration),
      covariance_(options.initial_covariance) {}

PointCloud EskfLioOdometry::transformCloud(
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

void EskfLioOdometry::initialize(
    const PointCloud& reference_cloud,
    const ImuState& initial_state
) {
    map_.clear();

    state_ =
        initial_state;

    covariance_ =
        options_.initial_covariance;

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

EskfLioProcessResult
EskfLioOdometry::process(
    const PointCloud& raw_scan,
    const std::vector<ImuSample>& imu_samples,
    const std::uint64_t reference_timestamp_ns
) {
    EskfLioProcessResult result;

    if (
        !initialized_ ||
        raw_scan.empty() ||
        imu_samples.size() < 2
    ) {
        return result;
    }

    /*
     * --------------------------------------------
     * 1. Persistent ESKF state → local filter
     * --------------------------------------------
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
     * --------------------------------------------
     * 2. IMU prediction over the scan
     * --------------------------------------------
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
     * --------------------------------------------
     * 3. Deskew with predicted trajectory
     * --------------------------------------------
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
     * --------------------------------------------
     * 4. LiDAR scan-to-map registration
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

    result.registration_pose =
        result.registration.pose;

    /*
     * --------------------------------------------
     * 5. Treat registration result as pose
     *    observation for the ESKF.
     *
     * This is still a loosely coupled measurement
     * architecture.
     *
     * Later raw point-to-plane residuals will enter
     * the iterated filter directly.
     * --------------------------------------------
     */

    filter.correctPose(
        result.registration_pose,
        options_.lidar_pose_covariance
    );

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
     * --------------------------------------------
     * 6. Update local map using corrected state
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
EskfLioOdometry::state() const noexcept {
    return state_;
}

const Mat15&
EskfLioOdometry::covariance() const noexcept {
    return covariance_;
}

const VoxelMap&
EskfLioOdometry::map() const noexcept {
    return map_;
}

bool
EskfLioOdometry::initialized() const noexcept {
    return initialized_;
}

}  // namespace our_lio
