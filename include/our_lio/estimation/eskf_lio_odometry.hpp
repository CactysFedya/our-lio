#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/lidar/deskewer.hpp"
#include "our_lio/map/voxel_map.hpp"
#include "our_lio/motion/pose_history.hpp"
#include "our_lio/registration/point_to_plane.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace our_lio {

struct EskfLioOdometryOptions {
    double voxel_size = 0.40;

    RegistrationOptions registration;

    EskfNoise eskf_noise;

    Mat15 initial_covariance =
        Mat15::Identity() * 1e-3;

    Mat6 lidar_pose_covariance =
        Mat6::Identity() * 1e-4;
};

struct EskfLioProcessResult {
    bool success = false;

    Pose predicted_pose;
    Pose registration_pose;
    Pose corrected_pose;

    Vec3 estimated_gyro_bias =
        Vec3::Zero();

    Vec3 estimated_accel_bias =
        Vec3::Zero();

    DeskewResult deskew;

    RegistrationResult registration;

    Mat15 covariance =
        Mat15::Zero();

    std::size_t map_voxels = 0;
};

class EskfLioOdometry {
public:
    explicit EskfLioOdometry(
        EskfLioOdometryOptions options = {}
    );

    void initialize(
        const PointCloud& reference_cloud,
        const ImuState& initial_state
    );

    [[nodiscard]]
    EskfLioProcessResult process(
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
    bool initialized() const noexcept;

private:
    [[nodiscard]]
    static PointCloud transformCloud(
        const PointCloud& cloud,
        const Pose& pose
    );

    EskfLioOdometryOptions options_;

    VoxelMap map_;

    PointToPlaneRegistration registration_;

    ImuState state_;

    Mat15 covariance_;

    bool initialized_ = false;
};

}  // namespace our_lio
