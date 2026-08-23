#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/estimation/imu_integration.hpp"
#include "our_lio/imu/imu_propagator.hpp"
#include "our_lio/lidar/deskewer.hpp"
#include "our_lio/map/voxel_map.hpp"
#include "our_lio/registration/point_to_plane.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace our_lio {

struct LioOdometryOptions {
    double voxel_size = 0.40;

    RegistrationOptions registration;
};

struct LioProcessResult {
    bool success = false;

    Pose predicted_pose;
    Pose corrected_pose;

    DeskewResult deskew;

    RegistrationResult registration;

    std::size_t map_voxels = 0;
};

class LioOdometry {
public:
    explicit LioOdometry(
        LioOdometryOptions options = {}
    );

    void initialize(
        const PointCloud& reference_cloud,
        const ImuState& initial_state
    );

    [[nodiscard]]
    LioProcessResult process(
        const PointCloud& raw_scan,
        const std::vector<ImuSample>& imu_samples,
        std::uint64_t reference_timestamp_ns
    );

    [[nodiscard]]
    const ImuState& state() const noexcept;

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

    LioOdometryOptions options_;

    VoxelMap map_;

    PointToPlaneRegistration registration_;

    ImuState state_;

    bool initialized_ = false;
};

}  // namespace our_lio
