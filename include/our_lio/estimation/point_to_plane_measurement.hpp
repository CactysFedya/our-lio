#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cstddef>

namespace our_lio {

struct PointToPlaneMeasurementOptions {
    double max_plane_distance = 0.50;
    double huber_delta = 0.10;
    double measurement_std = 0.02;
};

struct PointToPlaneLinearization {
    Mat15 normal_matrix =
        Mat15::Zero();

    Vec15 gradient =
        Vec15::Zero();

    std::size_t correspondences = 0;

    double mean_absolute_residual = 0.0;
};

class PointToPlaneMeasurement {
public:
    [[nodiscard]]
    static PointToPlaneLinearization linearize(
        const PointCloud& scan,
        const VoxelMap& map,
        const Pose& pose,
        const PointToPlaneMeasurementOptions& options = {}
    );
};

}  // namespace our_lio
