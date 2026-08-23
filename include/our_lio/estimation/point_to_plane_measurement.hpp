#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <Eigen/Core>

#include <cstddef>

namespace our_lio {

struct PointToPlaneMeasurementOptions {
    double max_plane_distance = 0.50;

    double huber_delta = 0.10;

    /*
     * Base LiDAR point-to-plane standard deviation.
     *
     * V3 behavior:
     * every correspondence uses this constant value.
     */
    double measurement_std = 0.02;

    /*
     * Geometry-aware map uncertainty.
     *
     * IMPORTANT:
     * default = 0.0 preserves the frozen V3 behavior.
     *
     * V3.1 will explicitly enable this.
     */
    double map_covariance_scale = 0.0;

    double min_variance = 1e-8;

    double max_variance = 1.0;

    /*
     * Relative threshold used only for observability
     * diagnostics.
     */
    double degeneracy_relative_threshold = 1e-5;
};

struct PointToPlaneLinearization {
    Mat15 normal_matrix =
        Mat15::Zero();

    Vec15 gradient =
        Vec15::Zero();

    std::size_t correspondences = 0;

    double mean_absolute_residual = 0.0;

    /*
     * Geometry-aware diagnostics.
     */
    double mean_effective_std = 0.0;

    Mat6 pose_information =
        Mat6::Zero();

    Eigen::Matrix<double, 6, 1>
        pose_information_eigenvalues =
            Eigen::Matrix<double, 6, 1>::Zero();

    std::size_t observable_directions = 0;

    double information_condition_ratio = 0.0;

    bool degenerate = true;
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
