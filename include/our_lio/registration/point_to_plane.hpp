#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cstddef>

namespace our_lio {

struct RegistrationOptions {
    std::size_t max_iterations = 20;

    double max_plane_distance = 0.5;

    double huber_delta = 0.15;

    double convergence_translation = 1e-5;

    double convergence_rotation = 1e-5;
};

struct RegistrationResult {
    Pose pose;

    bool converged = false;

    std::size_t iterations = 0;

    std::size_t correspondences = 0;

    double mean_absolute_residual = 0.0;

    Mat6 information = Mat6::Zero();
};

class PointToPlaneRegistration {
public:
    explicit PointToPlaneRegistration(
        RegistrationOptions options = {}
    );

    [[nodiscard]]
    RegistrationResult align(
        const PointCloud& scan,
        const VoxelMap& map,
        const Pose& initial_pose
    ) const;

private:
    RegistrationOptions options_;
};

}  // namespace our_lio
