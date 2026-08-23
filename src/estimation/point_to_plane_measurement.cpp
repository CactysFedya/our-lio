#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <cmath>

namespace our_lio {

namespace {

Mat3 skew(
    const Vec3& value
) {
    Mat3 result;

    result <<
         0.0,       -value.z(),  value.y(),
         value.z(),  0.0,       -value.x(),
        -value.y(),  value.x(),  0.0;

    return result;
}

double huberWeight(
    const double residual,
    const double delta
) {
    const double absolute =
        std::abs(residual);

    if (
        absolute <= delta ||
        absolute < 1e-12
    ) {
        return 1.0;
    }

    return delta / absolute;
}

}  // namespace

PointToPlaneLinearization
PointToPlaneMeasurement::linearize(
    const PointCloud& scan,
    const VoxelMap& map,
    const Pose& pose,
    const PointToPlaneMeasurementOptions& options
) {
    PointToPlaneLinearization result;

    const double variance =
        options.measurement_std *
        options.measurement_std;

    if (variance <= 0.0) {
        return result;
    }

    double residual_sum = 0.0;

    for (const auto& point : scan) {
        const Vec3 rotated =
            pose.rotation *
            point.position;

        const Vec3 point_world =
            rotated +
            pose.translation;

        const auto surfel =
            map.findBestSurfel(
                point_world,
                options.max_plane_distance
            );

        if (!surfel.has_value()) {
            continue;
        }

        const Vec3& normal =
            surfel->normal;

        const double residual =
            normal.dot(
                point_world -
                surfel->mean
            );

        Eigen::Matrix<double, 1, 15>
            jacobian =
                Eigen::Matrix<double, 1, 15>::Zero();

        jacobian.block<1, 3>(
            0,
            0
        ) =
            -normal.transpose() *
            pose.rotation *
            skew(point.position);

        jacobian.block<1, 3>(
            0,
            3
        ) =
            normal.transpose();

        const double robust_weight =
            huberWeight(
                residual,
                options.huber_delta
            );

        const double information_weight =
            robust_weight /
            variance;

        result.normal_matrix.noalias() +=
            information_weight *
            jacobian.transpose() *
            jacobian;

        result.gradient.noalias() +=
            information_weight *
            jacobian.transpose() *
            residual;

        residual_sum +=
            std::abs(residual);

        ++result.correspondences;
    }

    if (result.correspondences > 0) {
        result.mean_absolute_residual =
            residual_sum /
            static_cast<double>(
                result.correspondences
            );
    }

    return result;
}

}  // namespace our_lio
