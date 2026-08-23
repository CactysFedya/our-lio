#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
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

    const double sensor_variance =
        options.measurement_std *
        options.measurement_std;

    if (sensor_variance <= 0.0) {
        return result;
    }

    double residual_sum = 0.0;
    double std_sum = 0.0;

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

        /*
         * Right perturbation:
         *
         * R' = R Exp(dtheta)
         *
         * r =
         * n^T(Rp + t - mu)
         */

        Eigen::Matrix<double, 1, 15>
            jacobian =
                Eigen::Matrix<double, 1, 15>::Zero();

        jacobian.block<1, 3>(
            0,
            0
        ) =
            -normal.transpose() *
            pose.rotation *
            skew(
                point.position
            );

        jacobian.block<1, 3>(
            0,
            3
        ) =
            normal.transpose();

        /*
         * ------------------------------------------------
         * Geometry-aware measurement variance
         * ------------------------------------------------
         *
         * Surfel covariance describes the spatial
         * dispersion of samples in the voxel.
         *
         * Along the surface normal:
         *
         * sigma_map^2 = n^T Sigma_map n
         *
         * Because registration uses the surfel mean,
         * uncertainty of that mean decreases with the
         * number of observations.
         *
         * V3 compatibility:
         *
         * map_covariance_scale == 0
         *
         * gives exactly the old constant-variance
         * measurement model.
         */

        double map_normal_variance = 0.0;

        if (
            options.map_covariance_scale > 0.0 &&
            surfel->observations > 0
        ) {
            map_normal_variance =
                normal.dot(
                    surfel->covariance *
                    normal
                );

            map_normal_variance =
                std::max(
                    0.0,
                    map_normal_variance
                );

            map_normal_variance /=
                static_cast<double>(
                    surfel->observations
                );
        }

        double effective_variance =
            sensor_variance +
            options.map_covariance_scale *
                map_normal_variance;

        effective_variance =
            std::clamp(
                effective_variance,
                options.min_variance,
                options.max_variance
            );

        const double effective_std =
            std::sqrt(
                effective_variance
            );

        const double robust_weight =
            huberWeight(
                residual,
                options.huber_delta
            );

        const double information_weight =
            robust_weight /
            effective_variance;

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

        std_sum +=
            effective_std;

        ++result.correspondences;
    }

    if (result.correspondences == 0) {
        return result;
    }

    result.mean_absolute_residual =
        residual_sum /
        static_cast<double>(
            result.correspondences
        );

    result.mean_effective_std =
        std_sum /
        static_cast<double>(
            result.correspondences
        );

    /*
     * ------------------------------------------------
     * Pose observability diagnostics
     * ------------------------------------------------
     *
     * LiDAR measurement directly observes the first
     * six error-state dimensions:
     *
     * [dtheta, dp]
     */

    result.pose_information =
        result.normal_matrix.block<6, 6>(
            0,
            0
        );

    Eigen::SelfAdjointEigenSolver<Mat6>
        eigen_solver(
            result.pose_information
        );

    if (
        eigen_solver.info() !=
        Eigen::Success
    ) {
        result.degenerate = true;
        return result;
    }

    result.pose_information_eigenvalues =
        eigen_solver.eigenvalues();

    const Mat6 pose_information_eigenvectors =
        eigen_solver.eigenvectors();

    const double maximum_eigenvalue =
        std::max(
            0.0,
            result.pose_information_eigenvalues.maxCoeff()
        );

    if (maximum_eigenvalue <= 0.0) {
        result.degenerate = true;
        return result;
    }

    const double threshold =
        maximum_eigenvalue *
        options.degeneracy_relative_threshold;

    for (
        Eigen::Index i = 0;
        i <
        result.pose_information_eigenvalues.size();
        ++i
    ) {
        if (
            result.pose_information_eigenvalues(i) >
            threshold
        ) {
            ++result.observable_directions;

            const Eigen::Matrix<double, 6, 1>
                direction =
                    pose_information_eigenvectors.col(i);

            result.pose_observability_projector.noalias() +=
                direction *
                direction.transpose();
        }
    }

    const double minimum_eigenvalue =
        std::max(
            0.0,
            result.pose_information_eigenvalues.minCoeff()
        );

    result.information_condition_ratio =
        minimum_eigenvalue /
        maximum_eigenvalue;

    result.degenerate =
        result.observable_directions < 6;

    /*
     * ------------------------------------------------
     * Optional degeneracy protection
     * ------------------------------------------------
     *
     * LiDAR directly observes only pose error:
     *
     * [dtheta, dp].
     *
     * Remove information along weak/unobservable
     * directions before it reaches the ESKF.
     *
     * The IMU prior remains untouched and therefore
     * continues propagating those directions.
     */

    if (
        options.project_degenerate_directions &&
        result.degenerate
    ) {
        const Mat6 pose_normal =
            result.normal_matrix.block<6, 6>(
                0,
                0
            );

        const Eigen::Matrix<double, 6, 1>
            pose_gradient =
                result.gradient.head<6>();

        result.normal_matrix.block<6, 6>(
            0,
            0
        ) =
            result.pose_observability_projector *
            pose_normal *
            result.pose_observability_projector;

        result.gradient.head<6>() =
            result.pose_observability_projector *
            pose_gradient;
    }

    return result;
}

}  // namespace our_lio
