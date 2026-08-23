#include "our_lio/registration/point_to_plane.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include <cmath>

namespace our_lio {

namespace {

Mat3 skew(const Vec3& v) {
    Mat3 out;

    out <<
         0.0,   -v.z(),  v.y(),
         v.z(),  0.0,   -v.x(),
        -v.y(),  v.x(),  0.0;

    return out;
}

double huberWeight(
    const double residual,
    const double delta
) {
    const double a = std::abs(residual);

    if (a <= delta || a < 1e-12) {
        return 1.0;
    }

    return delta / a;
}

Mat3 expSO3(const Vec3& omega) {
    const double theta = omega.norm();

    if (theta < 1e-12) {
        return Mat3::Identity() + skew(omega);
    }

    return Eigen::AngleAxisd(
        theta,
        omega / theta
    ).toRotationMatrix();
}

}  // namespace

PointToPlaneRegistration::PointToPlaneRegistration(
    RegistrationOptions options
)
    : options_(options) {}

RegistrationResult PointToPlaneRegistration::align(
    const PointCloud& scan,
    const VoxelMap& map,
    const Pose& initial_pose
) const {
    RegistrationResult result;

    result.pose = initial_pose;

    for (
        std::size_t iteration = 0;
        iteration < options_.max_iterations;
        ++iteration
    ) {
        Mat6 H = Mat6::Zero();
        Vec6 b = Vec6::Zero();

        std::size_t count = 0;
        double residual_sum = 0.0;

        for (const auto& point : scan) {
            const Vec3 rp =
                result.pose.rotation * point.position;

            const Vec3 world =
                rp + result.pose.translation;

            const auto surfel =
                map.findBestSurfel(
                    world,
                    options_.max_plane_distance
                );

            if (!surfel.has_value()) {
                continue;
            }

            const Vec3& n = surfel->normal;

            const double residual =
                n.dot(world - surfel->mean);

            const double weight =
                huberWeight(
                    residual,
                    options_.huber_delta
                );

            Eigen::Matrix<double, 1, 6> J;

            J.block<1, 3>(0, 0) =
                -n.transpose() *
                result.pose.rotation *
                skew(point.position);

            J.block<1, 3>(0, 3) =
                n.transpose();

            H.noalias() +=
                weight * J.transpose() * J;

            b.noalias() +=
                weight * J.transpose() * residual;

            residual_sum += std::abs(residual);
            ++count;
        }

        result.iterations = iteration + 1;
        result.correspondences = count;
        result.information = H;

        if (count < 20) {
            break;
        }

        result.mean_absolute_residual =
            residual_sum /
            static_cast<double>(count);

        H.diagonal().array() += 1e-6;

        const Vec6 delta =
            -H.ldlt().solve(b);

        if (!delta.allFinite()) {
            break;
        }

        const Vec3 d_rotation =
            delta.head<3>();

        const Vec3 d_translation =
            delta.tail<3>();

        result.pose.rotation =
            result.pose.rotation *
            expSO3(d_rotation);

        result.pose.translation +=
            d_translation;

        if (
            d_rotation.norm() <
                options_.convergence_rotation &&
            d_translation.norm() <
                options_.convergence_translation
        ) {
            result.converged = true;
            break;
        }
    }

    return result;
}

}  // namespace our_lio
