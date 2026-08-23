#include "our_lio/common/types.hpp"
#include "our_lio/map/voxel_map.hpp"
#include "our_lio/registration/point_to_plane.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makeRoom() {
    PointCloud cloud;

    constexpr double step = 0.10;

    for (double a = -3.0; a <= 3.0; a += step) {
        for (double b = -3.0; b <= 3.0; b += step) {
            cloud.push_back({
                Vec3(a, b, 0.0),
                0
            });

            cloud.push_back({
                Vec3(-3.0, a, b + 3.0),
                0
            });

            cloud.push_back({
                Vec3(3.0, a, b + 3.0),
                0
            });

            cloud.push_back({
                Vec3(a, -3.0, b + 3.0),
                0
            });

            cloud.push_back({
                Vec3(a, 3.0, b + 3.0),
                0
            });
        }
    }

    return cloud;
}

PointCloud transformIntoSensorFrame(
    const PointCloud& world_cloud,
    const Pose& sensor_pose
) {
    PointCloud scan;
    scan.reserve(world_cloud.size());

    const Pose inverse = sensor_pose.inverse();

    for (const auto& point : world_cloud) {
        Point p;

        p.position =
            inverse.transform(point.position);

        p.timestamp_ns =
            point.timestamp_ns;

        scan.push_back(p);
    }

    return scan;
}

double rotationErrorDegrees(
    const Mat3& estimated,
    const Mat3& truth
) {
    const Mat3 d =
        truth.transpose() * estimated;

    Eigen::AngleAxisd aa(d);

    return
        std::abs(aa.angle()) *
        180.0 /
        3.14159265358979323846;
}

}  // namespace

int main() {
    const PointCloud world =
        makeRoom();

    VoxelMap map(0.40);

    map.insert(world);
    map.finalize();

    Pose truth;

    truth.rotation =
        Eigen::AngleAxisd(
            2.0 *
            3.14159265358979323846 /
            180.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    truth.translation =
        Vec3(
            0.12,
            -0.08,
            0.05
        );

    const PointCloud scan =
        transformIntoSensorFrame(
            world,
            truth
        );

    RegistrationOptions options;

    options.max_iterations = 30;
    options.max_plane_distance = 0.60;
    options.huber_delta = 0.10;

    PointToPlaneRegistration registration(
        options
    );

    Pose initial;

    const RegistrationResult result =
        registration.align(
            scan,
            map,
            initial
        );

    const double translation_error =
        (
            result.pose.translation -
            truth.translation
        ).norm();

    const double rotation_error_deg =
        rotationErrorDegrees(
            result.pose.rotation,
            truth.rotation
        );

    std::cout
        << std::fixed
        << std::setprecision(6);

    std::cout
        << "OUR-LIO registration test\n";

    std::cout
        << "voxels: "
        << map.voxelCount()
        << '\n';

    std::cout
        << "iterations: "
        << result.iterations
        << '\n';

    std::cout
        << "correspondences: "
        << result.correspondences
        << '\n';

    std::cout
        << "converged: "
        << std::boolalpha
        << result.converged
        << '\n';

    std::cout
        << "mean |residual|: "
        << result.mean_absolute_residual
        << '\n';

    std::cout
        << "\ntruth translation:\n"
        << truth.translation.transpose()
        << '\n';

    std::cout
        << "estimated translation:\n"
        << result.pose.translation.transpose()
        << '\n';

    std::cout
        << "\ntranslation error: "
        << translation_error
        << " m\n";

    std::cout
        << "rotation error: "
        << rotation_error_deg
        << " deg\n";

    const bool ok =
        translation_error < 0.03 &&
        rotation_error_deg < 0.5;

    if (!ok) {
        std::cerr
            << "\nFAILED: registration error too large\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
