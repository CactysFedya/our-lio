#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

constexpr double kPi =
    3.14159265358979323846;

PointCloud makeRoom() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    for (
        double a = -3.0;
        a <= 3.0;
        a += step
    ) {
        for (
            double b = -3.0;
            b <= 3.0;
            b += step
        ) {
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

PointCloud makeScan(
    const PointCloud& world,
    const Pose& sensor_pose
) {
    PointCloud scan;

    scan.reserve(
        world.size()
    );

    const Pose world_to_sensor =
        sensor_pose.inverse();

    for (const auto& point : world) {
        Point output;

        output.position =
            world_to_sensor.transform(
                point.position
            );

        output.timestamp_ns =
            point.timestamp_ns;

        scan.push_back(
            output
        );
    }

    return scan;
}

double rotationErrorDegrees(
    const Mat3& estimated,
    const Mat3& truth
) {
    const Mat3 delta =
        truth.transpose() *
        estimated;

    return
        std::abs(
            Eigen::AngleAxisd(
                delta
            ).angle()
        ) *
        180.0 /
        kPi;
}

}  // namespace

int main() {
    const PointCloud world =
        makeRoom();

    VoxelMap map(
        0.40
    );

    map.insert(
        world
    );

    map.finalize();

    Pose truth;

    truth.translation =
        Vec3(
            0.12,
            -0.08,
            0.05
        );

    truth.rotation =
        Eigen::AngleAxisd(
            2.0 *
            kPi /
            180.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    const PointCloud scan =
        makeScan(
            world,
            truth
        );

    /*
     * Predicted state is deliberately wrong.
     */
    ImuState initial_state;

    initial_state.pose =
        truth;

    initial_state.pose.translation +=
        Vec3(
            0.030,
            -0.020,
            0.010
        );

    initial_state.pose.rotation =
        initial_state.pose.rotation *
        Eigen::AngleAxisd(
            0.5 *
            kPi /
            180.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    Mat15 covariance =
        Mat15::Identity() *
        1e-4;

    covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() *
        1e-2;

    covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() *
        1e-2;

    ErrorStateFilter filter(
        initial_state,
        covariance
    );

    const double before_translation_error =
        (
            filter.state().pose.translation -
            truth.translation
        ).norm();

    const double before_rotation_error =
        rotationErrorDegrees(
            filter.state().pose.rotation,
            truth.rotation
        );

    PointToPlaneMeasurementOptions options;

    options.max_plane_distance =
        0.60;

    options.huber_delta =
        0.10;

    options.measurement_std =
        0.02;

    const PointToPlaneLinearization linearization =
        PointToPlaneMeasurement::linearize(
            scan,
            map,
            filter.state().pose,
            options
        );

    if (
        linearization.correspondences <
        1000
    ) {
        std::cerr
            << "FAILED: insufficient correspondences\n";

        return EXIT_FAILURE;
    }

    filter.correctLinearizedLeastSquares(
        linearization.normal_matrix,
        linearization.gradient
    );

    const double after_translation_error =
        (
            filter.state().pose.translation -
            truth.translation
        ).norm();

    const double after_rotation_error =
        rotationErrorDegrees(
            filter.state().pose.rotation,
            truth.rotation
        );

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO raw point-to-plane ESKF test\n\n";

    std::cout
        << "correspondences: "
        << linearization.correspondences
        << '\n';

    std::cout
        << "mean residual: "
        << linearization.mean_absolute_residual
        << " m\n";

    std::cout
        << "\ntranslation error before: "
        << before_translation_error
        << " m\n";

    std::cout
        << "translation error after:  "
        << after_translation_error
        << " m\n";

    std::cout
        << "\nrotation error before: "
        << before_rotation_error
        << " deg\n";

    std::cout
        << "rotation error after:  "
        << after_rotation_error
        << " deg\n";

    const bool ok =
        after_translation_error <
            before_translation_error &&
        after_rotation_error <
            before_rotation_error &&
        after_translation_error <
            0.01 &&
        after_rotation_error <
            0.10;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
