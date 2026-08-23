#include "our_lio/estimation/imu_integration.hpp"
#include "our_lio/lidar/deskewer.hpp"
#include "our_lio/map/voxel_map.hpp"
#include "our_lio/registration/point_to_plane.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace our_lio;

namespace {

constexpr double kPi =
    3.14159265358979323846;

PointCloud makeRoom() {
    PointCloud cloud;

    constexpr double step = 0.10;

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

Pose truthPose(
    const std::uint64_t timestamp_ns,
    const std::uint64_t duration_ns,
    const double yaw_rate
) {
    const double t =
        static_cast<double>(timestamp_ns) *
        1e-9;

    Pose pose;

    pose.rotation =
        Eigen::AngleAxisd(
            yaw_rate * t,
            Vec3::UnitZ()
        ).toRotationMatrix();

    /*
     * For this first integration test translation
     * is intentionally zero.
     *
     * Translation correction is still tested by
     * perturbing the registration initial guess.
     */
    pose.translation =
        Vec3::Zero();

    (void)duration_ns;

    return pose;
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
            Eigen::AngleAxisd(delta).angle()
        ) *
        180.0 /
        kPi;
}

}  // namespace

int main() {
    constexpr double g =
        9.80665;

    constexpr std::uint64_t scan_duration_ns =
        100'000'000ULL;  // 100 ms

    constexpr std::uint64_t imu_dt_ns =
        5'000'000ULL;  // 200 Hz

    /*
     * 20 deg/s for 100 ms:
     *
     * total scan motion = 2 degrees.
     */
    constexpr double yaw_rate =
        20.0 *
        kPi /
        180.0;

    /*
     * ------------------------------------------------
     * 1. Build static world map
     * ------------------------------------------------
     */

    const PointCloud world =
        makeRoom();

    VoxelMap map(0.40);

    map.insert(world);
    map.finalize();

    /*
     * ------------------------------------------------
     * 2. Generate synthetic IMU
     * ------------------------------------------------
     */

    std::vector<ImuSample> imu_samples;

    for (
        std::uint64_t timestamp = 0;
        timestamp <= scan_duration_ns;
        timestamp += imu_dt_ns
    ) {
        ImuSample sample;

        sample.timestamp_ns =
            timestamp;

        sample.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                g
            );

        sample.angular_velocity_rps =
            Vec3(
                0.0,
                0.0,
                yaw_rate
            );

        imu_samples.push_back(
            sample
        );
    }

    /*
     * ------------------------------------------------
     * 3. Integrate IMU and build pose history
     * ------------------------------------------------
     */

    ImuState initial_state;

    initial_state.timestamp_ns = 0;

    const ImuIntegrationResult imu_result =
        ImuIntegration::integrate(
            initial_state,
            imu_samples
        );

    /*
     * ------------------------------------------------
     * 4. Generate a LiDAR scan distorted by motion
     * ------------------------------------------------
     */

    PointCloud distorted_scan;

    distorted_scan.reserve(
        world.size()
    );

    for (
        std::size_t i = 0;
        i < world.size();
        ++i
    ) {
        const double alpha =
            world.size() > 1
                ? static_cast<double>(i) /
                    static_cast<double>(
                        world.size() - 1
                    )
                : 0.0;

        const auto timestamp =
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(
                    scan_duration_ns
                )
            );

        const Pose measurement_pose =
            truthPose(
                timestamp,
                scan_duration_ns,
                yaw_rate
            );

        const Pose world_to_sensor =
            measurement_pose.inverse();

        Point point;

        point.position =
            world_to_sensor.transform(
                world[i].position
            );

        point.timestamp_ns =
            timestamp;

        distorted_scan.push_back(
            point
        );
    }

    /*
     * ------------------------------------------------
     * 5. Deskew using IMU-generated pose history
     * ------------------------------------------------
     */

    const DeskewResult deskew_result =
        Deskewer::deskew(
            distorted_scan,
            imu_result.pose_history,
            scan_duration_ns
        );

    if (
        deskew_result.cloud.size() !=
        world.size()
    ) {
        std::cerr
            << "FAILED: deskew output size mismatch\n";

        return EXIT_FAILURE;
    }

    /*
     * ------------------------------------------------
     * 6. Measure deskew accuracy
     * ------------------------------------------------
     */

    const Pose truth_end =
        truthPose(
            scan_duration_ns,
            scan_duration_ns,
            yaw_rate
        );

    const Pose world_to_end =
        truth_end.inverse();

    double deskew_sum_error =
        0.0;

    double deskew_max_error =
        0.0;

    for (
        std::size_t i = 0;
        i < world.size();
        ++i
    ) {
        const Vec3 expected =
            world_to_end.transform(
                world[i].position
            );

        const double error =
            (
                deskew_result.cloud[i].position -
                expected
            ).norm();

        deskew_sum_error +=
            error;

        deskew_max_error =
            std::max(
                deskew_max_error,
                error
            );
    }

    const double deskew_mean_error =
        deskew_sum_error /
        static_cast<double>(
            world.size()
        );

    /*
     * ------------------------------------------------
     * 7. Use IMU end pose as registration prediction
     * ------------------------------------------------
     */

    Pose registration_initial =
        imu_result.final_state.pose;

    /*
     * Intentionally introduce an error.
     *
     * Registration must correct it.
     */
    registration_initial.translation +=
        Vec3(
            0.030,
            -0.020,
            0.010
        );

    registration_initial.rotation =
        registration_initial.rotation *
        Eigen::AngleAxisd(
            0.5 *
            kPi /
            180.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    /*
     * ------------------------------------------------
     * 8. LiDAR registration correction
     * ------------------------------------------------
     */

    RegistrationOptions options;

    options.max_iterations =
        30;

    options.max_plane_distance =
        0.60;

    options.huber_delta =
        0.10;

    PointToPlaneRegistration registration(
        options
    );

    const RegistrationResult registration_result =
        registration.align(
            deskew_result.cloud,
            map,
            registration_initial
        );

    /*
     * ------------------------------------------------
     * 9. Evaluate final pose
     * ------------------------------------------------
     */

    const double translation_error =
        (
            registration_result.pose.translation -
            truth_end.translation
        ).norm();

    const double rotation_error_deg =
        rotationErrorDegrees(
            registration_result.pose.rotation,
            truth_end.rotation
        );

    const double imu_rotation_error_deg =
        rotationErrorDegrees(
            imu_result.final_state.pose.rotation,
            truth_end.rotation
        );

    const double imu_translation_error =
        (
            imu_result.final_state.pose.translation -
            truth_end.translation
        ).norm();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO integrated pipeline test\n\n";

    std::cout
        << "world points: "
        << world.size()
        << '\n';

    std::cout
        << "map voxels: "
        << map.voxelCount()
        << '\n';

    std::cout
        << "IMU samples: "
        << imu_samples.size()
        << '\n';

    std::cout
        << "pose history samples: "
        << imu_result.pose_history.size()
        << '\n';

    std::cout
        << "\n--- Deskew ---\n";

    std::cout
        << "corrected points: "
        << deskew_result.corrected_points
        << '\n';

    std::cout
        << "dropped points: "
        << deskew_result.dropped_points
        << '\n';

    std::cout
        << "mean deskew error: "
        << deskew_mean_error
        << " m\n";

    std::cout
        << "max deskew error: "
        << deskew_max_error
        << " m\n";

    std::cout
        << "\n--- IMU prediction ---\n";

    std::cout
        << "translation error: "
        << imu_translation_error
        << " m\n";

    std::cout
        << "rotation error: "
        << imu_rotation_error_deg
        << " deg\n";

    std::cout
        << "\n--- Registration ---\n";

    std::cout
        << "converged: "
        << std::boolalpha
        << registration_result.converged
        << '\n';

    std::cout
        << "iterations: "
        << registration_result.iterations
        << '\n';

    std::cout
        << "correspondences: "
        << registration_result.correspondences
        << '\n';

    std::cout
        << "mean residual: "
        << registration_result.mean_absolute_residual
        << " m\n";

    std::cout
        << "\n--- Final pose ---\n";

    std::cout
        << "translation error: "
        << translation_error
        << " m\n";

    std::cout
        << "rotation error: "
        << rotation_error_deg
        << " deg\n";

    const bool ok =
        deskew_result.dropped_points == 0 &&
        deskew_mean_error < 1e-4 &&
        deskew_max_error < 1e-3 &&
        imu_translation_error < 1e-9 &&
        imu_rotation_error_deg < 1e-6 &&
        registration_result.converged &&
        translation_error < 0.01 &&
        rotation_error_deg < 0.1;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
