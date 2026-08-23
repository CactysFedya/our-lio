#include "our_lio/estimation/eskf_lio_odometry.hpp"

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

constexpr double kGravity =
    9.80665;

constexpr double kYawRate =
    10.0 * kPi / 180.0;

/*
 * True sensor gyro bias:
 *
 * 0.5 deg/s
 */
constexpr double kGyroBias =
    0.5 * kPi / 180.0;

const Vec3 kVelocityWorld(
    0.40,
    0.10,
    0.0
);

PointCloud makeEnvironment() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    for (
        double x = -4.0;
        x <= 4.0;
        x += step
    ) {
        for (
            double y = -4.0;
            y <= 4.0;
            y += step
        ) {
            cloud.push_back({
                Vec3(x, y, 0.0),
                0
            });
        }
    }

    for (
        double y = -4.0;
        y <= 4.0;
        y += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            cloud.push_back({
                Vec3(-4.0, y, z),
                0
            });

            cloud.push_back({
                Vec3(4.0, y, z),
                0
            });
        }
    }

    for (
        double x = -4.0;
        x <= 4.0;
        x += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            cloud.push_back({
                Vec3(x, -4.0, z),
                0
            });

            cloud.push_back({
                Vec3(x, 4.0, z),
                0
            });
        }
    }

    return cloud;
}

Pose truthPose(
    const std::uint64_t timestamp_ns
) {
    const double t =
        static_cast<double>(
            timestamp_ns
        ) * 1e-9;

    Pose pose;

    pose.translation =
        kVelocityWorld * t;

    pose.rotation =
        Eigen::AngleAxisd(
            kYawRate * t,
            Vec3::UnitZ()
        ).toRotationMatrix();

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
            Eigen::AngleAxisd(
                delta
            ).angle()
        ) *
        180.0 /
        kPi;
}

PointCloud makeRawScan(
    const PointCloud& world,
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    PointCloud scan;

    scan.reserve(
        world.size()
    );

    const std::uint64_t duration_ns =
        end_ns -
        start_ns;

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
            start_ns +
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(
                    duration_ns
                )
            );

        const Pose pose =
            truthPose(
                timestamp
            );

        Point point;

        point.position =
            pose.inverse().transform(
                world[i].position
            );

        point.timestamp_ns =
            timestamp;

        scan.push_back(
            point
        );
    }

    return scan;
}

std::vector<ImuSample> makeImu(
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    constexpr std::uint64_t dt_ns =
        5'000'000ULL;

    std::vector<ImuSample> samples;

    for (
        std::uint64_t timestamp = start_ns;
        timestamp <= end_ns;
        timestamp += dt_ns
    ) {
        ImuSample sample;

        sample.timestamp_ns =
            timestamp;

        sample.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                kGravity
            );

        sample.angular_velocity_rps =
            Vec3(
                0.0,
                0.0,
                kYawRate +
                    kGyroBias
            );

        samples.push_back(
            sample
        );
    }

    return samples;
}

}  // namespace

int main() {
    constexpr std::uint64_t scan_duration_ns =
        100'000'000ULL;

    constexpr int scan_count =
        12;

    const PointCloud world =
        makeEnvironment();

    ImuState initial_state;

    initial_state.timestamp_ns =
        0;

    initial_state.pose =
        truthPose(0);

    initial_state.velocity =
        kVelocityWorld;

    EskfLioOdometryOptions options;

    options.voxel_size =
        0.40;

    options.registration.max_iterations =
        20;

    options.registration.max_plane_distance =
        0.50;

    options.registration.huber_delta =
        0.10;

    /*
     * Important:
     * start uncertain about gyro bias.
     */
    options.initial_covariance =
        Mat15::Identity() *
        1e-4;

    options.initial_covariance.block<3, 3>(
        9,
        9
    ) =
        Mat3::Identity() *
        1e-2;

    /*
     * LiDAR registration pose measurement
     * covariance.
     */
    options.lidar_pose_covariance =
        Mat6::Zero();

    constexpr double rotation_std =
        0.001;

    constexpr double translation_std =
        0.005;

    options.lidar_pose_covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() *
        rotation_std *
        rotation_std;

    options.lidar_pose_covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() *
        translation_std *
        translation_std;

    EskfLioOdometry odometry(
        options
    );

    odometry.initialize(
        world,
        initial_state
    );

    double first_prediction_error =
        0.0;

    double last_prediction_error =
        0.0;

    double max_final_translation_error =
        0.0;

    double max_final_rotation_error =
        0.0;

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO ESKF continuous test\n\n";

    std::cout
        << "true gyro bias: "
        << kGyroBias
        << " rad/s\n\n";

    for (
        int scan_index = 0;
        scan_index < scan_count;
        ++scan_index
    ) {
        const std::uint64_t start_ns =
            static_cast<std::uint64_t>(
                scan_index
            ) *
            scan_duration_ns;

        const std::uint64_t end_ns =
            static_cast<std::uint64_t>(
                scan_index + 1
            ) *
            scan_duration_ns;

        const PointCloud raw_scan =
            makeRawScan(
                world,
                start_ns,
                end_ns
            );

        const std::vector<ImuSample> imu =
            makeImu(
                start_ns,
                end_ns
            );

        const EskfLioProcessResult result =
            odometry.process(
                raw_scan,
                imu,
                end_ns
            );

        if (!result.success) {
            std::cerr
                << "FAILED: scan "
                << scan_index + 1
                << '\n';

            return EXIT_FAILURE;
        }

        const Pose truth =
            truthPose(
                end_ns
            );

        const double prediction_error =
            rotationErrorDegrees(
                result.predicted_pose.rotation,
                truth.rotation
            );

        const double final_translation_error =
            (
                result.corrected_pose.translation -
                truth.translation
            ).norm();

        const double final_rotation_error =
            rotationErrorDegrees(
                result.corrected_pose.rotation,
                truth.rotation
            );

        if (scan_index == 0) {
            first_prediction_error =
                prediction_error;
        }

        last_prediction_error =
            prediction_error;

        max_final_translation_error =
            std::max(
                max_final_translation_error,
                final_translation_error
            );

        max_final_rotation_error =
            std::max(
                max_final_rotation_error,
                final_rotation_error
            );

        std::cout
            << "scan "
            << (scan_index + 1)
            << "/"
            << scan_count
            << " | pred err: "
            << prediction_error
            << " deg"
            << " | final err: "
            << final_rotation_error
            << " deg"
            << " | bg_z: "
            << result.estimated_gyro_bias.z()
            << " rad/s"
            << " | corr: "
            << result.registration.correspondences
            << '\n';
    }

    const double estimated_bias =
        odometry.state().gyro_bias.z();

    const double bias_error =
        std::abs(
            estimated_bias -
            kGyroBias
        );

    std::cout
        << "\n--- ESKF sequence result ---\n";

    std::cout
        << "first prediction error: "
        << first_prediction_error
        << " deg\n";

    std::cout
        << "last prediction error:  "
        << last_prediction_error
        << " deg\n";

    std::cout
        << "true gyro bias:         "
        << kGyroBias
        << " rad/s\n";

    std::cout
        << "estimated gyro bias:    "
        << estimated_bias
        << " rad/s\n";

    std::cout
        << "gyro bias error:        "
        << bias_error
        << " rad/s\n";

    std::cout
        << "max translation error:  "
        << max_final_translation_error
        << " m\n";

    std::cout
        << "max rotation error:     "
        << max_final_rotation_error
        << " deg\n";

    /*
     * Core expectation:
     *
     * ESKF learns a substantial part of the
     * systematic gyro bias, and prediction improves.
     *
     * Thresholds are intentionally not overly strict
     * for this first coupled synthetic test.
     */
    const bool ok =
        first_prediction_error >
            0.02 &&
        last_prediction_error <
            first_prediction_error &&
        estimated_bias >
            0.002 &&
        bias_error <
            0.007 &&
        max_final_translation_error <
            0.02 &&
        max_final_rotation_error <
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
