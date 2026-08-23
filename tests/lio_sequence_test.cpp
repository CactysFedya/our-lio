#include "our_lio/estimation/lio_odometry.hpp"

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
    10.0 *
    kPi /
    180.0;

constexpr double kGyroMeasurementBias =
    0.5 *
    kPi /
    180.0;

const Vec3 kVelocityWorld(
    0.40,
    0.10,
    0.0
);

PointCloud makeEnvironment() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    /*
     * Ground.
     */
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
                Vec3(
                    x,
                    y,
                    0.0
                ),
                0
            });
        }
    }

    /*
     * X walls.
     */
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
                Vec3(
                    -4.0,
                    y,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    4.0,
                    y,
                    z
                ),
                0
            });
        }
    }

    /*
     * Y walls.
     */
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
                Vec3(
                    x,
                    -4.0,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    x,
                    4.0,
                    z
                ),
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
        ) *
        1e-9;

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
    const std::uint64_t scan_start_ns,
    const std::uint64_t scan_end_ns
) {
    PointCloud scan;

    scan.reserve(
        world.size()
    );

    const std::uint64_t duration_ns =
        scan_end_ns -
        scan_start_ns;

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
            scan_start_ns +
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(
                    duration_ns
                )
            );

        const Pose sensor_pose =
            truthPose(
                timestamp
            );

        const Pose world_to_sensor =
            sensor_pose.inverse();

        Point point;

        point.position =
            world_to_sensor.transform(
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

        /*
         * Constant world velocity:
         * no translational acceleration.
         *
         * Yaw rotation does not change gravity in
         * the body Z direction.
         */
        sample.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                kGravity
            );

        /*
         * Deliberately biased gyro measurement.
         */
        sample.angular_velocity_rps =
            Vec3(
                0.0,
                0.0,
                kYawRate +
                    kGyroMeasurementBias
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
        8;

    const PointCloud world =
        makeEnvironment();

    /*
     * ------------------------------------------------
     * Initial map at t = 0.
     * ------------------------------------------------
     */

    ImuState initial_state;

    initial_state.timestamp_ns =
        0;

    initial_state.pose =
        truthPose(0);

    initial_state.velocity =
        kVelocityWorld;

    LioOdometryOptions options;

    options.voxel_size =
        0.40;

    options.registration.max_iterations =
        20;

    options.registration.max_plane_distance =
        0.50;

    options.registration.huber_delta =
        0.10;

    LioOdometry odometry(
        options
    );

    /*
     * At t=0 sensor frame == world frame.
     */
    odometry.initialize(
        world,
        initial_state
    );

    if (!odometry.initialized()) {
        std::cerr
            << "FAILED: initialization\n";

        return EXIT_FAILURE;
    }

    double max_translation_error =
        0.0;

    double max_rotation_error =
        0.0;

    double max_prediction_rotation_error =
        0.0;

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO continuous odometry test\n\n";

    std::cout
        << "environment points: "
        << world.size()
        << '\n';

    std::cout
        << "initial voxels: "
        << odometry.map().voxelCount()
        << "\n\n";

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

        const LioProcessResult result =
            odometry.process(
                raw_scan,
                imu,
                end_ns
            );

        if (!result.success) {
            std::cerr
                << "FAILED: scan "
                << scan_index
                << '\n';

            return EXIT_FAILURE;
        }

        const Pose truth =
            truthPose(
                end_ns
            );

        const double prediction_rotation_error =
            rotationErrorDegrees(
                result.predicted_pose.rotation,
                truth.rotation
            );

        const double translation_error =
            (
                result.corrected_pose.translation -
                truth.translation
            ).norm();

        const double rotation_error =
            rotationErrorDegrees(
                result.corrected_pose.rotation,
                truth.rotation
            );

        max_prediction_rotation_error =
            std::max(
                max_prediction_rotation_error,
                prediction_rotation_error
            );

        max_translation_error =
            std::max(
                max_translation_error,
                translation_error
            );

        max_rotation_error =
            std::max(
                max_rotation_error,
                rotation_error
            );

        std::cout
            << "scan "
            << (scan_index + 1)
            << "/" << scan_count
            << " | pred rot err: "
            << prediction_rotation_error
            << " deg"
            << " | final trans err: "
            << translation_error
            << " m"
            << " | final rot err: "
            << rotation_error
            << " deg"
            << " | corr: "
            << result.registration.correspondences
            << " | voxels: "
            << result.map_voxels
            << '\n';
    }

    const std::uint64_t final_timestamp_ns =
        static_cast<std::uint64_t>(
            scan_count
        ) *
        scan_duration_ns;

    const Pose final_truth =
        truthPose(
            final_timestamp_ns
        );

    const Pose final_estimate =
        odometry.state().pose;

    const double final_translation_error =
        (
            final_estimate.translation -
            final_truth.translation
        ).norm();

    const double final_rotation_error =
        rotationErrorDegrees(
            final_estimate.rotation,
            final_truth.rotation
        );

    std::cout
        << "\n--- Sequence result ---\n";

    std::cout
        << "duration: "
        << static_cast<double>(
            final_timestamp_ns
        ) *
            1e-9
        << " s\n";

    std::cout
        << "max IMU prediction rotation error: "
        << max_prediction_rotation_error
        << " deg\n";

    std::cout
        << "max corrected translation error: "
        << max_translation_error
        << " m\n";

    std::cout
        << "max corrected rotation error: "
        << max_rotation_error
        << " deg\n";

    std::cout
        << "final translation error: "
        << final_translation_error
        << " m\n";

    std::cout
        << "final rotation error: "
        << final_rotation_error
        << " deg\n";

    std::cout
        << "final map voxels: "
        << odometry.map().voxelCount()
        << '\n';

    /*
     * Prediction should visibly contain gyro drift,
     * while LiDAR registration should correct it.
     */
    const bool ok =
        max_prediction_rotation_error >
            0.02 &&
        max_translation_error <
            0.02 &&
        max_rotation_error <
            0.10 &&
        final_translation_error <
            0.02 &&
        final_rotation_error <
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
