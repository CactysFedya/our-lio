#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

using namespace our_lio;

namespace {

constexpr double kGravity =
    9.80665;

/*
 * Deliberate accelerometer measurement bias.
 *
 * True platform is stationary.
 */
constexpr double kAccelBiasX =
    0.25;

constexpr double kAccelBiasY =
    0.25;

PointCloud makeWeakCorridor() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    /*
     * Floor.
     *
     * Corridor axis = X.
     */
    for (
        double x = -8.0;
        x <= 8.0;
        x += step
    ) {
        for (
            double y = -2.0;
            y <= 2.0;
            y += step
        ) {
            cloud.push_back({
                Vec3(x, y, 0.0),
                0
            });
        }
    }

    /*
     * Parallel side walls.
     */
    for (
        double x = -8.0;
        x <= 8.0;
        x += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            cloud.push_back({
                Vec3(x, -2.0, z),
                0
            });

            cloud.push_back({
                Vec3(x, 2.0, z),
                0
            });
        }
    }

    /*
     * Small transverse patch.
     *
     * It creates weak non-zero X information,
     * but should remain below the observability
     * threshold.
     */
    constexpr double weak_step =
        0.025;

    for (
        double y = -0.20;
        y <= 0.20;
        y += weak_step
    ) {
        for (
            double z = 1.30;
            z <= 1.70;
            z += weak_step
        ) {
            cloud.push_back({
                Vec3(
                    7.0,
                    y,
                    z
                ),
                0
            });
        }
    }

    return cloud;
}

PointCloud makeStaticRawScan(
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

        Point point =
            world[i];

        point.timestamp_ns =
            start_ns +
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(
                    duration_ns
                )
            );

        scan.push_back(
            point
        );
    }

    return scan;
}

std::vector<ImuSample> makeBiasedImu(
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
         * True specific force for stationary sensor:
         *
         * (0, 0, +g)
         *
         * plus artificial X/Y accelerometer bias.
         */
        sample.acceleration_mps2 =
            Vec3(
                kAccelBiasX,
                kAccelBiasY,
                kGravity
            );

        sample.angular_velocity_rps =
            Vec3::Zero();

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
        10;

    const PointCloud world =
        makeWeakCorridor();

    ImuState initial_state;

    initial_state.timestamp_ns =
        0;

    /*
     * Ground truth:
     *
     * stationary sensor at identity pose.
     */
    initial_state.pose =
        Pose{};

    initial_state.velocity =
        Vec3::Zero();

    TightlyCoupledLioOptions options;

    options.voxel_size =
        0.40;

    options.initial_covariance =
        Mat15::Identity() *
        1e-4;

    /*
     * Pose uncertainty.
     */
    options.initial_covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() *
        1e-3;

    options.initial_covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() *
        1e-3;

    /*
     * Accelerometer bias is deliberately uncertain
     * so observable directions can learn it.
     */
    options.initial_covariance.block<3, 3>(
        12,
        12
    ) =
        Mat3::Identity() *
        1e-2;

    options.lidar_measurement.max_plane_distance =
        0.50;

    options.lidar_measurement.huber_delta =
        0.20;

    options.lidar_measurement.measurement_std =
        0.02;

    options.lidar_measurement.map_covariance_scale =
        1.0;

    options.lidar_measurement
        .degeneracy_relative_threshold =
            1e-2;

    /*
     * This is what this test validates in the
     * complete runtime pipeline.
     */
    options.lidar_measurement
        .project_degenerate_directions =
            true;

    options.min_correspondences =
        1000;

    TightlyCoupledLioOdometry odometry(
        options
    );

    odometry.initialize(
        world,
        initial_state
    );

    double max_x_correction =
        0.0;

    double max_x_observability =
        0.0;

    double min_y_observability =
        std::numeric_limits<double>::infinity();

    bool all_degenerate =
        true;

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO protected corridor sequence test\n\n";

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

        const PointCloud scan =
            makeStaticRawScan(
                world,
                start_ns,
                end_ns
            );

        const std::vector<ImuSample> imu =
            makeBiasedImu(
                start_ns,
                end_ns
            );

        const TightlyCoupledLioResult result =
            odometry.process(
                scan,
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

        const auto& measurement =
            result.lidar_linearization;

        Eigen::Matrix<double, 6, 1>
            translation_x =
                Eigen::Matrix<double, 6, 1>::Zero();

        translation_x(3) =
            1.0;

        Eigen::Matrix<double, 6, 1>
            translation_y =
                Eigen::Matrix<double, 6, 1>::Zero();

        translation_y(4) =
            1.0;

        const double x_observability =
            (
                measurement
                    .pose_observability_projector *
                translation_x
            ).norm();

        const double y_observability =
            (
                measurement
                    .pose_observability_projector *
                translation_y
            ).norm();

        const double x_correction =
            std::abs(
                result.corrected_pose
                    .translation.x() -
                result.predicted_pose
                    .translation.x()
            );

        max_x_correction =
            std::max(
                max_x_correction,
                x_correction
            );

        max_x_observability =
            std::max(
                max_x_observability,
                x_observability
            );

        min_y_observability =
            std::min(
                min_y_observability,
                y_observability
            );

        all_degenerate =
            all_degenerate &&
            measurement.degenerate;

        const double covariance_x =
            result.covariance(
                3,
                3
            );

        const double covariance_y =
            result.covariance(
                4,
                4
            );

        std::cout
            << "scan "
            << scan_index + 1
            << "/"
            << scan_count
            << " | pred x: "
            << result.predicted_pose.translation.x()
            << " m"
            << " | corr x: "
            << result.corrected_pose.translation.x()
            << " m"
            << " | pred y: "
            << result.predicted_pose.translation.y()
            << " m"
            << " | corr y: "
            << result.corrected_pose.translation.y()
            << " m"
            << " | rank: "
            << measurement.observable_directions
            << "/6"
            << " | xobs: "
            << x_observability
            << " | Pxx: "
            << covariance_x
            << " | Pyy: "
            << covariance_y
            << '\n';
    }

    const double final_x =
        std::abs(
            odometry
                .state()
                .pose
                .translation
                .x()
        );

    const double final_y =
        std::abs(
            odometry
                .state()
                .pose
                .translation
                .y()
        );

    const double final_bias_x =
        odometry
            .state()
            .accel_bias
            .x();

    const double final_bias_y =
        odometry
            .state()
            .accel_bias
            .y();

    const double final_covariance_x =
        odometry.covariance()(
            3,
            3
        );

    const double final_covariance_y =
        odometry.covariance()(
            4,
            4
        );

    std::cout
        << "\n--- Protected corridor result ---\n";

    std::cout
        << "final X drift: "
        << final_x
        << " m\n";

    std::cout
        << "final Y error: "
        << final_y
        << " m\n";

    std::cout
        << "max LiDAR X correction: "
        << max_x_correction
        << " m\n";

    std::cout
        << "max X observability: "
        << max_x_observability
        << '\n';

    std::cout
        << "min Y observability: "
        << min_y_observability
        << '\n';

    std::cout
        << "estimated accel bias X: "
        << final_bias_x
        << " m/s^2\n";

    std::cout
        << "estimated accel bias Y: "
        << final_bias_y
        << " m/s^2\n";

    std::cout
        << "final Pxx: "
        << final_covariance_x
        << '\n';

    std::cout
        << "final Pyy: "
        << final_covariance_y
        << '\n';

    /*
     * Expected:
     *
     * - every scan remains geometrically degenerate;
     * - X is outside trusted LiDAR subspace;
     * - Y remains observable;
     * - LiDAR barely modifies predicted X;
     * - therefore artificial IMU X drift remains;
     * - Y is strongly constrained by LiDAR.
     *
     * IMPORTANT:
     *
     * A larger X error here is not estimator failure.
     * It means we correctly refuse to invent
     * information that the corridor does not provide.
     */

    const bool ok =
        all_degenerate &&
        max_x_observability <
            0.10 &&
        min_y_observability >
            0.90 &&
        max_x_correction <
            0.02 &&
        final_x >
            0.02 &&
        final_y <
            0.03;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
