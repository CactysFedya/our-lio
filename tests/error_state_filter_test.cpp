#include "our_lio/estimation/error_state_filter.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

int main() {
    constexpr double gravity =
        9.80665;

    constexpr double true_gyro_bias =
        0.01;

    constexpr std::uint64_t dt_ns =
        5'000'000ULL;

    constexpr int samples =
        200;

    ImuState initial_state;

    Mat15 initial_covariance =
        Mat15::Identity() *
        1e-4;

    /*
     * We deliberately start uncertain about the
     * gyro bias.
     */
    initial_covariance.block<3, 3>(
        9,
        9
    ) =
        Mat3::Identity() *
        1e-2;

    ErrorStateFilter filter(
        initial_state,
        initial_covariance
    );

    ImuSample previous;

    previous.timestamp_ns = 0;

    previous.acceleration_mps2 =
        Vec3(
            0.0,
            0.0,
            gravity
        );

    previous.angular_velocity_rps =
        Vec3(
            0.0,
            0.0,
            true_gyro_bias
        );

    for (
        int i = 1;
        i <= samples;
        ++i
    ) {
        ImuSample current;

        current.timestamp_ns =
            static_cast<std::uint64_t>(
                i
            ) *
            dt_ns;

        current.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                gravity
            );

        current.angular_velocity_rps =
            Vec3(
                0.0,
                0.0,
                true_gyro_bias
            );

        filter.predict(
            previous,
            current
        );

        previous =
            current;
    }

    const double prediction_rotation_error =
        std::abs(
            Eigen::AngleAxisd(
                filter.state().pose.rotation
            ).angle()
        );

    const double covariance_trace_before =
        filter.covariance().trace();

    /*
     * LiDAR observes the true identity pose.
     */
    Pose lidar_pose;

    Mat6 lidar_covariance =
        Mat6::Zero();

    const double rotation_std =
        0.001;

    const double translation_std =
        0.01;

    lidar_covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() *
        rotation_std *
        rotation_std;

    lidar_covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() *
        translation_std *
        translation_std;

    filter.correctPose(
        lidar_pose,
        lidar_covariance
    );

    const double corrected_rotation_error =
        std::abs(
            Eigen::AngleAxisd(
                filter.state().pose.rotation
            ).angle()
        );

    const double estimated_gyro_bias =
        filter.state().gyro_bias.z();

    const double covariance_trace_after =
        filter.covariance().trace();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO ESKF test\n\n";

    std::cout
        << "true gyro bias: "
        << true_gyro_bias
        << " rad/s\n";

    std::cout
        << "prediction rotation error: "
        << prediction_rotation_error
        << " rad\n";

    std::cout
        << "corrected rotation error: "
        << corrected_rotation_error
        << " rad\n";

    std::cout
        << "estimated gyro bias: "
        << estimated_gyro_bias
        << " rad/s\n";

    std::cout
        << "covariance trace before correction: "
        << covariance_trace_before
        << '\n';

    std::cout
        << "covariance trace after correction:  "
        << covariance_trace_after
        << '\n';

    const bool ok =
        prediction_rotation_error >
            0.005 &&
        corrected_rotation_error <
            prediction_rotation_error &&
        estimated_gyro_bias >
            0.005 &&
        estimated_gyro_bias <
            0.015 &&
        covariance_trace_after <
            covariance_trace_before;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
