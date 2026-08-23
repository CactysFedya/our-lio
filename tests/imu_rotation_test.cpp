#include "our_lio/imu/imu_propagator.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

int main() {
    constexpr double pi =
        3.14159265358979323846;

    constexpr double g = 9.80665;

    constexpr std::uint64_t dt_ns =
        5'000'000;  // 200 Hz

    constexpr int samples =
        200;  // 1 second

    constexpr double yaw_rate =
        pi / 2.0;  // 90 deg/s

    ImuState state;

    ImuSample previous;
    previous.timestamp_ns = 0;
    previous.acceleration_mps2 =
        Vec3(0.0, 0.0, g);
    previous.angular_velocity_rps =
        Vec3(0.0, 0.0, yaw_rate);

    for (int i = 1; i <= samples; ++i) {
        ImuSample current;

        current.timestamp_ns =
            static_cast<std::uint64_t>(i) *
            dt_ns;

        current.acceleration_mps2 =
            Vec3(0.0, 0.0, g);

        current.angular_velocity_rps =
            Vec3(0.0, 0.0, yaw_rate);

        state =
            ImuPropagator::propagate(
                state,
                previous,
                current
            );

        previous = current;
    }

    const Mat3 expected_rotation =
        Eigen::AngleAxisd(
            pi / 2.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    const Mat3 delta =
        expected_rotation.transpose() *
        state.pose.rotation;

    const double rotation_error =
        std::abs(
            Eigen::AngleAxisd(delta).angle()
        );

    const double position_error =
        state.pose.translation.norm();

    const double velocity_error =
        state.velocity.norm();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO IMU rotation test\n";

    std::cout
        << "rotation error: "
        << rotation_error
        << " rad\n";

    std::cout
        << "position error: "
        << position_error
        << " m\n";

    std::cout
        << "velocity error: "
        << velocity_error
        << " m/s\n";

    const bool ok =
        rotation_error < 1e-9 &&
        position_error < 1e-9 &&
        velocity_error < 1e-9;

    if (!ok) {
        std::cerr << "\nFAILED\n";
        return EXIT_FAILURE;
    }

    std::cout << "\nPASSED\n";

    return EXIT_SUCCESS;
}
