#include "our_lio/imu/imu_propagator.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

int main() {
    constexpr double g = 9.80665;

    constexpr std::uint64_t dt_ns =
        5'000'000;  // 200 Hz

    constexpr int samples =
        200;  // 1 second

    constexpr double acceleration_x =
        1.0;

    ImuState state;

    ImuSample previous;
    previous.timestamp_ns = 0;

    previous.acceleration_mps2 =
        Vec3(
            acceleration_x,
            0.0,
            g
        );

    for (int i = 1; i <= samples; ++i) {
        ImuSample current;

        current.timestamp_ns =
            static_cast<std::uint64_t>(i) *
            dt_ns;

        current.acceleration_mps2 =
            Vec3(
                acceleration_x,
                0.0,
                g
            );

        state =
            ImuPropagator::propagate(
                state,
                previous,
                current
            );

        previous = current;
    }

    const Vec3 expected_position(
        0.5,
        0.0,
        0.0
    );

    const Vec3 expected_velocity(
        1.0,
        0.0,
        0.0
    );

    const double position_error =
        (
            state.pose.translation -
            expected_position
        ).norm();

    const double velocity_error =
        (
            state.velocity -
            expected_velocity
        ).norm();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO IMU acceleration test\n";

    std::cout
        << "estimated position: "
        << state.pose.translation.transpose()
        << '\n';

    std::cout
        << "expected position:  "
        << expected_position.transpose()
        << '\n';

    std::cout
        << "estimated velocity: "
        << state.velocity.transpose()
        << '\n';

    std::cout
        << "expected velocity:  "
        << expected_velocity.transpose()
        << '\n';

    std::cout
        << "position error: "
        << position_error
        << " m\n";

    std::cout
        << "velocity error: "
        << velocity_error
        << " m/s\n";

    const bool ok =
        position_error < 1e-9 &&
        velocity_error < 1e-9;

    if (!ok) {
        std::cerr << "\nFAILED\n";
        return EXIT_FAILURE;
    }

    std::cout << "\nPASSED\n";

    return EXIT_SUCCESS;
}
