#include "our_lio/imu/imu_propagator.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

int main() {
    constexpr double g = 9.80665;

    ImuState state;

    state.timestamp_ns = 0;

    ImuSample previous;
    previous.timestamp_ns = 0;
    previous.acceleration_mps2 =
        Vec3(0.0, 0.0, g);

    constexpr std::uint64_t dt_ns =
        5'000'000;  // 200 Hz

    constexpr int samples = 200;  // 1 second

    for (int i = 1; i <= samples; ++i) {
        ImuSample current;

        current.timestamp_ns =
            static_cast<std::uint64_t>(i) *
            dt_ns;

        current.acceleration_mps2 =
            Vec3(0.0, 0.0, g);

        state =
            ImuPropagator::propagate(
                state,
                previous,
                current
            );

        previous = current;
    }

    const double position_error =
        state.pose.translation.norm();

    const double velocity_error =
        state.velocity.norm();

    const double rotation_error =
        Eigen::AngleAxisd(
            state.pose.rotation
        ).angle();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO IMU propagation test\n";

    std::cout
        << "position error: "
        << position_error
        << " m\n";

    std::cout
        << "velocity error: "
        << velocity_error
        << " m/s\n";

    std::cout
        << "rotation error: "
        << rotation_error
        << " rad\n";

    const bool ok =
        position_error < 1e-9 &&
        velocity_error < 1e-9 &&
        rotation_error < 1e-9;

    if (!ok) {
        std::cerr << "\nFAILED\n";
        return EXIT_FAILURE;
    }

    std::cout << "\nPASSED\n";

    return EXIT_SUCCESS;
}
