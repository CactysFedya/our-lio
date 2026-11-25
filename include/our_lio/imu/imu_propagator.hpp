#pragma once

#include "our_lio/common/types.hpp"

#include <cstdint>

namespace our_lio {

struct ImuSample {
    std::uint64_t timestamp_ns = 0;

    Vec3 acceleration_mps2 = Vec3::Zero();
    Vec3 angular_velocity_rps = Vec3::Zero();
};

struct ImuState {
    std::uint64_t timestamp_ns = 0;

    Pose pose;

    Vec3 velocity = Vec3::Zero();

    Vec3 gyro_bias = Vec3::Zero();
    Vec3 accel_bias = Vec3::Zero();

    Vec3 gravity =
        Vec3(0.0, 0.0, -9.80665);
};

class ImuPropagator {
public:
    [[nodiscard]]
    static ImuState propagate(
        const ImuState& state,
        const ImuSample& previous,
        const ImuSample& current,
        bool midpoint = false
    );
};

}  // namespace our_lio
