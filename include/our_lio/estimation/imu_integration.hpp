#pragma once

#include "our_lio/imu/imu_propagator.hpp"
#include "our_lio/motion/pose_history.hpp"

#include <vector>

namespace our_lio {

struct ImuIntegrationResult {
    ImuState final_state;
    PoseHistory pose_history;
};

class ImuIntegration {
public:
    [[nodiscard]]
    static ImuIntegrationResult integrate(
        const ImuState& initial_state,
        const std::vector<ImuSample>& samples
    );
};

}  // namespace our_lio
