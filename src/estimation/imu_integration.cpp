#include "our_lio/estimation/imu_integration.hpp"

namespace our_lio {

ImuIntegrationResult ImuIntegration::integrate(
    const ImuState& initial_state,
    const std::vector<ImuSample>& samples
) {
    ImuIntegrationResult result;

    result.final_state = initial_state;

    if (samples.empty()) {
        return result;
    }

    result.final_state.timestamp_ns =
        samples.front().timestamp_ns;

    result.pose_history.add(
        samples.front().timestamp_ns,
        result.final_state.pose
    );

    for (
        std::size_t i = 1;
        i < samples.size();
        ++i
    ) {
        result.final_state =
            ImuPropagator::propagate(
                result.final_state,
                samples[i - 1],
                samples[i]
            );

        result.pose_history.add(
            result.final_state.timestamp_ns,
            result.final_state.pose
        );
    }

    return result;
}

}  // namespace our_lio
