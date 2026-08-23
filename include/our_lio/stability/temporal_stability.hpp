#pragma once

#include "our_lio/common/types.hpp"

namespace our_lio {

struct StabilityProbabilities {
    double persistent = 1.0 / 3.0;
    double transient = 1.0 / 3.0;
    double dynamic = 1.0 / 3.0;

    [[nodiscard]]
    double sum() const noexcept {
        return
            persistent +
            transient +
            dynamic;
    }
};

struct TemporalStabilityOptions {
    /*
     * Transition probabilities.
     *
     * Rows = previous state.
     * Columns = next state.
     *
     * Persistent tends to remain persistent.
     */
    double persistent_to_persistent = 0.970;
    double persistent_to_transient = 0.029;
    double persistent_to_dynamic = 0.001;

    /*
     * Transient is intentionally unstable:
     * it may recover or evolve into dynamic.
     */
    double transient_to_persistent = 0.150;
    double transient_to_transient = 0.700;
    double transient_to_dynamic = 0.150;

    /*
     * Repeated dynamic evidence should persist.
     */
    double dynamic_to_persistent = 0.010;
    double dynamic_to_transient = 0.040;
    double dynamic_to_dynamic = 0.950;

    /*
     * Transient residual likelihood peaks in an
     * intermediate normalized-residual region.
     */
    double transient_center = 2.5;
    double transient_width = 1.5;

    /*
     * Dynamic likelihood increases as normalized
     * residual grows.
     */
    double dynamic_scale = 2.0;

    double minimum_std = 1e-6;
    double minimum_likelihood = 1e-6;
};

class TemporalStabilityModel {
public:
    explicit TemporalStabilityModel(
        TemporalStabilityOptions options = {}
    );

    void reset();

    void reset(
        const StabilityProbabilities& probabilities
    );

    [[nodiscard]]
    StabilityProbabilities update(
        double residual_m,
        double effective_std_m
    );

    [[nodiscard]]
    const StabilityProbabilities&
    probabilities() const noexcept;

private:
    [[nodiscard]]
    StabilityProbabilities predict() const;

    [[nodiscard]]
    StabilityProbabilities normalize(
        const StabilityProbabilities& probabilities
    ) const;

    TemporalStabilityOptions options_;

    StabilityProbabilities probabilities_;
};

}  // namespace our_lio
