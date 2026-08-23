#include "our_lio/stability/temporal_stability.hpp"

#include <algorithm>
#include <cmath>

namespace our_lio {

TemporalStabilityModel::TemporalStabilityModel(
    TemporalStabilityOptions options
)
    : options_(options) {}

void
TemporalStabilityModel::reset() {
    probabilities_ =
        StabilityProbabilities{};
}

void
TemporalStabilityModel::reset(
    const StabilityProbabilities& probabilities
) {
    probabilities_ =
        normalize(
            probabilities
        );
}

StabilityProbabilities
TemporalStabilityModel::normalize(
    const StabilityProbabilities& probabilities
) const {
    StabilityProbabilities result;

    result.persistent =
        std::max(
            0.0,
            probabilities.persistent
        );

    result.transient =
        std::max(
            0.0,
            probabilities.transient
        );

    result.dynamic =
        std::max(
            0.0,
            probabilities.dynamic
        );

    const double total =
        result.sum();

    if (total <= 1e-15) {
        return StabilityProbabilities{};
    }

    result.persistent /=
        total;

    result.transient /=
        total;

    result.dynamic /=
        total;

    return result;
}

StabilityProbabilities
TemporalStabilityModel::predict() const {
    StabilityProbabilities predicted;

    predicted.persistent =
        probabilities_.persistent *
            options_.persistent_to_persistent +
        probabilities_.transient *
            options_.transient_to_persistent +
        probabilities_.dynamic *
            options_.dynamic_to_persistent;

    predicted.transient =
        probabilities_.persistent *
            options_.persistent_to_transient +
        probabilities_.transient *
            options_.transient_to_transient +
        probabilities_.dynamic *
            options_.dynamic_to_transient;

    predicted.dynamic =
        probabilities_.persistent *
            options_.persistent_to_dynamic +
        probabilities_.transient *
            options_.transient_to_dynamic +
        probabilities_.dynamic *
            options_.dynamic_to_dynamic;

    return normalize(
        predicted
    );
}

StabilityProbabilities
TemporalStabilityModel::update(
    const double residual_m,
    const double effective_std_m
) {
    const StabilityProbabilities predicted =
        predict();

    const double sigma =
        std::max(
            std::abs(
                effective_std_m
            ),
            options_.minimum_std
        );

    const double normalized_residual =
        std::abs(
            residual_m
        ) /
        sigma;

    /*
     * ------------------------------------------------
     * Observation likelihoods
     * ------------------------------------------------
     *
     * Persistent:
     *
     * strongest near zero residual.
     */
    double persistent_likelihood =
        std::exp(
            -0.5 *
            normalized_residual *
            normalized_residual
        );

    /*
     * Transient:
     *
     * strongest for an intermediate residual.
     *
     * This lets one sudden disagreement first move
     * belief toward "transient" rather than instantly
     * declaring geometry dynamic.
     */
    const double transient_normalized =
        (
            normalized_residual -
            options_.transient_center
        ) /
        options_.transient_width;

    double transient_likelihood =
        std::exp(
            -0.5 *
            transient_normalized *
            transient_normalized
        );

    /*
     * Dynamic:
     *
     * likelihood grows with residual magnitude.
     */
    const double dynamic_normalized =
        normalized_residual /
        options_.dynamic_scale;

    double dynamic_likelihood =
        1.0 -
        std::exp(
            -0.5 *
            dynamic_normalized *
            dynamic_normalized
        );

    persistent_likelihood =
        std::max(
            persistent_likelihood,
            options_.minimum_likelihood
        );

    transient_likelihood =
        std::max(
            transient_likelihood,
            options_.minimum_likelihood
        );

    dynamic_likelihood =
        std::max(
            dynamic_likelihood,
            options_.minimum_likelihood
        );

    StabilityProbabilities posterior;

    posterior.persistent =
        predicted.persistent *
        persistent_likelihood;

    posterior.transient =
        predicted.transient *
        transient_likelihood;

    posterior.dynamic =
        predicted.dynamic *
        dynamic_likelihood;

    probabilities_ =
        normalize(
            posterior
        );

    return probabilities_;
}

const StabilityProbabilities&
TemporalStabilityModel::probabilities() const noexcept {
    return probabilities_;
}

}  // namespace our_lio
