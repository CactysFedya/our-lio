#include "our_lio/stability/map_persistence.hpp"

#include <algorithm>

namespace our_lio {

MapPersistenceState::MapPersistenceState(
    const MapPersistenceOptions& options
)
    : options_(options) {
    reset();
}

void MapPersistenceState::reset() {
    reset(
        options_.initial_trust
    );
}

void MapPersistenceState::reset(
    const double trust
) {
    const double minimum =
        std::min(
            options_.minimum_trust,
            options_.maximum_trust
        );

    const double maximum =
        std::max(
            options_.minimum_trust,
            options_.maximum_trust
        );

    trust_ =
        std::clamp(
            trust,
            minimum,
            maximum
        );
}

double MapPersistenceState::update(
    const StabilityProbabilities& stability
) {
    const double persistent_rate =
        std::max(
            0.0,
            options_.persistent_recovery_rate
        );

    const double transient_rate =
        std::max(
            0.0,
            options_.transient_decay_rate
        );

    const double dynamic_rate =
        std::max(
            0.0,
            options_.dynamic_decay_rate
        );

    /*
     * Deliberately asymmetric:
     *
     * dynamic evidence destroys long-term map trust
     * quickly;
     *
     * persistent evidence restores it slowly.
     *
     * This prevents a previously moving object from
     * immediately becoming trusted map geometry merely
     * because it temporarily returns close to its old
     * position.
     */
    const double delta =
        persistent_rate *
            stability.persistent -
        transient_rate *
            stability.transient -
        dynamic_rate *
            stability.dynamic;

    const double minimum =
        std::min(
            options_.minimum_trust,
            options_.maximum_trust
        );

    const double maximum =
        std::max(
            options_.minimum_trust,
            options_.maximum_trust
        );

    trust_ =
        std::clamp(
            trust_ + delta,
            minimum,
            maximum
        );

    return trust_;
}

double
MapPersistenceState::trust() const noexcept {
    return trust_;
}

}  // namespace our_lio
