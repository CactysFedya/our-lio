#pragma once

#include "our_lio/stability/temporal_stability.hpp"

namespace our_lio {

/*
 * Slow-timescale confidence that a map element is
 * allowed to modify persistent geometry.
 *
 * This is intentionally separate from the fast HMM:
 *
 * TemporalStabilityModel
 *     -> "is this observation reliable now?"
 *
 * MapPersistenceState
 *     -> "has this geometry demonstrated enough
 *         long-term persistence to modify the map?"
 */
struct MapPersistenceOptions {
    /*
     * Existing reference geometry starts trusted.
     */
    double initial_trust = 1.0;

    /*
     * Persistent evidence restores trust slowly.
     */
    double persistent_recovery_rate = 0.03;

    /*
     * Ambiguous/transient evidence reduces trust.
     */
    double transient_decay_rate = 0.05;

    /*
     * Dynamic evidence must suppress map updates
     * much faster than static evidence restores them.
     */
    double dynamic_decay_rate = 0.25;

    double minimum_trust = 0.0;
    double maximum_trust = 1.0;
};

class MapPersistenceState {
public:
    explicit MapPersistenceState(
        const MapPersistenceOptions& options = {}
    );

    void reset();

    void reset(
        double trust
    );

    [[nodiscard]]
    double update(
        const StabilityProbabilities& stability
    );

    [[nodiscard]]
    double trust() const noexcept;

private:
    MapPersistenceOptions options_;
    double trust_ = 1.0;
};

}  // namespace our_lio
