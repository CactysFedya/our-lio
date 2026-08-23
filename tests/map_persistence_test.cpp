#include "our_lio/stability/map_persistence.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

int main() {
    MapPersistenceOptions options;

    options.initial_trust =
        1.0;

    options.persistent_recovery_rate =
        0.03;

    options.transient_decay_rate =
        0.05;

    options.dynamic_decay_rate =
        0.25;

    MapPersistenceState state(
        options
    );

    std::cout
        << std::fixed
        << std::setprecision(9);

    const StabilityProbabilities persistent {
        .persistent = 0.99,
        .transient = 0.01,
        .dynamic = 0.00
    };

    const StabilityProbabilities transient {
        .persistent = 0.02,
        .transient = 0.75,
        .dynamic = 0.23
    };

    const StabilityProbabilities dynamic {
        .persistent = 0.00,
        .transient = 0.01,
        .dynamic = 0.99
    };

    /*
     * Existing static geometry should stay trusted.
     */
    for (int i = 0; i < 10; ++i) {
        (void)state.update(
            persistent
        );
    }

    const double stable_trust =
        state.trust();

    std::cout
        << "after stable evidence: "
        << stable_trust
        << '\n';

    /*
     * Dynamic evidence should destroy map trust
     * quickly.
     */
    for (int i = 0; i < 4; ++i) {
        (void)state.update(
            dynamic
        );
    }

    const double dynamic_trust =
        state.trust();

    std::cout
        << "after dynamic evidence: "
        << dynamic_trust
        << '\n';

    /*
     * A couple of apparently-good observations must
     * NOT immediately rehabilitate previously dynamic
     * geometry.
     */
    for (int i = 0; i < 2; ++i) {
        (void)state.update(
            persistent
        );
    }

    const double short_recovery_trust =
        state.trust();

    std::cout
        << "after short recovery: "
        << short_recovery_trust
        << '\n';

    /*
     * Long-term repeated persistent evidence should
     * eventually restore trust.
     */
    for (int i = 0; i < 40; ++i) {
        (void)state.update(
            persistent
        );
    }

    const double long_recovery_trust =
        state.trust();

    std::cout
        << "after long recovery: "
        << long_recovery_trust
        << '\n';

    /*
     * Also verify that transient evidence suppresses
     * trust rather than acting as persistence.
     */
    state.reset(
        1.0
    );

    (void)state.update(
        transient
    );

    const double transient_trust =
        state.trust();

    std::cout
        << "after transient evidence: "
        << transient_trust
        << '\n';

    const bool ok =
        stable_trust >
            0.95 &&
        dynamic_trust <
            0.10 &&
        short_recovery_trust <
            0.20 &&
        long_recovery_trust >
            0.95 &&
        transient_trust <
            0.95;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
