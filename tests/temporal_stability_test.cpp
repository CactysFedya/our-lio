#include "our_lio/stability/temporal_stability.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

void printBelief(
    const char* name,
    const StabilityProbabilities& p
) {
    std::cout
        << name
        << "\n"
        << "  persistent: "
        << p.persistent
        << "\n"
        << "  transient:  "
        << p.transient
        << "\n"
        << "  dynamic:    "
        << p.dynamic
        << "\n";
}

bool normalized(
    const StabilityProbabilities& p
) {
    return
        std::abs(
            p.sum() -
            1.0
        ) <
        1e-12;
}

}  // namespace

int main() {
    TemporalStabilityModel model;

    constexpr double sigma =
        0.020;

    /*
     * Stable correspondence:
     *
     * z = 0.005 / 0.020 = 0.25
     */
    for (
        int i = 0;
        i < 20;
        ++i
    ) {
        (void) model.update(
            0.005,
            sigma
        );
    }

    const StabilityProbabilities stable =
        model.probabilities();

    /*
     * One strong inconsistency:
     *
     * z = 0.100 / 0.020 = 5
     */
    const StabilityProbabilities one_change =
        model.update(
            0.100,
            sigma
        );

    /*
     * Repeated inconsistency.
     */
    for (
        int i = 0;
        i < 7;
        ++i
    ) {
        (void) model.update(
            0.100,
            sigma
        );
    }

    const StabilityProbabilities repeated_change =
        model.probabilities();

    /*
     * Environment becomes stable again.
     */
    for (
        int i = 0;
        i < 20;
        ++i
    ) {
        (void) model.update(
            0.005,
            sigma
        );
    }

    const StabilityProbabilities recovered =
        model.probabilities();

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO temporal stability test\n\n";

    printBelief(
        "--- Stable history ---",
        stable
    );

    std::cout << '\n';

    printBelief(
        "--- One inconsistent observation ---",
        one_change
    );

    std::cout << '\n';

    printBelief(
        "--- Repeated inconsistency ---",
        repeated_change
    );

    std::cout << '\n';

    printBelief(
        "--- Stable again ---",
        recovered
    );

    const bool ok =
        normalized(stable) &&
        normalized(one_change) &&
        normalized(repeated_change) &&
        normalized(recovered) &&

        stable.persistent >
            0.95 &&

        one_change.transient >
            one_change.dynamic &&
        one_change.transient >
            0.50 &&

        repeated_change.dynamic >
            0.90 &&

        recovered.persistent >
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
