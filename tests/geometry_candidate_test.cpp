#include "our_lio/map/geometry_candidate.hpp"

#include <cstdlib>
#include <iostream>

using namespace our_lio;

int main() {
    GeometryCandidateOptions options;

    options.required_observation_scans =
        3;

    options.max_missed_scans =
        1;

    GeometryCandidateState candidate(
        options
    );

    /*
     * First observation:
     * candidate must NOT immediately enter the map.
     */
    const bool promoted_first =
        candidate.observe(
            10
        );

    const std::size_t after_first =
        candidate.observationScans();

    /*
     * Same physical scan again must not count.
     */
    const bool promoted_duplicate =
        candidate.observe(
            10
        );

    const std::size_t after_duplicate =
        candidate.observationScans();

    /*
     * One missed scan is allowed:
     *
     * seen at 10
     * missed 11
     * seen at 12
     */
    const bool promoted_second =
        candidate.observe(
            12
        );

    const std::size_t after_second =
        candidate.observationScans();

    /*
     * Third supported scan promotes geometry.
     */
    const bool promoted_third =
        candidate.observe(
            13
        );

    std::cout
        << "first promoted: "
        << std::boolalpha
        << promoted_first
        << '\n';

    std::cout
        << "after first: "
        << after_first
        << '\n';

    std::cout
        << "duplicate promoted: "
        << promoted_duplicate
        << '\n';

    std::cout
        << "after duplicate: "
        << after_duplicate
        << '\n';

    std::cout
        << "second promoted: "
        << promoted_second
        << '\n';

    std::cout
        << "after second: "
        << after_second
        << '\n';

    std::cout
        << "third promoted: "
        << promoted_third
        << '\n';

    std::cout
        << "final promoted: "
        << candidate.promoted()
        << '\n';

    /*
     * ------------------------------------------------
     * A one-off observation must expire instead of
     * silently becoming persistent geometry.
     * ------------------------------------------------
     */
    candidate.reset();

    (void)candidate.observe(
        20
    );

    const bool expired_21 =
        candidate.expired(
            21
        );

    const bool expired_22 =
        candidate.expired(
            22
        );

    const bool expired_23 =
        candidate.expired(
            23
        );

    std::cout
        << "expired scan 21: "
        << expired_21
        << '\n';

    std::cout
        << "expired scan 22: "
        << expired_22
        << '\n';

    std::cout
        << "expired scan 23: "
        << expired_23
        << '\n';

    /*
     * ------------------------------------------------
     * Too large a gap resets support.
     * ------------------------------------------------
     */
    const bool promoted_after_gap =
        candidate.observe(
            23
        );

    std::cout
        << "support after gap: "
        << candidate.observationScans()
        << '\n';

    std::cout
        << "promoted after gap: "
        << promoted_after_gap
        << '\n';

    const bool promotion_ok =
        !promoted_first &&
        after_first ==
            1 &&
        !promoted_duplicate &&
        after_duplicate ==
            1 &&
        !promoted_second &&
        after_second ==
            2 &&
        promoted_third;

    /*
     * Check the post-reset section separately so the
     * state transition above remains readable.
     */
    const bool expiry_ok =
        !expired_21 &&
        !expired_22 &&
        expired_23 &&
        !promoted_after_gap &&
        candidate.observationScans() ==
            1;

    if (
        !promotion_ok ||
        !expiry_ok
    ) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
