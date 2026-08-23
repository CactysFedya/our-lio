#include "our_lio/map/voxel_map.hpp"
#include "our_lio/stability/temporal_stability.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makePlane() {
    PointCloud cloud;

    constexpr double step =
        0.05;

    for (
        double x = 0.10;
        x <= 0.90;
        x += step
    ) {
        for (
            double y = 0.10;
            y <= 0.90;
            y += step
        ) {
            cloud.push_back({
                Vec3(
                    x,
                    y,
                    0.0
                ),
                0
            });
        }
    }

    return cloud;
}

void addRepeatedEvidence(
    SurfelEvidenceAccumulator& evidence,
    const VoxelKey& key,
    const double residual,
    const double sigma,
    const std::size_t point_count
) {
    for (
        std::size_t i = 0;
        i < point_count;
        ++i
    ) {
        evidence.add(
            key,
            residual,
            sigma
        );
    }
}

bool close(
    const double a,
    const double b
) {
    return
        std::abs(
            a - b
        ) <
        1e-12;
}

bool sameBelief(
    const StabilityProbabilities& a,
    const StabilityProbabilities& b
) {
    return
        close(
            a.persistent,
            b.persistent
        ) &&
        close(
            a.transient,
            b.transient
        ) &&
        close(
            a.dynamic,
            b.dynamic
        );
}

}  // namespace

int main() {
    constexpr double sigma =
        0.020;

    constexpr std::size_t points_per_scan =
        1000;

    VoxelMap map(
        2.0
    );

    const PointCloud plane =
        makePlane();

    map.insert(
        plane
    );

    map.finalize();

    const auto initial_match =
        map.findBestSurfelMatch(
            Vec3(
                0.5,
                0.5,
                0.0
            ),
            0.20
        );

    if (!initial_match.has_value()) {
        std::cerr
            << "FAILED: no initial surfel\n";

        return EXIT_FAILURE;
    }

    const VoxelKey key =
        initial_match->key;

    TemporalStabilityModel reference_model;

    std::uint64_t scan_id =
        1;

    /*
     * ------------------------------------------------
     * 20 stable scans
     * ------------------------------------------------
     */

    for (
        int scan = 0;
        scan < 20;
        ++scan
    ) {
        SurfelEvidenceAccumulator evidence;

        addRepeatedEvidence(
            evidence,
            key,
            0.005,
            sigma,
            points_per_scan
        );

        map.applyStabilityEvidence(
            evidence,
            scan_id
        );

        (void)reference_model.update(
            0.005,
            sigma
        );

        ++scan_id;
    }

    const auto stable_surfel =
        map.findSurfel(
            key
        );

    if (!stable_surfel.has_value()) {
        std::cerr
            << "FAILED: stable surfel missing\n";

        return EXIT_FAILURE;
    }

    const StabilityProbabilities stable =
        stable_surfel->stability;

    /*
     * ------------------------------------------------
     * One inconsistent scan
     * ------------------------------------------------
     */

    SurfelEvidenceAccumulator change_evidence;

    addRepeatedEvidence(
        change_evidence,
        key,
        0.100,
        sigma,
        points_per_scan
    );

    map.applyStabilityEvidence(
        change_evidence,
        scan_id
    );

    const StabilityProbabilities reference_one_change =
        reference_model.update(
            0.100,
            sigma
        );

    const auto one_change_surfel =
        map.findSurfel(
            key
        );

    if (!one_change_surfel.has_value()) {
        std::cerr
            << "FAILED: changed surfel missing\n";

        return EXIT_FAILURE;
    }

    const StabilityProbabilities one_change =
        one_change_surfel->stability;

    const std::size_t updates_before_duplicate =
        one_change_surfel->stability_updates;

    /*
     * Deliberately apply the exact same scan twice.
     *
     * Probability and update count MUST NOT change.
     */
    map.applyStabilityEvidence(
        change_evidence,
        scan_id
    );

    const auto duplicate_surfel =
        map.findSurfel(
            key
        );

    if (!duplicate_surfel.has_value()) {
        std::cerr
            << "FAILED: duplicate surfel missing\n";

        return EXIT_FAILURE;
    }

    const bool duplicate_blocked =
        duplicate_surfel->stability_updates ==
            updates_before_duplicate &&
        sameBelief(
            duplicate_surfel->stability,
            one_change
        );

    ++scan_id;

    /*
     * ------------------------------------------------
     * Seven more inconsistent scans
     * ------------------------------------------------
     */

    for (
        int scan = 0;
        scan < 7;
        ++scan
    ) {
        SurfelEvidenceAccumulator evidence;

        addRepeatedEvidence(
            evidence,
            key,
            0.100,
            sigma,
            points_per_scan
        );

        map.applyStabilityEvidence(
            evidence,
            scan_id
        );

        (void)reference_model.update(
            0.100,
            sigma
        );

        ++scan_id;
    }

    const auto dynamic_surfel =
        map.findSurfel(
            key
        );

    if (!dynamic_surfel.has_value()) {
        std::cerr
            << "FAILED: dynamic surfel missing\n";

        return EXIT_FAILURE;
    }

    const StabilityProbabilities dynamic =
        dynamic_surfel->stability;

    /*
     * ------------------------------------------------
     * Twenty stable scans again
     * ------------------------------------------------
     */

    for (
        int scan = 0;
        scan < 20;
        ++scan
    ) {
        SurfelEvidenceAccumulator evidence;

        addRepeatedEvidence(
            evidence,
            key,
            0.005,
            sigma,
            points_per_scan
        );

        map.applyStabilityEvidence(
            evidence,
            scan_id
        );

        (void)reference_model.update(
            0.005,
            sigma
        );

        ++scan_id;
    }

    const auto recovered_surfel =
        map.findSurfel(
            key
        );

    if (!recovered_surfel.has_value()) {
        std::cerr
            << "FAILED: recovered surfel missing\n";

        return EXIT_FAILURE;
    }

    const StabilityProbabilities recovered =
        recovered_surfel->stability;

    /*
     * ------------------------------------------------
     * Verify finalize does NOT destroy stability
     * ------------------------------------------------
     */

    const StabilityProbabilities before_finalize =
        recovered_surfel->stability;

    const std::size_t updates_before_finalize =
        recovered_surfel->stability_updates;

    map.finalize();

    const auto after_finalize_surfel =
        map.findSurfel(
            key
        );

    if (!after_finalize_surfel.has_value()) {
        std::cerr
            << "FAILED: surfel lost after finalize\n";

        return EXIT_FAILURE;
    }

    const bool survived_finalize =
        sameBelief(
            before_finalize,
            after_finalize_surfel->stability
        ) &&
        updates_before_finalize ==
            after_finalize_surfel->stability_updates;

    const bool matches_reference =
        sameBelief(
            after_finalize_surfel->stability,
            reference_model.probabilities()
        );

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO surfel stability integration test\n\n";

    std::cout
        << "points per scan: "
        << points_per_scan
        << '\n';

    std::cout
        << "temporal updates: "
        << after_finalize_surfel->stability_updates
        << '\n';

    std::cout
        << "\n--- Stable history ---\n";

    std::cout
        << "persistent: "
        << stable.persistent
        << '\n';

    std::cout
        << "transient:  "
        << stable.transient
        << '\n';

    std::cout
        << "dynamic:    "
        << stable.dynamic
        << '\n';

    std::cout
        << "\n--- One changed scan ---\n";

    std::cout
        << "persistent: "
        << one_change.persistent
        << '\n';

    std::cout
        << "transient:  "
        << one_change.transient
        << '\n';

    std::cout
        << "dynamic:    "
        << one_change.dynamic
        << '\n';

    std::cout
        << "duplicate scan blocked: "
        << std::boolalpha
        << duplicate_blocked
        << '\n';

    std::cout
        << "\n--- Repeated change ---\n";

    std::cout
        << "persistent: "
        << dynamic.persistent
        << '\n';

    std::cout
        << "transient:  "
        << dynamic.transient
        << '\n';

    std::cout
        << "dynamic:    "
        << dynamic.dynamic
        << '\n';

    std::cout
        << "\n--- Stable again ---\n";

    std::cout
        << "persistent: "
        << recovered.persistent
        << '\n';

    std::cout
        << "transient:  "
        << recovered.transient
        << '\n';

    std::cout
        << "dynamic:    "
        << recovered.dynamic
        << '\n';

    std::cout
        << "\nstability survived finalize: "
        << survived_finalize
        << '\n';

    std::cout
        << "matches standalone HMM: "
        << matches_reference
        << '\n';

    /*
     * Expected temporal updates:
     *
     * 20 stable
     * + 1 changed
     * + 7 changed
     * + 20 recovered
     * = 48
     *
     * NOT:
     *
     * 48 * 1000 correspondences.
     */
    const bool ok =
        stable.persistent >
            0.95 &&
        one_change.transient >
            0.50 &&
        dynamic.dynamic >
            0.90 &&
        recovered.persistent >
            0.95 &&
        duplicate_blocked &&
        survived_finalize &&
        matches_reference &&
        after_finalize_surfel->stability_updates ==
            48;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
