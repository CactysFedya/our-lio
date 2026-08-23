#include "our_lio/map/voxel_map.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makePlane() {
    PointCloud cloud;

    for (
        double x = 0.05;
        x <= 0.30;
        x += 0.05
    ) {
        for (
            double y = 0.05;
            y <= 0.30;
            y += 0.05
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

SurfelEvidenceAccumulator makeEvidence(
    const VoxelKey& key,
    const double normalized_residual
) {
    SurfelEvidenceAccumulator evidence;

    /*
     * 100 correspondences still represent ONE
     * temporal observation for this map element.
     */
    for (int i = 0; i < 100; ++i) {
        evidence.add(
            key,
            normalized_residual,
            1.0
        );
    }

    return evidence;
}

}  // namespace

int main() {
    VoxelMap map(
        0.40
    );

    map.insert(
        makePlane()
    );

    map.finalize();

    const auto initial =
        map.findBestSurfelMatch(
            Vec3(
                0.15,
                0.15,
                0.0
            ),
            0.10
        );

    if (!initial.has_value()) {
        std::cerr
            << "FAILED: initial surfel missing\n";

        return EXIT_FAILURE;
    }

    const VoxelKey key =
        initial->key;

    /*
     * ------------------------------------------------
     * Phase 1: stable geometry.
     * ------------------------------------------------
     */
    for (
        std::uint64_t scan = 1;
        scan <= 6;
        ++scan
    ) {
        map.applyStabilityEvidence(
            makeEvidence(
                key,
                0.0
            ),
            scan
        );
    }

    auto surfel =
        map.findSurfel(
            key
        );

    if (!surfel.has_value()) {
        std::cerr
            << "FAILED: stable surfel missing\n";

        return EXIT_FAILURE;
    }

    const double stable_trust =
        surfel->map_persistence_trust;

    const std::size_t stable_fast_updates =
        surfel->stability_updates;

    const std::size_t stable_slow_updates =
        surfel->map_persistence_updates;

    /*
     * ------------------------------------------------
     * Phase 2: strong dynamic inconsistency.
     * ------------------------------------------------
     */
    for (
        std::uint64_t scan = 7;
        scan <= 10;
        ++scan
    ) {
        map.applyStabilityEvidence(
            makeEvidence(
                key,
                8.0
            ),
            scan
        );
    }

    surfel =
        map.findSurfel(
            key
        );

    if (!surfel.has_value()) {
        std::cerr
            << "FAILED: dynamic surfel missing\n";

        return EXIT_FAILURE;
    }

    const double dynamic_trust =
        surfel->map_persistence_trust;

    const double dynamic_probability =
        surfel->stability.dynamic;

    const std::size_t updates_before_duplicate =
        surfel->map_persistence_updates;

    /*
     * ------------------------------------------------
     * Duplicate physical scan must do NOTHING.
     * ------------------------------------------------
     */
    map.applyStabilityEvidence(
        makeEvidence(
            key,
            8.0
        ),
        10
    );

    surfel =
        map.findSurfel(
            key
        );

    if (!surfel.has_value()) {
        return EXIT_FAILURE;
    }

    const bool duplicate_blocked =
        surfel->map_persistence_updates ==
            updates_before_duplicate &&
        surfel->stability_updates ==
            updates_before_duplicate;

    /*
     * ------------------------------------------------
     * Phase 3: short apparent recovery.
     *
     * Fast HMM may begin recovering, but slow map
     * trust must remain substantially suppressed.
     * ------------------------------------------------
     */
    for (
        std::uint64_t scan = 11;
        scan <= 12;
        ++scan
    ) {
        map.applyStabilityEvidence(
            makeEvidence(
                key,
                0.0
            ),
            scan
        );
    }

    surfel =
        map.findSurfel(
            key
        );

    if (!surfel.has_value()) {
        return EXIT_FAILURE;
    }

    const double short_recovery_trust =
        surfel->map_persistence_trust;

    const std::size_t updates_before_finalize =
        surfel->map_persistence_updates;

    /*
     * ------------------------------------------------
     * finalize() rebuilds geometry snapshots.
     *
     * Both fast and slow temporal states must survive.
     * ------------------------------------------------
     */
    map.finalize();

    surfel =
        map.findSurfel(
            key
        );

    if (!surfel.has_value()) {
        std::cerr
            << "FAILED: surfel lost after finalize\n";

        return EXIT_FAILURE;
    }

    const double finalized_trust =
        surfel->map_persistence_trust;

    const bool updates_synchronized =
        surfel->map_persistence_updates ==
            surfel->stability_updates;

    const bool finalize_preserved =
        std::abs(
            finalized_trust -
            short_recovery_trust
        ) <
        1e-12 &&
        surfel->map_persistence_updates ==
            updates_before_finalize;

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "stable trust: "
        << stable_trust
        << '\n';

    std::cout
        << "stable fast updates: "
        << stable_fast_updates
        << '\n';

    std::cout
        << "stable slow updates: "
        << stable_slow_updates
        << '\n';

    std::cout
        << "dynamic probability: "
        << dynamic_probability
        << '\n';

    std::cout
        << "dynamic trust: "
        << dynamic_trust
        << '\n';

    std::cout
        << "short recovery trust: "
        << short_recovery_trust
        << '\n';

    std::cout
        << "finalized trust: "
        << finalized_trust
        << '\n';

    std::cout
        << "final updates: "
        << surfel->map_persistence_updates
        << '\n';

    std::cout
        << "duplicate blocked: "
        << std::boolalpha
        << duplicate_blocked
        << '\n';

    std::cout
        << "updates synchronized: "
        << updates_synchronized
        << '\n';

    std::cout
        << "finalize preserved: "
        << finalize_preserved
        << '\n';

    const bool ok =
        stable_trust >
            0.90 &&
        stable_fast_updates ==
            6 &&
        stable_slow_updates ==
            6 &&
        dynamic_probability >
            0.90 &&
        dynamic_trust <
            0.50 &&
        short_recovery_trust <
            0.50 &&
        duplicate_blocked &&
        updates_synchronized &&
        finalize_preserved &&
        surfel->map_persistence_updates ==
            12;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
