#include "our_lio/map/voxel_map.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makePlane(
    const double z
) {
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
                Vec3(x, y, z),
                0
            });
        }
    }

    return cloud;
}

VoxelKey findKey(
    const VoxelMap& map
) {
    const auto match =
        map.findBestSurfelMatch(
            Vec3(
                0.5,
                0.5,
                0.0
            ),
            0.30
        );

    if (!match.has_value()) {
        std::cerr
            << "FAILED: no surfel\n";

        std::exit(
            EXIT_FAILURE
        );
    }

    return match->key;
}

void updateStability(
    VoxelMap& map,
    const VoxelKey& key,
    const double residual,
    const std::uint64_t scan_id
) {
    constexpr double sigma =
        0.020;

    SurfelEvidenceAccumulator evidence;

    for (
        int i = 0;
        i < 500;
        ++i
    ) {
        evidence.add(
            key,
            residual,
            sigma
        );
    }

    map.applyStabilityEvidence(
        evidence,
        scan_id
    );
}

}  // namespace

int main() {
    const PointCloud static_plane =
        makePlane(
            0.0
        );

    const PointCloud moved_plane =
        makePlane(
            0.10
        );

    VoxelMap baseline(
        2.0
    );

    VoxelMap protected_map(
        2.0
    );

    baseline.insert(
        static_plane
    );

    protected_map.insert(
        static_plane
    );

    baseline.finalize();

    protected_map.finalize();

    const VoxelKey baseline_key =
        findKey(
            baseline
        );

    const VoxelKey protected_key =
        findKey(
            protected_map
        );

    std::uint64_t scan_id =
        1;

    /*
     * Establish persistent geometry.
     */
    for (
        int scan = 0;
        scan < 20;
        ++scan
    ) {
        updateStability(
            baseline,
            baseline_key,
            0.005,
            scan_id
        );

        updateStability(
            protected_map,
            protected_key,
            0.005,
            scan_id
        );

        ++scan_id;
    }

    StabilityMapFusionOptions options;

    options.warmup_updates =
        3;

    options.transient_geometry_scale =
        0.20;

    options.dynamic_geometry_scale =
        0.01;

    options.minimum_geometry_weight =
        0.01;

    options.unmatched_geometry_weight =
        1.0;

    options.max_match_plane_distance =
        0.30;

    double last_fusion_weight =
        1.0;

    for (
        int scan = 0;
        scan < 8;
        ++scan
    ) {
        /*
         * Current scan first changes temporal
         * posterior.
         */
        updateStability(
            baseline,
            baseline_key,
            0.100,
            scan_id
        );

        updateStability(
            protected_map,
            protected_key,
            0.100,
            scan_id
        );

        /*
         * Frozen map behavior.
         */
        baseline.insert(
            moved_plane
        );

        /*
         * Stability-aware geometry fusion.
         */
        const MapFusionResult fusion =
            protected_map.insertStabilityAware(
                moved_plane,
                options
            );

        last_fusion_weight =
            fusion.mean_geometry_weight;

        baseline.finalize();

        protected_map.finalize();

        ++scan_id;
    }

    const auto baseline_surfel =
        baseline.findSurfel(
            baseline_key
        );

    const auto protected_surfel =
        protected_map.findSurfel(
            protected_key
        );

    if (
        !baseline_surfel.has_value() ||
        !protected_surfel.has_value()
    ) {
        std::cerr
            << "FAILED: final surfel missing\n";

        return EXIT_FAILURE;
    }

    const double baseline_shift =
        std::abs(
            baseline_surfel->mean.z()
        );

    const double protected_shift =
        std::abs(
            protected_surfel->mean.z()
        );

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO stability-aware map fusion test\n\n";

    std::cout
        << "baseline map Z shift: "
        << baseline_shift
        << " m\n";

    std::cout
        << "protected map Z shift: "
        << protected_shift
        << " m\n";

    std::cout
        << "last fusion weight: "
        << last_fusion_weight
        << '\n';

    std::cout
        << "dynamic probability: "
        << protected_surfel
               ->stability
               .dynamic
        << '\n';

    std::cout
        << "raw observations: "
        << protected_surfel
               ->observations
        << '\n';

    std::cout
        << "effective observations: "
        << protected_surfel
               ->effective_observations
        << '\n';

    const bool ok =
        baseline_shift >
            0.07 &&
        protected_shift <
            0.025 &&
        protected_shift <
            baseline_shift *
            0.35 &&
        last_fusion_weight <
            0.05 &&
        protected_surfel
            ->stability
            .dynamic >
            0.90 &&
        protected_surfel
            ->effective_observations <
        static_cast<double>(
            protected_surfel->observations
        );

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
