#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iostream>

using namespace our_lio;

namespace {

void addPatch(
    PointCloud& cloud,
    const double x_min,
    const double x_max,
    const double z
) {
    for (
        double x = x_min;
        x <= x_max;
        x += 0.05
    ) {
        for (
            double y = 0.05;
            y <= 0.35;
            y += 0.05
        ) {
            cloud.push_back({
                Vec3(
                    x,
                    y,
                    z
                ),
                0
            });
        }
    }
}

}  // namespace

int main() {
    PointCloud cloud;

    /*
     * Two neighboring almost-coplanar surfels.
     *
     * Left patch is physically closer in the tangent
     * plane but has a small 6 mm normal offset.
     *
     * The historical matcher can prefer the farther
     * patch because normal distance dominates its
     * weak 0.05 center-distance term.
     */
    addPatch(
        cloud,
        0.05,
        0.35,
        0.006
    );

    addPatch(
        cloud,
        0.45,
        0.75,
        0.000
    );

    VoxelMap map(
        0.40
    );

    map.insert(
        cloud
    );

    map.finalize();

    const Vec3 query(
        0.35,
        0.20,
        0.0
    );

    const auto historical =
        map.findBestSurfelMatch(
            query,
            0.10
        );

    SurfelAssociationOptions stable_options;

    stable_options.use_normalized_tangent_metric =
        true;

    stable_options.tangent_weight =
        0.25;

    const auto stable =
        map.findBestSurfelMatch(
            query,
            0.10,
            stable_options
        );

    if (
        !historical.has_value() ||
        !stable.has_value()
    ) {
        std::cerr
            << "FAILED: correspondence missing\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "OUR-LIO surfel association test\n\n";

    std::cout
        << "historical key x: "
        << historical->key.x
        << '\n';

    std::cout
        << "stable key x: "
        << stable->key.x
        << '\n';

    /*
     * Query belongs spatially to voxel x=0.
     *
     * Stable association should preserve locality.
     */
    const bool ok =
        stable->key.x == 0;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
