#include "our_lio/map/voxel_map.hpp"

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
                Vec3(
                    x,
                    y,
                    z
                ),
                0
            });
        }
    }

    return cloud;
}

void addEvidence(
    VoxelMap& map,
    const VoxelKey& key,
    const double residual,
    const int scans,
    std::uint64_t& scan_id
) {
    constexpr double sigma =
        0.020;

    for (
        int scan = 0;
        scan < scans;
        ++scan
    ) {
        SurfelEvidenceAccumulator evidence;

        for (
            int point = 0;
            point < 200;
            ++point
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

        ++scan_id;
    }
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

    VoxelMap map(
        2.0
    );

    map.insert(
        static_plane
    );

    map.finalize();

    const auto initial =
        map.findBestSurfelMatch(
            Vec3(
                0.5,
                0.5,
                0.0
            ),
            0.30
        );

    if (!initial.has_value()) {
        std::cerr
            << "FAILED: initial surfel missing\n";

        return EXIT_FAILURE;
    }

    const VoxelKey key =
        initial->key;

    std::uint64_t scan_id =
        1;

    /*
     * Mature static geometry.
     */
    addEvidence(
        map,
        key,
        0.005,
        20,
        scan_id
    );

    const auto persistent =
        map.findSurfel(
            key
        );

    if (!persistent.has_value()) {
        std::cerr
            << "FAILED: persistent surfel missing\n";

        return EXIT_FAILURE;
    }

    /*
     * Current scan disagrees strongly.
     *
     * Update temporal posterior BEFORE map insertion.
     */
    addEvidence(
        map,
        key,
        0.100,
        1,
        scan_id
    );

    const auto changed =
        map.findSurfel(
            key
        );

    if (!changed.has_value()) {
        std::cerr
            << "FAILED: changed surfel missing\n";

        return EXIT_FAILURE;
    }

    StabilityMapUpdateOptions options;

    options.enabled =
        true;

    options.warmup_updates =
        3;

    options.minimum_persistent_probability =
        0.50;

    options.allow_unmatched_points =
        true;

    const auto filtered =
        map.filterMapUpdateCloud(
            moved_plane,
            0.30,
            options
        );

    /*
     * The changed plane still geometrically matches
     * the old surfel, but posterior stability now
     * says it is transient/non-persistent.
     *
     * Therefore it must NOT alter accumulated
     * persistent geometry.
     */
    map.insert(
        filtered.accepted_cloud
    );

    map.finalize();

    const auto after =
        map.findSurfel(
            key
        );

    if (!after.has_value()) {
        std::cerr
            << "FAILED: final surfel missing\n";

        return EXIT_FAILURE;
    }

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO stability-aware map update test\n\n";

    std::cout
        << "persistent before change: "
        << persistent->stability.persistent
        << '\n';

    std::cout
        << "persistent after change evidence: "
        << changed->stability.persistent
        << '\n';

    std::cout
        << "transient after change evidence: "
        << changed->stability.transient
        << '\n';

    std::cout
        << "input changed points: "
        << moved_plane.size()
        << '\n';

    std::cout
        << "accepted points: "
        << filtered.accepted_cloud.size()
        << '\n';

    std::cout
        << "rejected points: "
        << filtered.rejected_points
        << '\n';

    std::cout
        << "surfel mean z after protected update: "
        << after->mean.z()
        << " m\n";

    const bool ok =
        persistent->stability.persistent >
            0.95 &&
        changed->stability.persistent <
            0.10 &&
        changed->stability.transient >
            0.50 &&
        filtered.rejected_points >
            moved_plane.size() *
            9 /
            10 &&
        after->mean.z() <
            0.005;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
