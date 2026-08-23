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

    for (int ix = 1; ix <= 8; ++ix) {
        for (int iy = 1; iy <= 8; ++iy) {
            const double x =
                0.1 * static_cast<double>(ix);

            const double y =
                0.1 * static_cast<double>(iy);

            cloud.push_back({
                Vec3(x, y, z),
                0
            });
        }
    }

    return cloud;
}

StabilityMapFusionOptions
makeMOptions() {
    StabilityMapFusionOptions options;

    options.warmup_updates = 3;

    options.transient_geometry_scale = 0.20;

    options.dynamic_geometry_scale = 0.0;

    options.minimum_geometry_weight = 0.0;

    options.unmatched_geometry_weight = 1.0;

    options.max_match_plane_distance = 0.50;

    options
        .association
        .use_normalized_tangent_metric =
            true;

    options
        .association
        .tangent_weight =
            0.25;

    options
        .cap_with_map_persistence_trust =
            true;

    options
        .cap_with_destination_persistence_trust =
            true;

    return options;
}

StabilityMapFusionOptions
makeNOptions() {
    StabilityMapFusionOptions options =
        makeMOptions();

    options.use_innovation_weight =
        true;

    options.innovation_measurement_std =
        0.02;

    options.innovation_map_covariance_scale =
        0.0;

    options.innovation_min_variance =
        1e-8;

    options.innovation_max_variance =
        1.0;

    options.innovation_scale_sigma =
        1.5;

    return options;
}

void initializeOldMap(
    VoxelMap& map
) {
    /*
     * Put the old horizontal surface just below a
     * voxel boundary.
     *
     * voxel_size = 1 m
     *
     * old z = 0.98 -> voxel z = 0
     */
    const PointCloud old_surface =
        makePlane(0.98);

    map.insert(old_surface);
    map.finalize();
}

void printSurfel(
    const char* label,
    const VoxelMap& map,
    const Vec3& query,
    const double distance
) {
    const auto surfel =
        map.findBestSurfel(
            query,
            distance
        );

    std::cout
        << label
        << " valid: "
        << std::boolalpha
        << surfel.has_value()
        << '\n';

    if (!surfel.has_value()) {
        return;
    }

    std::cout
        << label
        << " mean z: "
        << surfel->mean.z()
        << '\n';

    std::cout
        << label
        << " raw observations: "
        << surfel->observations
        << '\n';

    std::cout
        << label
        << " effective observations: "
        << surfel->effective_observations
        << '\n';
}

void runNearMatchedCase() {
    std::cout
        << "\n=== CASE 1: NEW STATIC SURFACE "
           "NEAR OLD SURFACE ===\n";

    VoxelMap map_m(1.0);
    VoxelMap map_n(1.0);

    initializeOldMap(map_m);
    initializeOldMap(map_n);

    /*
     * New static geometry is only 6 cm above the old
     * surface, but crosses the voxel boundary:
     *
     * old: 0.98 -> voxel 0
     * new: 1.04 -> voxel 1
     *
     * Therefore:
     *
     * - it can geometrically match the old surfel;
     * - its actual storage destination is a NEW voxel.
     *
     * This is the important safety case for innovation.
     */
    const PointCloud new_surface =
        makePlane(1.04);

    const StabilityMapFusionOptions m =
        makeMOptions();

    const StabilityMapFusionOptions n =
        makeNOptions();

    for (
        std::uint64_t scan_id = 1;
        scan_id <= 3;
        ++scan_id
    ) {
        const MapFusionResult result_m =
            map_m.insertStabilityAware(
                new_surface,
                scan_id,
                m
            );

        map_m.finalize();

        const MapFusionResult result_n =
            map_n.insertStabilityAware(
                new_surface,
                scan_id,
                n
            );

        map_n.finalize();

        std::cout
            << "\nscan "
            << scan_id
            << '\n';

        std::cout
            << "M matched="
            << result_m.matched_points
            << " unmatched="
            << result_m.unmatched_points
            << " mean fusion weight="
            << result_m.mean_geometry_weight
            << '\n';

        std::cout
            << "N matched="
            << result_n.matched_points
            << " unmatched="
            << result_n.unmatched_points
            << " mean fusion weight="
            << result_n.mean_geometry_weight
            << '\n';

        /*
         * 2 cm gate excludes the old z=0.98 plane from
         * this query and isolates the new z=1.04 plane.
         */
        printSurfel(
            "M new surfel",
            map_m,
            Vec3(0.4, 0.4, 1.04),
            0.02
        );

        printSurfel(
            "N new surfel",
            map_n,
            Vec3(0.4, 0.4, 1.04),
            0.02
        );
    }

    std::cout
        << "\nM voxels: "
        << map_m.voxelCount()
        << '\n';

    std::cout
        << "N voxels: "
        << map_n.voxelCount()
        << '\n';
}

void runUnmatchedCase() {
    std::cout
        << "\n=== CASE 2: COMPLETELY NEW "
           "UNMATCHED STATIC SURFACE ===\n";

    VoxelMap map_m(1.0);
    VoxelMap map_n(1.0);

    initializeOldMap(map_m);
    initializeOldMap(map_n);

    /*
     * Several voxels away from the old surface.
     * Innovation must NOT affect this path because
     * there is no map correspondence.
     */
    const PointCloud new_surface =
        makePlane(2.20);

    const StabilityMapFusionOptions m =
        makeMOptions();

    const StabilityMapFusionOptions n =
        makeNOptions();

    const MapFusionResult result_m =
        map_m.insertStabilityAware(
            new_surface,
            1,
            m
        );

    map_m.finalize();

    const MapFusionResult result_n =
        map_n.insertStabilityAware(
            new_surface,
            1,
            n
        );

    map_n.finalize();

    std::cout
        << "M matched="
        << result_m.matched_points
        << " unmatched="
        << result_m.unmatched_points
        << " mean fusion weight="
        << result_m.mean_geometry_weight
        << '\n';

    std::cout
        << "N matched="
        << result_n.matched_points
        << " unmatched="
        << result_n.unmatched_points
        << " mean fusion weight="
        << result_n.mean_geometry_weight
        << '\n';

    printSurfel(
        "M far surfel",
        map_m,
        Vec3(0.4, 0.4, 2.20),
        0.02
    );

    printSurfel(
        "N far surfel",
        map_n,
        Vec3(0.4, 0.4, 2.20),
        0.02
    );

    std::cout
        << "M voxels: "
        << map_m.voxelCount()
        << '\n';

    std::cout
        << "N voxels: "
        << map_n.voxelCount()
        << '\n';
}

}  // namespace

int main() {
    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO new-static geometry "
           "safety benchmark\n";

    runNearMatchedCase();
    runUnmatchedCase();

    std::cout
        << "\nBENCHMARK COMPLETED\n";

    return EXIT_SUCCESS;
}
