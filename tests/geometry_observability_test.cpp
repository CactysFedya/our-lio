#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makeGround() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    for (
        double x = -4.0;
        x <= 4.0;
        x += step
    ) {
        for (
            double y = -4.0;
            y <= 4.0;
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

PointCloud makeRoom() {
    PointCloud cloud =
        makeGround();

    constexpr double step =
        0.10;

    for (
        double y = -4.0;
        y <= 4.0;
        y += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            cloud.push_back({
                Vec3(
                    -4.0,
                    y,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    4.0,
                    y,
                    z
                ),
                0
            });
        }
    }

    for (
        double x = -4.0;
        x <= 4.0;
        x += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            cloud.push_back({
                Vec3(
                    x,
                    -4.0,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    x,
                    4.0,
                    z
                ),
                0
            });
        }
    }

    return cloud;
}

PointToPlaneLinearization analyze(
    const PointCloud& cloud
) {
    VoxelMap map(
        0.40
    );

    map.insert(
        cloud
    );

    map.finalize();

    PointToPlaneMeasurementOptions options;

    options.max_plane_distance =
        0.50;

    options.measurement_std =
        0.02;

    /*
     * Enable geometry-aware map uncertainty
     * specifically for V3.1 diagnostics.
     */
    options.map_covariance_scale =
        1.0;

    options.degeneracy_relative_threshold =
        1e-5;

    Pose pose;

    return
        PointToPlaneMeasurement::linearize(
            cloud,
            map,
            pose,
            options
        );
}

}  // namespace

int main() {
    const PointCloud ground =
        makeGround();

    const PointCloud room =
        makeRoom();

    const auto ground_result =
        analyze(
            ground
        );

    const auto room_result =
        analyze(
            room
        );

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO geometry observability test\n\n";

    std::cout
        << "--- Ground only ---\n";

    std::cout
        << "correspondences: "
        << ground_result.correspondences
        << '\n';

    std::cout
        << "observable directions: "
        << ground_result.observable_directions
        << "/6\n";

    std::cout
        << "degenerate: "
        << std::boolalpha
        << ground_result.degenerate
        << '\n';

    std::cout
        << "condition ratio: "
        << ground_result.information_condition_ratio
        << '\n';

    std::cout
        << "eigenvalues: "
        << ground_result
               .pose_information_eigenvalues
               .transpose()
        << '\n';

    std::cout
        << "mean effective std: "
        << ground_result.mean_effective_std
        << " m\n";

    std::cout
        << "\n--- Room ---\n";

    std::cout
        << "correspondences: "
        << room_result.correspondences
        << '\n';

    std::cout
        << "observable directions: "
        << room_result.observable_directions
        << "/6\n";

    std::cout
        << "degenerate: "
        << room_result.degenerate
        << '\n';

    std::cout
        << "condition ratio: "
        << room_result.information_condition_ratio
        << '\n';

    std::cout
        << "eigenvalues: "
        << room_result
               .pose_information_eigenvalues
               .transpose()
        << '\n';

    std::cout
        << "mean effective std: "
        << room_result.mean_effective_std
        << " m\n";

    const bool ok =
        ground_result.correspondences >
            1000 &&
        ground_result.degenerate &&
        ground_result.observable_directions <
            6 &&
        room_result.correspondences >
            1000 &&
        !room_result.degenerate &&
        room_result.observable_directions ==
            6;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
