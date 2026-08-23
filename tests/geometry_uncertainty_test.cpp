#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makeCleanWall() {
    PointCloud cloud;

    constexpr double step = 0.05;

    for (
        double y = -3.0;
        y <= 3.0;
        y += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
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

    return cloud;
}

PointCloud makeNoisyWall() {
    PointCloud cloud;

    constexpr double step = 0.05;

    for (
        double y = -3.0;
        y <= 3.0;
        y += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            /*
             * Deterministic displacement along
             * the wall normal.
             *
             * No RNG is used so this test remains
             * exactly reproducible.
             */
            const double normal_noise =
                0.030 *
                    std::sin(
                        17.0 * y +
                        11.0 * z
                    ) +
                0.010 *
                    std::cos(
                        9.0 * y -
                        13.0 * z
                    );

            cloud.push_back({
                Vec3(
                    4.0 + normal_noise,
                    y,
                    z
                ),
                0
            });
        }
    }

    return cloud;
}

PointToPlaneLinearization analyze(
    const PointCloud& map_cloud,
    const PointCloud& scan
) {
    VoxelMap map(
        0.40
    );

    map.insert(
        map_cloud
    );

    map.finalize();

    PointToPlaneMeasurementOptions options;

    options.max_plane_distance =
        0.25;

    options.huber_delta =
        0.10;

    options.measurement_std =
        0.02;

    /*
     * Enable geometry-aware uncertainty.
     *
     * A value > 1 is intentional for this synthetic
     * unit test so the effect is clearly measurable.
     * Runtime calibration will be handled separately.
     */
    options.map_covariance_scale =
        4.0;

    Pose pose;

    return
        PointToPlaneMeasurement::linearize(
            scan,
            map,
            pose,
            options
        );
}

}  // namespace

int main() {
    const PointCloud clean_wall =
        makeCleanWall();

    const PointCloud noisy_wall =
        makeNoisyWall();

    /*
     * LiDAR scan itself is ideal here.
     *
     * We deliberately change only map/surfel
     * uncertainty.
     */
    const PointCloud scan =
        clean_wall;

    const auto clean_result =
        analyze(
            clean_wall,
            scan
        );

    const auto noisy_result =
        analyze(
            noisy_wall,
            scan
        );

    const double clean_information =
        clean_result
            .pose_information
            .trace();

    const double noisy_information =
        noisy_result
            .pose_information
            .trace();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO geometry uncertainty test\n\n";

    std::cout
        << "--- Clean surfels ---\n";

    std::cout
        << "correspondences: "
        << clean_result.correspondences
        << '\n';

    std::cout
        << "mean effective std: "
        << clean_result.mean_effective_std
        << " m\n";

    std::cout
        << "information trace: "
        << clean_information
        << '\n';

    std::cout
        << "\n--- Noisy surfels ---\n";

    std::cout
        << "correspondences: "
        << noisy_result.correspondences
        << '\n';

    std::cout
        << "mean effective std: "
        << noisy_result.mean_effective_std
        << " m\n";

    std::cout
        << "information trace: "
        << noisy_information
        << '\n';

    const bool uncertainty_increased =
        noisy_result.mean_effective_std >
        clean_result.mean_effective_std +
            1e-4;

    const bool information_decreased =
        noisy_information <
        clean_information;

    const bool ok =
        clean_result.correspondences >
            1000 &&
        noisy_result.correspondences >
            1000 &&
        uncertainty_increased &&
        information_decreased;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
