#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makeCorridor() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    /*
     * Floor.
     *
     * Corridor axis = X.
     */
    for (
        double x = -8.0;
        x <= 8.0;
        x += step
    ) {
        for (
            double y = -2.0;
            y <= 2.0;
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

    /*
     * Two long parallel side walls.
     *
     * IMPORTANT:
     * no end wall is added.
     *
     * Therefore translation along X should
     * remain unobservable.
     */
    for (
        double x = -8.0;
        x <= 8.0;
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
                    -2.0,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    x,
                    2.0,
                    z
                ),
                0
            });
        }
    }

    return cloud;
}

}  // namespace

int main() {
    const PointCloud corridor =
        makeCorridor();

    VoxelMap map(
        0.40
    );

    map.insert(
        corridor
    );

    map.finalize();

    PointToPlaneMeasurementOptions options;

    options.max_plane_distance =
        0.50;

    options.measurement_std =
        0.02;

    options.map_covariance_scale =
        1.0;

    options.degeneracy_relative_threshold =
        1e-5;

    options.project_degenerate_directions =
        true;

    Pose pose;

    const auto result =
        PointToPlaneMeasurement::linearize(
            corridor,
            map,
            pose,
            options
        );

    /*
     * Pose error state:
     *
     * 0 rot X
     * 1 rot Y
     * 2 rot Z
     * 3 pos X  <- corridor weak direction
     * 4 pos Y
     * 5 pos Z
     */

    Eigen::Matrix<double, 6, 1>
        translation_x =
            Eigen::Matrix<double, 6, 1>::Zero();

    translation_x(3) =
        1.0;

    Eigen::Matrix<double, 6, 1>
        translation_y =
            Eigen::Matrix<double, 6, 1>::Zero();

    translation_y(4) =
        1.0;

    const double x_observability =
        (
            result.pose_observability_projector *
            translation_x
        ).norm();

    const double y_observability =
        (
            result.pose_observability_projector *
            translation_y
        ).norm();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO corridor observability test\n\n";

    std::cout
        << "points: "
        << corridor.size()
        << '\n';

    std::cout
        << "correspondences: "
        << result.correspondences
        << '\n';

    std::cout
        << "observable directions: "
        << result.observable_directions
        << "/6\n";

    std::cout
        << "degenerate: "
        << std::boolalpha
        << result.degenerate
        << '\n';

    std::cout
        << "condition ratio: "
        << result.information_condition_ratio
        << '\n';

    std::cout
        << "eigenvalues: "
        << result
               .pose_information_eigenvalues
               .transpose()
        << '\n';

    std::cout
        << "\ntranslation X observability: "
        << x_observability
        << '\n';

    std::cout
        << "translation Y observability: "
        << y_observability
        << '\n';

    const bool ok =
        result.correspondences >
            1000 &&
        result.degenerate &&
        result.observable_directions ==
            5 &&
        x_observability <
            1e-6 &&
        y_observability >
            0.99;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
