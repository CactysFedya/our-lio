#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

PointCloud makeWeakCorridor() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    /*
     * Corridor axis = X.
     *
     * Floor.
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
                Vec3(x, y, 0.0),
                0
            });
        }
    }

    /*
     * Parallel side walls.
     *
     * Strong information for Y and several
     * rotational directions, but no direct
     * translation-X constraint.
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
                Vec3(x, -2.0, z),
                0
            });

            cloud.push_back({
                Vec3(x, 2.0, z),
                0
            });
        }
    }

    /*
     * Small transverse patch.
     *
     * This creates weak, but non-zero,
     * information along corridor X.
     *
     * It is intentionally tiny relative to the
     * complete corridor.
     */
    constexpr double weak_step =
        0.025;

    for (
        double y = -0.20;
        y <= 0.20;
        y += weak_step
    ) {
        for (
            double z = 1.30;
            z <= 1.70;
            z += weak_step
        ) {
            cloud.push_back({
                Vec3(
                    7.0,
                    y,
                    z
                ),
                0
            });
        }
    }

    return cloud;
}

PointToPlaneLinearization linearize(
    const PointCloud& scan,
    const VoxelMap& map,
    const Pose& predicted_pose,
    const bool protection
) {
    PointToPlaneMeasurementOptions options;

    options.max_plane_distance =
        0.50;

    options.huber_delta =
        0.20;

    options.measurement_std =
        0.02;

    /*
     * A deliberately stronger relative threshold.
     *
     * Strong corridor directions remain observable,
     * while the tiny transverse patch should not
     * make X a trusted direction.
     */
    options.degeneracy_relative_threshold =
        1e-2;

    options.project_degenerate_directions =
        protection;

    return
        PointToPlaneMeasurement::linearize(
            scan,
            map,
            predicted_pose,
            options
        );
}

ErrorStateFilter makeFilter(
    const Pose& predicted_pose
) {
    ImuState state;

    state.pose =
        predicted_pose;

    Mat15 covariance =
        Mat15::Identity() *
        1e-4;

    /*
     * Give pose enough prior uncertainty that a
     * weak LiDAR constraint can visibly move the
     * unprotected solution.
     */
    covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() *
        1e-2;

    covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() *
        1e-2;

    return
        ErrorStateFilter(
            state,
            covariance
        );
}

}  // namespace

int main() {
    const PointCloud world =
        makeWeakCorridor();

    VoxelMap map(
        0.40
    );

    map.insert(
        world
    );

    map.finalize();

    /*
     * True sensor pose is identity.
     *
     * Therefore the synthetic scan equals the
     * world geometry in sensor coordinates.
     */
    const PointCloud scan =
        world;

    /*
     * IMU prediction contains two errors:
     *
     * X = weak corridor direction
     * Y = strongly observed direction
     */
    Pose predicted_pose;

    predicted_pose.translation =
        Vec3(
            0.15,
            0.10,
            0.0
        );

    const auto unprotected_measurement =
        linearize(
            scan,
            map,
            predicted_pose,
            false
        );

    const auto protected_measurement =
        linearize(
            scan,
            map,
            predicted_pose,
            true
        );

    if (
        protected_measurement.correspondences <
        1000
    ) {
        std::cerr
            << "FAILED: insufficient correspondences\n";

        return EXIT_FAILURE;
    }

    ErrorStateFilter unprotected_filter =
        makeFilter(
            predicted_pose
        );

    ErrorStateFilter protected_filter =
        makeFilter(
            predicted_pose
        );

    unprotected_filter.correctLinearizedLeastSquares(
        unprotected_measurement.normal_matrix,
        unprotected_measurement.gradient
    );

    protected_filter.correctLinearizedLeastSquares(
        protected_measurement.normal_matrix,
        protected_measurement.gradient
    );

    const double initial_x_error =
        std::abs(
            predicted_pose.translation.x()
        );

    const double initial_y_error =
        std::abs(
            predicted_pose.translation.y()
        );

    const double unprotected_x =
        std::abs(
            unprotected_filter
                .state()
                .pose
                .translation
                .x()
        );

    const double protected_x =
        std::abs(
            protected_filter
                .state()
                .pose
                .translation
                .x()
        );

    const double unprotected_y =
        std::abs(
            unprotected_filter
                .state()
                .pose
                .translation
                .y()
        );

    const double protected_y =
        std::abs(
            protected_filter
                .state()
                .pose
                .translation
                .y()
        );

    const double unprotected_x_correction =
        std::abs(
            initial_x_error -
            unprotected_x
        );

    const double protected_x_correction =
        std::abs(
            initial_x_error -
            protected_x
        );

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
            protected_measurement
                .pose_observability_projector *
            translation_x
        ).norm();

    const double y_observability =
        (
            protected_measurement
                .pose_observability_projector *
            translation_y
        ).norm();

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO degeneracy protection test\n\n";

    std::cout
        << "correspondences: "
        << protected_measurement.correspondences
        << '\n';

    std::cout
        << "observable directions: "
        << protected_measurement.observable_directions
        << "/6\n";

    std::cout
        << "degenerate: "
        << std::boolalpha
        << protected_measurement.degenerate
        << '\n';

    std::cout
        << "condition ratio: "
        << protected_measurement
               .information_condition_ratio
        << '\n';

    std::cout
        << "eigenvalues: "
        << protected_measurement
               .pose_information_eigenvalues
               .transpose()
        << '\n';

    std::cout
        << "\nX observability: "
        << x_observability
        << '\n';

    std::cout
        << "Y observability: "
        << y_observability
        << '\n';

    std::cout
        << "\n--- Initial prediction ---\n";

    std::cout
        << "X error: "
        << initial_x_error
        << " m\n";

    std::cout
        << "Y error: "
        << initial_y_error
        << " m\n";

    std::cout
        << "\n--- Unprotected LiDAR update ---\n";

    std::cout
        << "X error after: "
        << unprotected_x
        << " m\n";

    std::cout
        << "Y error after: "
        << unprotected_y
        << " m\n";

    std::cout
        << "X correction magnitude: "
        << unprotected_x_correction
        << " m\n";

    std::cout
        << "\n--- Protected LiDAR update ---\n";

    std::cout
        << "X error after: "
        << protected_x
        << " m\n";

    std::cout
        << "Y error after: "
        << protected_y
        << " m\n";

    std::cout
        << "X correction magnitude: "
        << protected_x_correction
        << " m\n";

    /*
     * Expected behavior:
     *
     * 1. Scene is classified as degenerate.
     * 2. X lies mostly outside observable subspace.
     * 3. Y remains strongly observable.
     * 4. Protected update barely changes X.
     * 5. Protected update still corrects Y strongly.
     * 6. Unprotected update uses the weak X feature
     *    noticeably more than protected update.
     */

    const bool ok =
        protected_measurement.degenerate &&
        protected_measurement.observable_directions <
            6 &&
        x_observability <
            0.10 &&
        y_observability >
            0.90 &&
        protected_x_correction <
            0.01 &&
        protected_y <
            0.03 &&
        unprotected_x_correction >
            protected_x_correction +
            0.01;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
