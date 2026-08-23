#include "our_lio/lidar/deskewer.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace our_lio;

namespace {

Pose trajectory(
    const double alpha
) {
    constexpr double pi =
        3.14159265358979323846;

    Pose pose;

    pose.translation =
        Vec3(
            alpha,
            0.2 * alpha,
            0.0
        );

    pose.rotation =
        Eigen::AngleAxisd(
            alpha * pi / 2.0,
            Vec3::UnitZ()
        ).toRotationMatrix();

    return pose;
}

}  // namespace

int main() {
    constexpr std::uint64_t duration_ns =
        1'000'000'000ULL;

    constexpr int history_samples =
        200;

    constexpr int point_count =
        1000;

    PoseHistory history;

    for (
        int i = 0;
        i <= history_samples;
        ++i
    ) {
        const double alpha =
            static_cast<double>(i) /
            static_cast<double>(history_samples);

        const auto timestamp =
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(duration_ns)
            );

        history.add(
            timestamp,
            trajectory(alpha)
        );
    }

    PointCloud distorted;
    PointCloud expected;

    distorted.reserve(point_count);
    expected.reserve(point_count);

    const Pose reference_pose =
        trajectory(1.0);

    const Pose world_to_reference =
        reference_pose.inverse();

    for (
        int i = 0;
        i < point_count;
        ++i
    ) {
        const double alpha =
            static_cast<double>(i) /
            static_cast<double>(point_count - 1);

        const auto timestamp =
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(duration_ns)
            );

        /*
         * Fixed geometry in the world.
         * Points form a non-symmetric 3D curve so
         * translation and rotation are both observable.
         */
        const Vec3 point_world(
            5.0 +
                0.5 * std::sin(alpha * 7.0),
            -2.0 +
                4.0 * alpha,
            1.0 +
                0.3 * std::cos(alpha * 11.0)
        );

        const Pose measurement_pose =
            trajectory(alpha);

        const Pose world_to_measurement =
            measurement_pose.inverse();

        Point raw;

        raw.position =
            world_to_measurement.transform(
                point_world
            );

        raw.timestamp_ns =
            timestamp;

        distorted.push_back(raw);

        Point target;

        target.position =
            world_to_reference.transform(
                point_world
            );

        target.timestamp_ns =
            duration_ns;

        expected.push_back(target);
    }

    const DeskewResult result =
        Deskewer::deskew(
            distorted,
            history,
            duration_ns
        );

    if (
        result.cloud.size() !=
        expected.size()
    ) {
        std::cerr
            << "FAILED: unexpected output size\n";

        return EXIT_FAILURE;
    }

    double sum_error = 0.0;
    double max_error = 0.0;

    for (
        std::size_t i = 0;
        i < expected.size();
        ++i
    ) {
        const double error =
            (
                result.cloud[i].position -
                expected[i].position
            ).norm();

        sum_error += error;

        if (error > max_error) {
            max_error = error;
        }
    }

    const double mean_error =
        sum_error /
        static_cast<double>(
            expected.size()
        );

    std::cout
        << std::fixed
        << std::setprecision(12);

    std::cout
        << "OUR-LIO LiDAR deskew test\n";

    std::cout
        << "points: "
        << distorted.size()
        << '\n';

    std::cout
        << "corrected: "
        << result.corrected_points
        << '\n';

    std::cout
        << "dropped: "
        << result.dropped_points
        << '\n';

    std::cout
        << "mean error: "
        << mean_error
        << " m\n";

    std::cout
        << "max error: "
        << max_error
        << " m\n";

    /*
     * Pose history is sampled at 200 Hz while the
     * synthetic trajectory is continuously varying,
     * therefore a very small interpolation error
     * is expected.
     */
    const bool ok =
        result.corrected_points ==
            distorted.size() &&
        result.dropped_points == 0 &&
        mean_error < 1e-4 &&
        max_error < 1e-3;

    if (!ok) {
        std::cerr << "\nFAILED\n";
        return EXIT_FAILURE;
    }

    std::cout << "\nPASSED\n";

    return EXIT_SUCCESS;
}
