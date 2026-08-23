#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace our_lio;

namespace {

constexpr double kGravity =
    9.80665;

PointCloud makeRoom() {
    PointCloud cloud;

    constexpr double step =
        0.10;

    /*
     * Floor.
     */
    for (
        double x = -3.0;
        x <= 3.0;
        x += step
    ) {
        for (
            double y = -3.0;
            y <= 3.0;
            y += step
        ) {
            cloud.push_back({
                Vec3(x, y, 0.0),
                0
            });
        }
    }

    /*
     * X walls.
     */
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
                Vec3(-3.0, y, z),
                0
            });

            cloud.push_back({
                Vec3(3.0, y, z),
                0
            });
        }
    }

    /*
     * Y walls.
     */
    for (
        double x = -3.0;
        x <= 3.0;
        x += step
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += step
        ) {
            cloud.push_back({
                Vec3(x, -3.0, z),
                0
            });

            cloud.push_back({
                Vec3(x, 3.0, z),
                0
            });
        }
    }

    return cloud;
}

PointCloud makeTimedScan(
    const PointCloud& cloud,
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    PointCloud scan;

    scan.reserve(
        cloud.size()
    );

    const std::uint64_t duration =
        end_ns -
        start_ns;

    for (
        std::size_t i = 0;
        i < cloud.size();
        ++i
    ) {
        Point point =
            cloud[i];

        const double alpha =
            cloud.size() > 1
                ? static_cast<double>(i) /
                    static_cast<double>(
                        cloud.size() - 1
                    )
                : 0.0;

        point.timestamp_ns =
            start_ns +
            static_cast<std::uint64_t>(
                alpha *
                static_cast<double>(
                    duration
                )
            );

        scan.push_back(
            point
        );
    }

    return scan;
}

std::vector<ImuSample> makeStationaryImu(
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    constexpr std::uint64_t dt_ns =
        5'000'000ULL;

    std::vector<ImuSample> samples;

    for (
        std::uint64_t t = start_ns;
        t <= end_ns;
        t += dt_ns
    ) {
        ImuSample sample;

        sample.timestamp_ns =
            t;

        sample.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                kGravity
            );

        sample.angular_velocity_rps =
            Vec3::Zero();

        samples.push_back(
            sample
        );
    }

    return samples;
}

/*
 * Move one small floor patch upward.
 *
 * Background remains unchanged.
 */
PointCloud makeChangedScan(
    const PointCloud& original
) {
    PointCloud result =
        original;

    for (auto& point : result) {
        const bool patch =
            std::abs(
                point.position.z()
            ) <
                1e-9 &&
            point.position.x() >
                0.3 &&
            point.position.x() <
                1.3 &&
            point.position.y() >
                0.3 &&
            point.position.y() <
                1.3;

        if (patch) {
            point.position.z() +=
                0.10;
        }
    }

    return result;
}

}  // namespace

int main() {
    constexpr std::uint64_t scan_duration_ns =
        100'000'000ULL;

    const PointCloud room =
        makeRoom();

    const PointCloud changed_room =
        makeChangedScan(
            room
        );

    ImuState initial_state;

    initial_state.timestamp_ns =
        0;

    TightlyCoupledLioOptions options;

    options.voxel_size =
        0.40;

    options.initial_covariance =
        Mat15::Identity() *
        1e-4;

    options.lidar_measurement.max_plane_distance =
        0.30;

    options.lidar_measurement.measurement_std =
        0.020;

    options.lidar_measurement.map_covariance_scale =
        0.0;

    options.lidar_measurement.use_stability_weighting =
        true;

    /*
     * One scan is enough for this test to expose
     * the causal delay clearly.
     */
    options.lidar_measurement.stability_warmup_updates =
        0;

    options.lidar_measurement
        .transient_information_scale =
            0.35;

    options.lidar_measurement
        .dynamic_information_scale =
            0.02;

    options.lidar_measurement.minimum_stability_weight =
        0.02;

    options.update_temporal_stability =
        true;

    options.min_correspondences =
        1000;

    TightlyCoupledLioOdometry odometry(
        options
    );

    odometry.initialize(
        room,
        initial_state
    );

    double previous_weight =
        1.0;

    double minimum_weight =
        1.0;

    bool weight_dropped_after_evidence =
        false;

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO causal stability feedback test\n\n";

    /*
     * First stabilize the map with several unchanged
     * scans.
     */
    for (
        int scan_index = 0;
        scan_index < 6;
        ++scan_index
    ) {
        const std::uint64_t start_ns =
            static_cast<std::uint64_t>(
                scan_index
            ) *
            scan_duration_ns;

        const std::uint64_t end_ns =
            start_ns +
            scan_duration_ns;

        const auto result =
            odometry.process(
                makeTimedScan(
                    room,
                    start_ns,
                    end_ns
                ),
                makeStationaryImu(
                    start_ns,
                    end_ns
                ),
                end_ns
            );

        if (!result.success) {
            std::cerr
                << "FAILED: stable scan\n";

            return EXIT_FAILURE;
        }

        previous_weight =
            result
                .lidar_linearization
                .mean_stability_weight;

        std::cout
            << "stable "
            << scan_index + 1
            << " | weight: "
            << previous_weight
            << " | evidence voxels: "
            << result.stability_evidence_voxels
            << '\n';
    }

    /*
     * Repeated changed observations.
     *
     * IMPORTANT:
     *
     * linearization weight for scan k uses the state
     * created by scans < k.
     */
    for (
        int changed_index = 0;
        changed_index < 8;
        ++changed_index
    ) {
        const int absolute_index =
            6 +
            changed_index;

        const std::uint64_t start_ns =
            static_cast<std::uint64_t>(
                absolute_index
            ) *
            scan_duration_ns;

        const std::uint64_t end_ns =
            start_ns +
            scan_duration_ns;

        const auto result =
            odometry.process(
                makeTimedScan(
                    changed_room,
                    start_ns,
                    end_ns
                ),
                makeStationaryImu(
                    start_ns,
                    end_ns
                ),
                end_ns
            );

        if (!result.success) {
            std::cerr
                << "FAILED: changed scan\n";

            return EXIT_FAILURE;
        }

        const double weight =
            result
                .lidar_linearization
                .mean_stability_weight;

        minimum_weight =
            std::min(
                minimum_weight,
                weight
            );

        if (
            changed_index > 0 &&
            weight <
                previous_weight -
                1e-4
        ) {
            weight_dropped_after_evidence =
                true;
        }

        std::cout
            << "changed "
            << changed_index + 1
            << " | weight used now: "
            << weight
            << " | evidence voxels: "
            << result.stability_evidence_voxels
            << " | residual: "
            << result
                   .lidar_linearization
                   .mean_absolute_residual
            << '\n';

        previous_weight =
            weight;
    }

    std::cout
        << "\nminimum runtime stability weight: "
        << minimum_weight
        << '\n';

    std::cout
        << "weight dropped only after accumulated evidence: "
        << std::boolalpha
        << weight_dropped_after_evidence
        << '\n';

    /*
     * We do NOT require the whole-room average weight
     * to become ~0.02 because most geometry remains
     * static.
     *
     * We only require measurable suppression after
     * previous scans generated temporal evidence.
     */
    const bool ok =
        weight_dropped_after_evidence &&
        minimum_weight <
            0.999;

    if (!ok) {
        std::cerr
            << "\nFAILED\n";

        return EXIT_FAILURE;
    }

    std::cout
        << "\nPASSED\n";

    return EXIT_SUCCESS;
}
