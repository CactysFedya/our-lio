#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace our_lio;

namespace {

constexpr double kGravity =
    9.80665;

constexpr std::uint64_t kScanDurationNs =
    100'000'000ULL;

void addHorizontalPlane(
    PointCloud& cloud,
    const double z,
    const double step,
    const bool exclude_center
) {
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
            if (
                exclude_center &&
                std::abs(x) <= 1.0 &&
                std::abs(y) <= 1.0
            ) {
                continue;
            }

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

void addCenterPatch(
    PointCloud& cloud,
    const double z
) {
    constexpr double step =
        0.05;

    for (
        double x = -1.0;
        x <= 1.0;
        x += step
    ) {
        for (
            double y = -1.0;
            y <= 1.0;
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
}

void addWalls(
    PointCloud& cloud
) {
    constexpr double step =
        0.12;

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
                    -3.0,
                    y,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    3.0,
                    y,
                    z
                ),
                0
            });
        }
    }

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
                Vec3(
                    x,
                    -3.0,
                    z
                ),
                0
            });

            cloud.push_back({
                Vec3(
                    x,
                    3.0,
                    z
                ),
                0
            });
        }
    }
}

PointCloud makeScene(
    const double patch_height
) {
    PointCloud cloud;

    /*
     * Static floor around the moving central patch.
     */
    addHorizontalPlane(
        cloud,
        0.0,
        0.12,
        true
    );

    /*
     * Static ceiling gives an independent Z
     * constraint, so the moving patch cannot simply
     * drag the whole solution without opposition.
     */
    addHorizontalPlane(
        cloud,
        3.0,
        0.12,
        false
    );

    addWalls(
        cloud
    );

    /*
     * Dense moving geometry.
     */
    addCenterPatch(
        cloud,
        patch_height
    );

    return cloud;
}

PointCloud makeTimedScan(
    const PointCloud& cloud,
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    PointCloud result;

    result.reserve(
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

        result.push_back(
            point
        );
    }

    return result;
}

std::vector<ImuSample> makeStationaryImu(
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    constexpr std::uint64_t dt_ns =
        5'000'000ULL;

    std::vector<ImuSample> result;

    for (
        std::uint64_t timestamp = start_ns;
        timestamp <= end_ns;
        timestamp += dt_ns
    ) {
        ImuSample sample;

        sample.timestamp_ns =
            timestamp;

        /*
         * Specific force measured by a stationary IMU.
         */
        sample.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                kGravity
            );

        sample.angular_velocity_rps =
            Vec3::Zero();

        result.push_back(
            sample
        );
    }

    return result;
}

TightlyCoupledLioOptions
makeBaselineOptions() {
    TightlyCoupledLioOptions options;

    options.voxel_size =
        0.40;

    options.initial_covariance =
        Mat15::Identity() *
        1e-4;

    options.min_correspondences =
        1000;

    options.lidar_measurement.max_plane_distance =
        0.30;

    options.lidar_measurement.measurement_std =
        0.020;

    /*
     * Keep the V3.2 comparison path frozen.
     */
    options.lidar_measurement.use_stability_weighting =
        false;

    options.update_temporal_stability =
        false;

    options.stability_map_update.enabled =
        false;

    options.use_stability_map_fusion =
        false;

    return options;
}

TightlyCoupledLioOptions
makeStabilityOptions() {
    TightlyCoupledLioOptions options =
        makeBaselineOptions();

    /*
     * Temporal inference.
     */
    options.update_temporal_stability =
        true;

    /*
     * S(k-1) -> LiDAR information.
     */
    options.lidar_measurement.use_stability_weighting =
        true;

    options.lidar_measurement.stability_warmup_updates =
        3;

    options.lidar_measurement.transient_information_scale =
        0.35;

    options.lidar_measurement.dynamic_information_scale =
        0.02;

    options.lidar_measurement.minimum_stability_weight =
        0.02;

    /*
     * Hard gate is disabled here because this A/B
     * evaluates the probabilistic soft-fusion path.
     */
    options.stability_map_update.enabled =
        false;

    /*
     * S(k) -> geometry fusion.
     */
    options.use_stability_map_fusion =
        true;

    options.stability_map_fusion.warmup_updates =
        3;

    options.stability_map_fusion.transient_geometry_scale =
        0.20;

    options.stability_map_fusion.dynamic_geometry_scale =
        0.01;

    options.stability_map_fusion.minimum_geometry_weight =
        0.01;

    options.stability_map_fusion.unmatched_geometry_weight =
        1.0;

    options.stability_map_fusion.max_match_plane_distance =
        0.30;

    return options;
}

double centerMapHeight(
    const TightlyCoupledLioOdometry& odometry
) {
    const auto match =
        odometry.map().findBestSurfelMatch(
            Vec3(
                0.0,
                0.0,
                0.0
            ),
            0.40
        );

    if (!match.has_value()) {
        return 0.0;
    }

    return
        match->surfel.mean.z();
}

double centerDynamicProbability(
    const TightlyCoupledLioOdometry& odometry
) {
    const auto match =
        odometry.map().findBestSurfelMatch(
            Vec3(
                0.0,
                0.0,
                0.0
            ),
            0.40
        );

    if (!match.has_value()) {
        return 0.0;
    }

    return
        match->surfel.stability.dynamic;
}

}  // namespace

int main() {
    const PointCloud reference_scene =
        makeScene(
            0.0
        );

    ImuState initial_state;

    initial_state.timestamp_ns =
        0;

    TightlyCoupledLioOdometry baseline(
        makeBaselineOptions()
    );

    TightlyCoupledLioOdometry stability(
        makeStabilityOptions()
    );

    baseline.initialize(
        reference_scene,
        initial_state
    );

    stability.initialize(
        reference_scene,
        initial_state
    );

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO dynamic-scene A/B benchmark\n\n";

    std::cout
        << "reference points: "
        << reference_scene.size()
        << "\n\n";

    /*
     * ------------------------------------------------
     * Phase 1:
     * static history for temporal warm-up
     * ------------------------------------------------
     */

    constexpr int stable_scans =
        6;

    for (
        int scan_index = 0;
        scan_index < stable_scans;
        ++scan_index
    ) {
        const std::uint64_t start_ns =
            static_cast<std::uint64_t>(
                scan_index
            ) *
            kScanDurationNs;

        const std::uint64_t end_ns =
            start_ns +
            kScanDurationNs;

        const PointCloud scan =
            makeTimedScan(
                reference_scene,
                start_ns,
                end_ns
            );

        const auto imu =
            makeStationaryImu(
                start_ns,
                end_ns
            );

        const auto baseline_result =
            baseline.process(
                scan,
                imu,
                end_ns
            );

        const auto stability_result =
            stability.process(
                scan,
                imu,
                end_ns
            );

        if (
            !baseline_result.success ||
            !stability_result.success
        ) {
            std::cerr
                << "FAILED during static warm-up scan "
                << scan_index + 1
                << '\n';

            return EXIT_FAILURE;
        }
    }

    std::cout
        << "static warm-up completed: "
        << stable_scans
        << " scans\n\n";

    /*
     * ------------------------------------------------
     * Phase 2:
     * moving central patch
     * ------------------------------------------------
     *
     * It never coincides with the original floor
     * after the dynamic phase starts.
     */
    constexpr std::array<double, 8>
        patch_heights {
            0.15,
            0.22,
            0.12,
            0.20,
            0.10,
            0.18,
            0.14,
            0.24
        };

    double baseline_max_z_error =
        0.0;

    double stability_max_z_error =
        0.0;

    double baseline_z_error_sum =
        0.0;

    double stability_z_error_sum =
        0.0;

    double minimum_stability_weight =
        1.0;

    double minimum_fusion_weight =
        1.0;

    for (
        std::size_t i = 0;
        i < patch_heights.size();
        ++i
    ) {
        const int scan_index =
            stable_scans +
            static_cast<int>(i);

        const std::uint64_t start_ns =
            static_cast<std::uint64_t>(
                scan_index
            ) *
            kScanDurationNs;

        const std::uint64_t end_ns =
            start_ns +
            kScanDurationNs;

        const PointCloud dynamic_scene =
            makeScene(
                patch_heights[i]
            );

        const PointCloud scan =
            makeTimedScan(
                dynamic_scene,
                start_ns,
                end_ns
            );

        const auto imu =
            makeStationaryImu(
                start_ns,
                end_ns
            );

        const auto baseline_result =
            baseline.process(
                scan,
                imu,
                end_ns
            );

        const auto stability_result =
            stability.process(
                scan,
                imu,
                end_ns
            );

        if (
            !baseline_result.success ||
            !stability_result.success
        ) {
            std::cerr
                << "FAILED during dynamic scan "
                << i + 1
                << '\n';

            return EXIT_FAILURE;
        }

        /*
         * Ground truth platform position is zero.
         */
        const double baseline_z_error =
            std::abs(
                baseline_result
                    .corrected_pose
                    .translation
                    .z()
            );

        const double stability_z_error =
            std::abs(
                stability_result
                    .corrected_pose
                    .translation
                    .z()
            );

        baseline_max_z_error =
            std::max(
                baseline_max_z_error,
                baseline_z_error
            );

        stability_max_z_error =
            std::max(
                stability_max_z_error,
                stability_z_error
            );

        baseline_z_error_sum +=
            baseline_z_error;

        stability_z_error_sum +=
            stability_z_error;

        minimum_stability_weight =
            std::min(
                minimum_stability_weight,
                stability_result
                    .lidar_linearization
                    .mean_stability_weight
            );

        minimum_fusion_weight =
            std::min(
                minimum_fusion_weight,
                stability_result
                    .mean_map_fusion_weight
            );

        std::cout
            << "dynamic "
            << i + 1
            << "/"
            << patch_heights.size()
            << " | object z: "
            << patch_heights[i]
            << " m"
            << " | V3.2 z err: "
            << baseline_z_error
            << " m"
            << " | stability z err: "
            << stability_z_error
            << " m"
            << " | info weight: "
            << stability_result
                   .lidar_linearization
                   .mean_stability_weight
            << " | fusion weight: "
            << stability_result
                   .mean_map_fusion_weight
            << '\n';
    }

    const double dynamic_scan_count =
        static_cast<double>(
            patch_heights.size()
        );

    const double baseline_mean_z_error =
        baseline_z_error_sum /
        dynamic_scan_count;

    const double stability_mean_z_error =
        stability_z_error_sum /
        dynamic_scan_count;

    const double baseline_map_z =
        centerMapHeight(
            baseline
        );

    const double stability_map_z =
        centerMapHeight(
            stability
        );

    const double dynamic_probability =
        centerDynamicProbability(
            stability
        );

    std::cout
        << "\n--- A/B summary ---\n";

    std::cout
        << "V3.2 max Z error: "
        << baseline_max_z_error
        << " m\n";

    std::cout
        << "stability max Z error: "
        << stability_max_z_error
        << " m\n";

    std::cout
        << "V3.2 mean Z error: "
        << baseline_mean_z_error
        << " m\n";

    std::cout
        << "stability mean Z error: "
        << stability_mean_z_error
        << " m\n";

    if (
        baseline_mean_z_error >
        1e-12
    ) {
        std::cout
            << "mean error ratio stability/V3.2: "
            << stability_mean_z_error /
                baseline_mean_z_error
            << '\n';
    }

    std::cout
        << "V3.2 center map Z: "
        << baseline_map_z
        << " m\n";

    std::cout
        << "stability center map Z: "
        << stability_map_z
        << " m\n";

    std::cout
        << "center dynamic probability: "
        << dynamic_probability
        << '\n';

    std::cout
        << "minimum mean LiDAR stability weight: "
        << minimum_stability_weight
        << '\n';

    std::cout
        << "minimum mean map fusion weight: "
        << minimum_fusion_weight
        << '\n';

    std::cout
        << "\nBENCHMARK COMPLETED\n";

    /*
     * No performance assertion yet.
     *
     * First measure the actual behaviour, then freeze
     * scientifically justified regression thresholds.
     */
    return EXIT_SUCCESS;
}
