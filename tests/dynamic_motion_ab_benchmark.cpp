#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <locale>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace our_lio;

namespace {

constexpr double kPi =
    3.14159265358979323846;

constexpr double kGravity =
    9.80665;

constexpr double kYawRate =
    10.0 * kPi / 180.0;

constexpr double kGyroBias =
    0.5 * kPi / 180.0;

constexpr std::uint64_t kScanDurationNs =
    100'000'000ULL;

constexpr int kWarmupScans =
    6;

constexpr int kDynamicScans =
    12;

const Vec3 kVelocityWorld(
    0.40,
    0.10,
    0.0
);

struct Environment {
    PointCloud static_world;
    PointCloud dynamic_patch;
};

Pose truthPose(
    const std::uint64_t timestamp_ns
) {
    const double t =
        static_cast<double>(
            timestamp_ns
        ) *
        1e-9;

    Pose pose;

    pose.translation =
        kVelocityWorld *
        t;

    pose.rotation =
        Eigen::AngleAxisd(
            kYawRate * t,
            Vec3::UnitZ()
        ).toRotationMatrix();

    return pose;
}

double rotationErrorDegrees(
    const Mat3& estimated,
    const Mat3& truth
) {
    const Mat3 delta =
        truth.transpose() *
        estimated;

    return
        std::abs(
            Eigen::AngleAxisd(
                delta
            ).angle()
        ) *
        180.0 /
        kPi;
}

/*
 * Static environment intentionally has a hole in the
 * center floor.
 *
 * The dynamic patch initially fills this hole.
 */
Environment makeEnvironment() {
    Environment environment;

    constexpr double static_step =
        0.10;

    /*
     * Static floor excluding central object region.
     */
    for (
        double x = -4.0;
        x <= 4.0;
        x += static_step
    ) {
        for (
            double y = -4.0;
            y <= 4.0;
            y += static_step
        ) {
            if (
                std::abs(x) <= 1.0 &&
                std::abs(y) <= 1.0
            ) {
                continue;
            }

            environment.static_world.push_back({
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
     * Ceiling.
     *
     * This provides an independent vertical
     * constraint against the moving horizontal
     * surface.
     */
    for (
        double x = -4.0;
        x <= 4.0;
        x += 0.15
    ) {
        for (
            double y = -4.0;
            y <= 4.0;
            y += 0.15
        ) {
            environment.static_world.push_back({
                Vec3(
                    x,
                    y,
                    3.0
                ),
                0
            });
        }
    }

    /*
     * X walls.
     */
    for (
        double y = -4.0;
        y <= 4.0;
        y += 0.12
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += 0.12
        ) {
            environment.static_world.push_back({
                Vec3(
                    -4.0,
                    y,
                    z
                ),
                0
            });

            environment.static_world.push_back({
                Vec3(
                    4.0,
                    y,
                    z
                ),
                0
            });
        }
    }

    /*
     * Y walls.
     */
    for (
        double x = -4.0;
        x <= 4.0;
        x += 0.12
    ) {
        for (
            double z = 0.0;
            z <= 3.0;
            z += 0.12
        ) {
            environment.static_world.push_back({
                Vec3(
                    x,
                    -4.0,
                    z
                ),
                0
            });

            environment.static_world.push_back({
                Vec3(
                    x,
                    4.0,
                    z
                ),
                0
            });
        }
    }

    /*
     * Dense dynamic patch.
     *
     * It starts at z=0 and therefore initially looks
     * like ordinary persistent floor geometry.
     */
    constexpr double dynamic_step =
        0.04;

    for (
        double x = -1.0;
        x <= 1.0;
        x += dynamic_step
    ) {
        for (
            double y = -1.0;
            y <= 1.0;
            y += dynamic_step
        ) {
            environment.dynamic_patch.push_back({
                Vec3(
                    x,
                    y,
                    0.0
                ),
                0
            });
        }
    }

    return environment;
}

/*
 * Object is static during temporal warm-up.
 *
 * Afterwards it oscillates vertically in world
 * coordinates independently of the robot.
 *
 * Range is approximately [0, 0.24] m.
 */
double dynamicHeight(
    const std::uint64_t timestamp_ns
) {
    const double t =
        static_cast<double>(
            timestamp_ns
        ) *
        1e-9;

    const double motion_start =
        static_cast<double>(
            kWarmupScans
        ) *
        static_cast<double>(
            kScanDurationNs
        ) *
        1e-9;

    if (t <= motion_start) {
        return 0.0;
    }

    const double motion_time =
        t -
        motion_start;

    constexpr double frequency_hz =
        1.15;

    return
        0.12 *
        (
            1.0 -
            std::cos(
                2.0 *
                kPi *
                frequency_hz *
                motion_time
            )
        );
}

/*
 * Generate one real raw LiDAR scan.
 *
 * Static world remains fixed.
 * Dynamic points move independently for EACH point
 * timestamp.
 *
 * Robot motion is also evaluated at each point
 * timestamp, so the existing deskew pipeline remains
 * under exactly the same conditions as the frozen V3
 * sequence test.
 */
PointCloud makeRawScan(
    const Environment& environment,
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    PointCloud scan;

    const std::size_t total_points =
        environment.static_world.size() +
        environment.dynamic_patch.size();

    scan.reserve(
        total_points
    );

    const std::uint64_t duration_ns =
        end_ns -
        start_ns;

    std::size_t global_index =
        0;

    const auto timestampForIndex =
        [&](
            const std::size_t index
        ) {
            const double alpha =
                total_points > 1
                    ? static_cast<double>(
                          index
                      ) /
                      static_cast<double>(
                          total_points - 1
                      )
                    : 0.0;

            return
                start_ns +
                static_cast<std::uint64_t>(
                    alpha *
                    static_cast<double>(
                        duration_ns
                    )
                );
        };

    /*
     * Static geometry.
     */
    for (
        const auto& world_point :
        environment.static_world
    ) {
        const std::uint64_t timestamp =
            timestampForIndex(
                global_index
            );

        const Pose robot_pose =
            truthPose(
                timestamp
            );

        Point point;

        point.position =
            robot_pose
                .inverse()
                .transform(
                    world_point.position
                );

        point.timestamp_ns =
            timestamp;

        scan.push_back(
            point
        );

        ++global_index;
    }

    /*
     * Dynamic geometry.
     */
    for (
        const auto& base_point :
        environment.dynamic_patch
    ) {
        const std::uint64_t timestamp =
            timestampForIndex(
                global_index
            );

        Vec3 moving_world =
            base_point.position;

        moving_world.z() +=
            dynamicHeight(
                timestamp
            );

        const Pose robot_pose =
            truthPose(
                timestamp
            );

        Point point;

        point.position =
            robot_pose
                .inverse()
                .transform(
                    moving_world
                );

        point.timestamp_ns =
            timestamp;

        scan.push_back(
            point
        );

        ++global_index;
    }

    return scan;
}

std::vector<ImuSample> makeImu(
    const std::uint64_t start_ns,
    const std::uint64_t end_ns
) {
    constexpr std::uint64_t dt_ns =
        5'000'000ULL;

    std::vector<ImuSample> samples;

    for (
        std::uint64_t timestamp = start_ns;
        timestamp <= end_ns;
        timestamp += dt_ns
    ) {
        ImuSample sample;

        sample.timestamp_ns =
            timestamp;

        /*
         * Same IMU model as the frozen V3 sequence
         * test.
         */
        sample.acceleration_mps2 =
            Vec3(
                0.0,
                0.0,
                kGravity
            );

        sample.angular_velocity_rps =
            Vec3(
                0.0,
                0.0,
                kYawRate +
                    kGyroBias
            );

        samples.push_back(
            sample
        );
    }

    return samples;
}

PointCloud initialReferenceCloud(
    const Environment& environment
) {
    PointCloud cloud =
        environment.static_world;

    cloud.insert(
        cloud.end(),
        environment.dynamic_patch.begin(),
        environment.dynamic_patch.end()
    );

    return cloud;
}

TightlyCoupledLioOptions baseOptions() {
    TightlyCoupledLioOptions options;

    options.voxel_size =
        0.40;

    options.initial_covariance =
        Mat15::Identity() *
        1e-4;

    options.initial_covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() *
        1e-3;

    options.initial_covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() *
        1e-3;

    options.initial_covariance.block<3, 3>(
        9,
        9
    ) =
        Mat3::Identity() *
        1e-2;

    options.lidar_measurement.max_plane_distance =
        0.50;

    options.lidar_measurement.huber_delta =
        0.10;

    options.lidar_measurement.measurement_std =
        0.02;

    options.min_correspondences =
        1000;

    return options;
}

TightlyCoupledLioOptions baselineOptions() {
    TightlyCoupledLioOptions options =
        baseOptions();

    /*
     * Frozen V3.2 behaviour.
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

TightlyCoupledLioOptions stabilityOptions() {
    TightlyCoupledLioOptions options =
        baseOptions();

    /*
     * Temporal posterior.
     */
    options.update_temporal_stability =
        true;

    /*
     * S(k-1) -> measurement information.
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
     * IMPORTANT:
     *
     * Registration keeps the historical matcher.
     *
     * Only temporal identity uses the locality-aware
     * association.
     */
    options
        .lidar_measurement
        .temporal_association
        .use_normalized_tangent_metric =
            true;

    options
        .lidar_measurement
        .temporal_association
        .tangent_weight =
            0.25;

    /*
     * Use probabilistic soft geometry fusion for this
     * experiment.
     */
    options.stability_map_update.enabled =
        false;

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
        0.50;

    /*
     * Map stability also follows the temporal
     * identity association rather than the pose
     * registration association.
     */
    options
        .stability_map_fusion
        .association
        .use_normalized_tangent_metric =
            true;

    options
        .stability_map_fusion
        .association
        .tangent_weight =
            0.25;

    return options;
}

struct Metrics {
    double translation_error_sum =
        0.0;

    double translation_error_squared_sum =
        0.0;

    double rotation_error_sum =
        0.0;

    double max_translation_error =
        0.0;

    double max_rotation_error =
        0.0;

    std::size_t samples =
        0;

    void add(
        const double translation_error,
        const double rotation_error
    ) {
        translation_error_sum +=
            translation_error;

        translation_error_squared_sum +=
            translation_error *
            translation_error;

        rotation_error_sum +=
            rotation_error;

        max_translation_error =
            std::max(
                max_translation_error,
                translation_error
            );

        max_rotation_error =
            std::max(
                max_rotation_error,
                rotation_error
            );

        ++samples;
    }

    [[nodiscard]]
    double meanTranslation() const {
        return
            translation_error_sum /
            static_cast<double>(
                samples
            );
    }

    [[nodiscard]]
    double rmsTranslation() const {
        return
            std::sqrt(
                translation_error_squared_sum /
                static_cast<double>(
                    samples
                )
            );
    }

    [[nodiscard]]
    double meanRotation() const {
        return
            rotation_error_sum /
            static_cast<double>(
                samples
            );
    }
};

struct ExportSample {
    std::uint64_t stamp;
    Pose truth;
    Pose baseline;
    Pose stability;
};

std::ofstream exportFile(const std::filesystem::path& path) {
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(17);
    return out;
}

void writePose(std::ostream& out, std::uint64_t stamp, const Pose& pose) {
    const Eigen::Quaterniond q(pose.rotation);
    out << stamp / 1000000000ULL << '.'
        << std::setw(9) << std::setfill('0') << stamp % 1000000000ULL
        << std::setfill(' ') << ' '
        << pose.translation.x() << ' ' << pose.translation.y() << ' '
        << pose.translation.z() << ' ' << q.x() << ' ' << q.y() << ' '
        << q.z() << ' ' << q.w() << '\n';
}

void writeCloud(const std::filesystem::path& path, const PointCloud& cloud) {
    auto out = exportFile(path);
    out << "ply\nformat ascii 1.0\nelement vertex " << cloud.size()
        << "\nproperty double x\nproperty double y\nproperty double z\nend_header\n";
    for (const auto& p : cloud)
        out << p.position.x() << ' ' << p.position.y() << ' ' << p.position.z() << '\n';
    out.close();
}

void writeSurfels(const std::filesystem::path& path, const VoxelMap& map) {
    const auto surfels = map.surfelSnapshot();
    auto out = exportFile(path);
    out << "ply\nformat ascii 1.0\nelement vertex " << surfels.size()
        << "\nproperty double x\nproperty double y\nproperty double z"
        << "\nproperty double nx\nproperty double ny\nproperty double nz\nend_header\n";
    for (const auto& s : surfels)
        out << s.mean.x() << ' ' << s.mean.y() << ' ' << s.mean.z() << ' '
            << s.normal.x() << ' ' << s.normal.y() << ' ' << s.normal.z() << '\n';
    out.close();
}

void exportResults(const std::filesystem::path& dir, const Environment& env,
                   const std::vector<ExportSample>& samples,
                   const VoxelMap& baseline, const VoxelMap& stability) {
    if (!std::filesystem::create_directories(dir))
        throw std::runtime_error("Export directory already exists; choose a fresh path");
    auto truth = exportFile(dir / "truth.tum");
    auto base = exportFile(dir / "baseline.tum");
    auto stable = exportFile(dir / "stability.tum");
    auto csv = exportFile(dir / "errors.csv");
    csv << "stamp_ns,baseline_position_m,stability_position_m,baseline_z_m,stability_z_m\n";
    for (const auto& r : samples) {
        writePose(truth, r.stamp, r.truth);
        writePose(base, r.stamp, r.baseline);
        writePose(stable, r.stamp, r.stability);
        const Vec3 a = r.baseline.translation - r.truth.translation;
        const Vec3 b = r.stability.translation - r.truth.translation;
        csv << r.stamp << ',' << a.norm() << ',' << b.norm() << ','
            << a.z() << ',' << b.z() << '\n';
    }
    truth.close(); base.close(); stable.close(); csv.close();
    writeCloud(dir / "truth-static.ply", env.static_world);
    writeCloud(dir / "truth-initial-dynamic.ply", env.dynamic_patch);
    writeSurfels(dir / "baseline-map.ply", baseline);
    writeSurfels(dir / "stability-map.ply", stability);
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && (argc != 3 || std::string_view(argv[1]) != "--export")) {
        std::cerr << "Usage: dynamic_motion_ab_benchmark [--export NEW_DIRECTORY]\n";
        return EXIT_FAILURE;
    }
    const bool exporting = argc == 3;
    std::vector<ExportSample> samples;
    constexpr int total_scans =
        kWarmupScans +
        kDynamicScans;

    const Environment environment =
        makeEnvironment();

    const PointCloud reference =
        initialReferenceCloud(
            environment
        );

    ImuState initial_state;

    initial_state.timestamp_ns =
        0;

    initial_state.pose =
        truthPose(
            0
        );

    initial_state.velocity =
        kVelocityWorld;

    TightlyCoupledLioOdometry baseline(
        baselineOptions()
    );

    TightlyCoupledLioOdometry stability(
        stabilityOptions()
    );

    baseline.initialize(
        reference,
        initial_state
    );

    stability.initialize(
        reference,
        initial_state
    );

    if (exporting) samples.push_back({0, initial_state.pose, initial_state.pose, initial_state.pose});

    /*
     * Track the SAME map element through the whole
     * experiment.
     *
     * Do not perform a new spatial nearest-surfel
     * query at the end because map geometry and
     * neighboring surfels evolve over time.
     */
    const auto tracked_match =
        stability
            .map()
            .findBestSurfelMatch(
                Vec3(
                    0.0,
                    0.0,
                    0.0
                ),
                0.50
            );

    if (!tracked_match.has_value()) {
        std::cerr
            << "FAILED: initial dynamic surfel missing\n";

        return EXIT_FAILURE;
    }

    const VoxelKey tracked_dynamic_key =
        tracked_match->key;

    Metrics baseline_metrics;

    Metrics stability_metrics;

    double minimum_information_weight =
        1.0;

    double minimum_fusion_weight =
        1.0;

    double maximum_dynamic_probability =
        0.0;

    double minimum_persistent_probability =
        1.0;

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO moving-platform dynamic-scene "
           "A/B benchmark\n\n";

    std::cout
        << "reference points: "
        << reference.size()
        << '\n';

    std::cout
        << "static points: "
        << environment.static_world.size()
        << '\n';

    std::cout
        << "dynamic points: "
        << environment.dynamic_patch.size()
        << '\n';

    std::cout
        << "warm-up scans: "
        << kWarmupScans
        << '\n';

    std::cout
        << "dynamic scans: "
        << kDynamicScans
        << "\n\n";

    for (
        int scan_index = 0;
        scan_index < total_scans;
        ++scan_index
    ) {
        const std::uint64_t start_ns =
            static_cast<std::uint64_t>(
                scan_index
            ) *
            kScanDurationNs;

        const std::uint64_t end_ns =
            static_cast<std::uint64_t>(
                scan_index + 1
            ) *
            kScanDurationNs;

        const PointCloud raw_scan =
            makeRawScan(
                environment,
                start_ns,
                end_ns
            );

        const auto imu =
            makeImu(
                start_ns,
                end_ns
            );

        const auto baseline_result =
            baseline.process(
                raw_scan,
                imu,
                end_ns
            );

        const auto stability_result =
            stability.process(
                raw_scan,
                imu,
                end_ns
            );

        if (
            !baseline_result.success ||
            !stability_result.success
        ) {
            std::cerr
                << "FAILED: scan "
                << scan_index + 1
                << '\n';

            return EXIT_FAILURE;
        }

        const Pose truth =
            truthPose(
                end_ns
            );

        if (exporting) samples.push_back({end_ns, truth, baseline_result.corrected_pose, stability_result.corrected_pose});

        const double baseline_translation_error =
            (
                baseline_result
                    .corrected_pose
                    .translation -
                truth.translation
            ).norm();

        const double stability_translation_error =
            (
                stability_result
                    .corrected_pose
                    .translation -
                truth.translation
            ).norm();

        const double baseline_rotation_error =
            rotationErrorDegrees(
                baseline_result
                    .corrected_pose
                    .rotation,
                truth.rotation
            );

        const double stability_rotation_error =
            rotationErrorDegrees(
                stability_result
                    .corrected_pose
                    .rotation,
                truth.rotation
            );

        /*
         * Warm-up is deliberately excluded from the
         * A/B dynamic-scene metrics.
         */
        if (
            scan_index >=
            kWarmupScans
        ) {
            baseline_metrics.add(
                baseline_translation_error,
                baseline_rotation_error
            );

            stability_metrics.add(
                stability_translation_error,
                stability_rotation_error
            );

            minimum_information_weight =
                std::min(
                    minimum_information_weight,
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
        }

        const double object_height =
            dynamicHeight(
                end_ns
            );

        double tracked_dynamic_probability =
            0.0;

        double tracked_persistent_probability =
            0.0;

        std::size_t tracked_updates =
            0;

        const auto tracked_surfel =
            stability
                .map()
                .findSurfel(
                    tracked_dynamic_key
                );

        if (tracked_surfel.has_value()) {
            tracked_dynamic_probability =
                tracked_surfel
                    ->stability
                    .dynamic;

            tracked_persistent_probability =
                tracked_surfel
                    ->stability
                    .persistent;

            tracked_updates =
                tracked_surfel
                    ->stability_updates;

            if (
                scan_index >=
                kWarmupScans
            ) {
                maximum_dynamic_probability =
                    std::max(
                        maximum_dynamic_probability,
                        tracked_dynamic_probability
                    );

                minimum_persistent_probability =
                    std::min(
                        minimum_persistent_probability,
                        tracked_persistent_probability
                    );
            }
        }

        std::cout
            << "scan "
            << scan_index + 1
            << "/"
            << total_scans
            << (
                scan_index <
                kWarmupScans
                    ? " [warmup]"
                    : " [dynamic]"
            )
            << " | object z: "
            << object_height
            << " m"
            << " | V3.2 t err: "
            << baseline_translation_error
            << " m"
            << " | OUR t err: "
            << stability_translation_error
            << " m"
            << " | V3.2 r err: "
            << baseline_rotation_error
            << " deg"
            << " | OUR r err: "
            << stability_rotation_error
            << " deg"
            << " | info w: "
            << stability_result
                   .lidar_linearization
                   .mean_stability_weight
            << " | fusion w: "
            << stability_result
                   .mean_map_fusion_weight
            << " | tracked Pdyn: "
            << tracked_dynamic_probability
            << " | tracked Ppersist: "
            << tracked_persistent_probability
            << " | tracked updates: "
            << tracked_updates
            << '\n';
    }

    const double baseline_bias_error =
        std::abs(
            baseline
                .state()
                .gyro_bias
                .z() -
            kGyroBias
        );

    const double stability_bias_error =
        std::abs(
            stability
                .state()
                .gyro_bias
                .z() -
            kGyroBias
        );

    const auto final_tracked_surfel =
        stability
            .map()
            .findSurfel(
                tracked_dynamic_key
            );

    double final_dynamic_probability =
        0.0;

    double final_persistent_probability =
        0.0;

    double final_tracked_mean_z =
        0.0;

    std::size_t final_raw_observations =
        0;

    double final_effective_observations =
        0.0;

    if (final_tracked_surfel.has_value()) {
        final_dynamic_probability =
            final_tracked_surfel
                ->stability
                .dynamic;

        final_persistent_probability =
            final_tracked_surfel
                ->stability
                .persistent;

        final_tracked_mean_z =
            final_tracked_surfel
                ->mean
                .z();

        final_raw_observations =
            final_tracked_surfel
                ->observations;

        final_effective_observations =
            final_tracked_surfel
                ->effective_observations;
    }

    std::cout
        << "\n--- Moving-platform A/B summary ---\n";

    std::cout
        << "V3.2 mean translation error: "
        << baseline_metrics.meanTranslation()
        << " m\n";

    std::cout
        << "OUR mean translation error: "
        << stability_metrics.meanTranslation()
        << " m\n";

    std::cout
        << "V3.2 RMS translation error: "
        << baseline_metrics.rmsTranslation()
        << " m\n";

    std::cout
        << "OUR RMS translation error: "
        << stability_metrics.rmsTranslation()
        << " m\n";

    std::cout
        << "V3.2 max translation error: "
        << baseline_metrics.max_translation_error
        << " m\n";

    std::cout
        << "OUR max translation error: "
        << stability_metrics.max_translation_error
        << " m\n";

    std::cout
        << "V3.2 mean rotation error: "
        << baseline_metrics.meanRotation()
        << " deg\n";

    std::cout
        << "OUR mean rotation error: "
        << stability_metrics.meanRotation()
        << " deg\n";

    std::cout
        << "V3.2 max rotation error: "
        << baseline_metrics.max_rotation_error
        << " deg\n";

    std::cout
        << "OUR max rotation error: "
        << stability_metrics.max_rotation_error
        << " deg\n";

    std::cout
        << "V3.2 gyro bias error: "
        << baseline_bias_error
        << " rad/s\n";

    std::cout
        << "OUR gyro bias error: "
        << stability_bias_error
        << " rad/s\n";

    if (
        baseline_metrics.meanTranslation() >
        1e-12
    ) {
        std::cout
            << "translation mean ratio OUR/V3.2: "
            << stability_metrics.meanTranslation() /
                baseline_metrics.meanTranslation()
            << '\n';
    }

    if (
        baseline_metrics.meanRotation() >
        1e-12
    ) {
        std::cout
            << "rotation mean ratio OUR/V3.2: "
            << stability_metrics.meanRotation() /
                baseline_metrics.meanRotation()
            << '\n';
    }

    std::cout
        << "tracked max dynamic probability: "
        << maximum_dynamic_probability
        << '\n';

    std::cout
        << "tracked min persistent probability: "
        << minimum_persistent_probability
        << '\n';

    std::cout
        << "tracked final dynamic probability: "
        << final_dynamic_probability
        << '\n';

    std::cout
        << "tracked final persistent probability: "
        << final_persistent_probability
        << '\n';

    std::cout
        << "tracked final surfel mean Z: "
        << final_tracked_mean_z
        << " m\n";

    std::cout
        << "tracked raw observations: "
        << final_raw_observations
        << '\n';

    std::cout
        << "tracked effective observations: "
        << final_effective_observations
        << '\n';

    std::cout
        << "minimum mean information weight: "
        << minimum_information_weight
        << '\n';

    std::cout
        << "minimum mean fusion weight: "
        << minimum_fusion_weight
        << '\n';

    if (exporting) exportResults(argv[2], environment, samples, baseline.map(), stability.map());

    std::cout
        << "\nBENCHMARK COMPLETED\n";

    /*
     * Deliberately no quality assertion yet.
     *
     * First observe the full estimator behaviour.
     */
    return EXIT_SUCCESS;
} catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
}
