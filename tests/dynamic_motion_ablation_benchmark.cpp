#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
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

enum class AblationMode {
    V32 = 0,
    WeightingOnly,
    FusionOnly,
    WeightingFusionLegacyAssociation,
    FullSplitAssociation,
    SplitTemporalLegacyFusion,
    DualTimescaleFusion,
    HystereticDualTimescaleFusion,
    CandidateProbation,
    ZeroFloorHystereticFusion,
    IdentityConsistentFusion,
    DestinationTrustFusion,
    ZeroDynamicFusion,
    InnovationProtectedFusion,
    Count
};

constexpr std::size_t kVariantCount =
    static_cast<std::size_t>(
        AblationMode::Count
    );

constexpr std::array<
    const char*,
    kVariantCount
> kVariantNames {
    "A V3.2",
    "B weighting-only",
    "C fusion-only",
    "D weighting+fusion legacy-assoc",
    "E full split-assoc",
    "F split-temporal legacy-fusion",
    "G slow-only dual-timescale fusion",
    "H hysteretic dual-timescale fusion",
    "I hysteretic + candidate probation",
    "J hysteretic zero fusion floor",
    "K zero-floor identity-consistent fusion",
    "L zero-floor destination-trust fusion",
    "M destination-trust zero-dynamic fusion",
    "N innovation-protected fusion"
};

TightlyCoupledLioOptions
ablationOptions(
    const AblationMode mode
) {
    TightlyCoupledLioOptions options =
        baseOptions();

    /*
     * Start from frozen V3.2.
     */
    options.update_temporal_stability =
        false;

    options.lidar_measurement.use_stability_weighting =
        false;

    options.stability_map_update.enabled =
        false;

    options.use_stability_map_fusion =
        false;

    if (
        mode ==
        AblationMode::V32
    ) {
        return options;
    }

    /*
     * All experimental modes need temporal inference.
     */
    options.update_temporal_stability =
        true;

    const bool use_weighting =
        mode ==
            AblationMode::WeightingOnly ||
        mode ==
            AblationMode::WeightingFusionLegacyAssociation ||
        mode ==
            AblationMode::FullSplitAssociation ||
        mode ==
            AblationMode::SplitTemporalLegacyFusion ||
        mode ==
            AblationMode::DualTimescaleFusion ||
        mode ==
            AblationMode::HystereticDualTimescaleFusion ||
        mode ==
            AblationMode::CandidateProbation ||
        mode ==
            AblationMode::ZeroFloorHystereticFusion ||
        mode ==
            AblationMode::IdentityConsistentFusion ||
        mode ==
            AblationMode::DestinationTrustFusion ||
        mode ==
            AblationMode::ZeroDynamicFusion ||
        mode ==
            AblationMode::InnovationProtectedFusion;

    const bool use_fusion =
        mode ==
            AblationMode::FusionOnly ||
        mode ==
            AblationMode::WeightingFusionLegacyAssociation ||
        mode ==
            AblationMode::FullSplitAssociation ||
        mode ==
            AblationMode::SplitTemporalLegacyFusion ||
        mode ==
            AblationMode::DualTimescaleFusion ||
        mode ==
            AblationMode::HystereticDualTimescaleFusion ||
        mode ==
            AblationMode::CandidateProbation ||
        mode ==
            AblationMode::ZeroFloorHystereticFusion ||
        mode ==
            AblationMode::IdentityConsistentFusion ||
        mode ==
            AblationMode::DestinationTrustFusion ||
        mode ==
            AblationMode::ZeroDynamicFusion ||
        mode ==
            AblationMode::InnovationProtectedFusion;

    options.lidar_measurement.use_stability_weighting =
        use_weighting;

    options.lidar_measurement.stability_warmup_updates =
        3;

    options.lidar_measurement.transient_information_scale =
        0.35;

    options.lidar_measurement.dynamic_information_scale =
        0.02;

    options.lidar_measurement.minimum_stability_weight =
        0.02;

    options.use_stability_map_fusion =
        use_fusion;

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
     * B/C/E use the improved temporal identity
     * association.
     *
     * D deliberately keeps the historical association
     * everywhere. It measures what split association
     * itself contributes when weighting+fusion are
     * already enabled.
     */
    const bool split_temporal_association =
        mode ==
            AblationMode::WeightingOnly ||
        mode ==
            AblationMode::FusionOnly ||
        mode ==
            AblationMode::FullSplitAssociation ||
        mode ==
            AblationMode::SplitTemporalLegacyFusion ||
        mode ==
            AblationMode::DualTimescaleFusion ||
        mode ==
            AblationMode::HystereticDualTimescaleFusion ||
        mode ==
            AblationMode::CandidateProbation ||
        mode ==
            AblationMode::ZeroFloorHystereticFusion ||
        mode ==
            AblationMode::IdentityConsistentFusion ||
        mode ==
            AblationMode::DestinationTrustFusion ||
        mode ==
            AblationMode::ZeroDynamicFusion ||
        mode ==
            AblationMode::InnovationProtectedFusion;

    if (
        split_temporal_association
    ) {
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
    }

    /*
     * Geometry registration association is NEVER
     * changed here.
     *
     * It remains the frozen V3/V3.2 matcher.
     */

    const bool split_fusion_association =
        mode ==
            AblationMode::FusionOnly ||
        mode ==
            AblationMode::FullSplitAssociation ||
        mode ==
            AblationMode::DualTimescaleFusion ||
        mode ==
            AblationMode::HystereticDualTimescaleFusion ||
        mode ==
            AblationMode::CandidateProbation ||
        mode ==
            AblationMode::ZeroFloorHystereticFusion ||
        mode ==
            AblationMode::IdentityConsistentFusion ||
        mode ==
            AblationMode::DestinationTrustFusion ||
        mode ==
            AblationMode::ZeroDynamicFusion ||
        mode ==
            AblationMode::InnovationProtectedFusion;

    if (
        use_fusion &&
        split_fusion_association
    ) {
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
    }

    if (
        mode ==
        AblationMode::DualTimescaleFusion
    ) {
        options
            .stability_map_fusion
            .use_map_persistence_trust =
                true;
    }

    if (
        mode ==
        AblationMode::HystereticDualTimescaleFusion
    ) {
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;
    }

    if (
        mode ==
        AblationMode::CandidateProbation
    ) {
        /*
         * Same fast-attack / slow-release map policy
         * as H.
         */
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;

        /*
         * Only difference from H:
         *
         * unmatched geometry stays probationary until
         * three independent physical LiDAR scans
         * confirm the candidate voxel.
         */
        options
            .stability_map_fusion
            .enable_candidate_probation =
                true;

        options
            .stability_map_fusion
            .candidate
            .required_observation_scans =
                3;

        options
            .stability_map_fusion
            .candidate
            .max_missed_scans =
                1;
    }

    if (
        mode ==
        AblationMode::ZeroFloorHystereticFusion
    ) {
        /*
         * Same architecture as H.
         *
         * Only difference:
         * persistent-map fusion is allowed to reach
         * exactly zero when confidence reaches zero.
         */
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;

        options
            .stability_map_fusion
            .minimum_geometry_weight =
                0.0;
    }

    if (
        mode ==
        AblationMode::IdentityConsistentFusion
    ) {
        /*
         * K = J + identity-consistent geometry
         * destination.
         */
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;

        options
            .stability_map_fusion
            .minimum_geometry_weight =
                0.0;

        options
            .stability_map_fusion
            .fuse_to_matched_surfel_key =
                true;
    }

    if (
        mode ==
        AblationMode::DestinationTrustFusion
    ) {
        /*
         * L = J + destination trust protection.
         *
         * Geometry stays in point_key.
         *
         * A neighboring match may not lend its trust
         * to mutate a destination that has already
         * lost persistent-map confidence.
         */
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;

        options
            .stability_map_fusion
            .minimum_geometry_weight =
                0.0;

        options
            .stability_map_fusion
            .cap_with_destination_persistence_trust =
                true;
    }

    if (
        mode ==
        AblationMode::ZeroDynamicFusion
    ) {
        /*
         * M = L with exact rejection of geometry once
         * the temporal state is fully dynamic.
         *
         * Transient geometry remains softly weighted.
         */
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;

        options
            .stability_map_fusion
            .cap_with_destination_persistence_trust =
                true;

        options
            .stability_map_fusion
            .minimum_geometry_weight =
                0.0;

        options
            .stability_map_fusion
            .dynamic_geometry_scale =
                0.0;
    }

    if (
        mode ==
        AblationMode::InnovationProtectedFusion
    ) {
        /*
         * N = M + instantaneous normalized geometric
         * innovation protection.
         */
        options
            .stability_map_fusion
            .cap_with_map_persistence_trust =
                true;

        options
            .stability_map_fusion
            .cap_with_destination_persistence_trust =
                true;

        options
            .stability_map_fusion
            .minimum_geometry_weight =
                0.0;

        options
            .stability_map_fusion
            .dynamic_geometry_scale =
                0.0;

        options
            .stability_map_fusion
            .use_innovation_weight =
                true;

        /*
         * Match the current point-to-plane uncertainty
         * baseline.
         */
        options
            .stability_map_fusion
            .innovation_measurement_std =
                options
                    .lidar_measurement
                    .measurement_std;

        options
            .stability_map_fusion
            .innovation_map_covariance_scale =
                options
                    .lidar_measurement
                    .map_covariance_scale;

        options
            .stability_map_fusion
            .innovation_min_variance =
                options
                    .lidar_measurement
                    .min_variance;

        options
            .stability_map_fusion
            .innovation_max_variance =
                options
                    .lidar_measurement
                    .max_variance;

        options
            .stability_map_fusion
            .innovation_scale_sigma =
                1.5;
    }

    return options;
}

struct AblationDiagnostics {
    bool final_tracked_surfel_valid =
        false;

    int first_missing_dynamic_scan =
        -1;

    double maximum_dynamic_probability =
        0.0;

    double minimum_persistent_probability =
        1.0;

    double minimum_information_weight =
        1.0;

    double minimum_fusion_weight =
        1.0;

    double final_dynamic_probability =
        0.0;

    double final_persistent_probability =
        0.0;

    double final_map_z =
        0.0;

    double final_map_persistence_trust =
        1.0;

    double final_effective_observations =
        0.0;

    std::size_t final_raw_observations =
        0;

    std::vector<std::size_t>
        update_history;
};

}  // namespace

int main() {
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

    std::array<
        std::unique_ptr<TightlyCoupledLioOdometry>,
        kVariantCount
    > odometries;

    std::array<
        Metrics,
        kVariantCount
    > metrics;

    std::array<
        AblationDiagnostics,
        kVariantCount
    > diagnostics;

    std::array<
        VoxelKey,
        kVariantCount
    > tracked_keys {};

    for (
        std::size_t i = 0;
        i < kVariantCount;
        ++i
    ) {
        const auto mode =
            static_cast<AblationMode>(
                i
            );

        odometries[i] =
            std::make_unique<
                TightlyCoupledLioOdometry
            >(
                ablationOptions(
                    mode
                )
            );

        odometries[i]->initialize(
            reference,
            initial_state
        );

        const auto match =
            odometries[i]
                ->map()
                .findBestSurfelMatch(
                    Vec3(
                        0.0,
                        0.0,
                        0.0
                    ),
                    0.50
                );

        if (!match.has_value()) {
            std::cerr
                << "FAILED: initial tracked surfel "
                << "missing for "
                << kVariantNames[i]
                << '\n';

            return EXIT_FAILURE;
        }

        tracked_keys[i] =
            match->key;
    }

    std::cout
        << std::fixed
        << std::setprecision(9);

    std::cout
        << "OUR-LIO dynamic-motion ablation benchmark\n\n";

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

        /*
         * Generated ONCE and supplied identically to
         * every estimator.
         */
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

        const Pose truth =
            truthPose(
                end_ns
            );

        std::array<
            double,
            kVariantCount
        > translation_errors {};

        for (
            std::size_t i = 0;
            i < kVariantCount;
            ++i
        ) {
            const auto result =
                odometries[i]->process(
                    raw_scan,
                    imu,
                    end_ns
                );

            if (!result.success) {
                std::cerr
                    << "FAILED: "
                    << kVariantNames[i]
                    << " scan "
                    << scan_index + 1
                    << '\n';

                return EXIT_FAILURE;
            }

            const double translation_error =
                (
                    result
                        .corrected_pose
                        .translation -
                    truth.translation
                ).norm();

            const double rotation_error =
                rotationErrorDegrees(
                    result
                        .corrected_pose
                        .rotation,
                    truth.rotation
                );

            translation_errors[i] =
                translation_error;

            if (
                scan_index >=
                kWarmupScans
            ) {
                metrics[i].add(
                    translation_error,
                    rotation_error
                );

                diagnostics[i]
                    .minimum_information_weight =
                        std::min(
                            diagnostics[i]
                                .minimum_information_weight,
                            result
                                .lidar_linearization
                                .mean_stability_weight
                        );

                diagnostics[i]
                    .minimum_fusion_weight =
                        std::min(
                            diagnostics[i]
                                .minimum_fusion_weight,
                            result
                                .mean_map_fusion_weight
                        );

                /*
                 * Candidate lifecycle diagnostics.
                 *
                 * Print only variant I during the
                 * dynamic part of the sequence.
                 */
                if (
                    scan_index >=
                        kWarmupScans &&
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::CandidateProbation
                ) {
                    std::cout
                        << "  I candidate lifecycle"
                        << " | dynamic scan "
                        << scan_index -
                            kWarmupScans +
                            1
                        << " | matched="
                        << result
                            .map_fusion_matched_points
                        << " | unmatched="
                        << result
                            .map_fusion_unmatched_points
                        << " | candidate points="
                        << result
                            .map_fusion_candidate_points
                        << " | promoted="
                        << result
                            .map_fusion_promoted_candidates
                        << " | expired="
                        << result
                            .map_fusion_expired_candidates
                        << " | active candidates="
                        << result
                            .map_candidate_voxels
                        << '\n';
                }
            }

            const auto tracked =
                odometries[i]
                    ->map()
                    .findSurfel(
                        tracked_keys[i]
                    );

            if (
                scan_index >=
                    kWarmupScans &&
                !tracked.has_value() &&
                diagnostics[i]
                    .first_missing_dynamic_scan < 0
            ) {
                diagnostics[i]
                    .first_missing_dynamic_scan =
                        scan_index -
                        kWarmupScans +
                        1;
            }

            if (
                tracked.has_value() &&
                scan_index >=
                    kWarmupScans
            ) {
                diagnostics[i]
                    .maximum_dynamic_probability =
                        std::max(
                            diagnostics[i]
                                .maximum_dynamic_probability,
                            tracked
                                ->stability
                                .dynamic
                        );

                diagnostics[i]
                    .minimum_persistent_probability =
                        std::min(
                            diagnostics[i]
                                .minimum_persistent_probability,
                            tracked
                                ->stability
                                .persistent
                        );

                diagnostics[i]
                    .update_history
                    .push_back(
                        tracked
                            ->stability_updates
                    );

                if (
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::
                            HystereticDualTimescaleFusion ||
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::
                            ZeroFloorHystereticFusion ||
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::
                            IdentityConsistentFusion ||
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::
                            DestinationTrustFusion ||
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::
                            ZeroDynamicFusion ||
                    static_cast<AblationMode>(
                        i
                    ) ==
                        AblationMode::
                            InnovationProtectedFusion
                ) {
                    std::cout
                        << "  "
                        << static_cast<char>(
                            'A' +
                            static_cast<int>(i)
                        )
                        << " tracked state"
                        << " | dynamic scan "
                        << scan_index -
                            kWarmupScans +
                            1
                        << " | Pp="
                        << tracked
                            ->stability
                            .persistent
                        << " | Pt="
                        << tracked
                            ->stability
                            .transient
                        << " | Pd="
                        << tracked
                            ->stability
                            .dynamic
                        << " | G="
                        << tracked
                            ->map_persistence_trust
                        << " | map z="
                        << tracked
                            ->mean
                            .z()
                        << " | raw obs="
                        << tracked
                            ->observations
                        << " | effective obs="
                        << tracked
                            ->effective_observations
                        << '\n';
                }
            }
        }

        if (
            scan_index >=
            kWarmupScans
        ) {
            std::cout
                << "dynamic "
                << scan_index -
                    kWarmupScans +
                    1
                << "/"
                << kDynamicScans
                << " | object z: "
                << dynamicHeight(
                    end_ns
                )
                << " m";

            for (
                std::size_t i = 0;
                i < kVariantCount;
                ++i
            ) {
                std::cout
                    << " | "
                    << static_cast<char>(
                        'A' +
                        static_cast<int>(i)
                    )
                    << ": "
                    << translation_errors[i]
                    << " m";
            }

            std::cout
                << '\n';
        }
    }

    /*
     * Final tracked-map diagnostics.
     */
    for (
        std::size_t i = 0;
        i < kVariantCount;
        ++i
    ) {
        const auto tracked =
            odometries[i]
                ->map()
                .findSurfel(
                    tracked_keys[i]
                );

        if (!tracked.has_value()) {
            continue;
        }

        diagnostics[i]
            .final_tracked_surfel_valid =
                true;

        diagnostics[i]
            .final_dynamic_probability =
                tracked
                    ->stability
                    .dynamic;

        diagnostics[i]
            .final_persistent_probability =
                tracked
                    ->stability
                    .persistent;

        diagnostics[i]
            .final_map_z =
                tracked
                    ->mean
                    .z();

        diagnostics[i]
            .final_map_persistence_trust =
                tracked
                    ->map_persistence_trust;

        diagnostics[i]
            .final_raw_observations =
                tracked
                    ->observations;

        diagnostics[i]
            .final_effective_observations =
                tracked
                    ->effective_observations;
    }

    const double baseline_mean_translation =
        metrics[0]
            .meanTranslation();

    const double baseline_mean_rotation =
        metrics[0]
            .meanRotation();

    std::cout
        << "\n--- ABLATION SUMMARY ---\n\n";

    for (
        std::size_t i = 0;
        i < kVariantCount;
        ++i
    ) {
        const double bias_error =
            std::abs(
                odometries[i]
                    ->state()
                    .gyro_bias
                    .z() -
                kGyroBias
            );

        std::cout
            << kVariantNames[i]
            << '\n';

        std::cout
            << "  mean translation: "
            << metrics[i]
                   .meanTranslation()
            << " m\n";

        std::cout
            << "  RMS translation:  "
            << metrics[i]
                   .rmsTranslation()
            << " m\n";

        std::cout
            << "  max translation:  "
            << metrics[i]
                   .max_translation_error
            << " m\n";

        std::cout
            << "  mean rotation:    "
            << metrics[i]
                   .meanRotation()
            << " deg\n";

        std::cout
            << "  max rotation:     "
            << metrics[i]
                   .max_rotation_error
            << " deg\n";

        std::cout
            << "  gyro bias error:  "
            << bias_error
            << " rad/s\n";

        if (
            baseline_mean_translation >
            1e-12
        ) {
            std::cout
                << "  translation ratio vs A: "
                << metrics[i]
                       .meanTranslation() /
                    baseline_mean_translation
                << '\n';
        }

        if (
            baseline_mean_rotation >
            1e-12
        ) {
            std::cout
                << "  rotation ratio vs A:    "
                << metrics[i]
                       .meanRotation() /
                    baseline_mean_rotation
                << '\n';
        }

        if (
            i !=
            static_cast<std::size_t>(
                AblationMode::V32
            )
        ) {
            std::cout
                << "  final surfel valid: "
                << std::boolalpha
                << diagnostics[i]
                       .final_tracked_surfel_valid
                << '\n';

            std::cout
                << "  first missing dynamic scan: "
                << diagnostics[i]
                       .first_missing_dynamic_scan
                << '\n';

            std::cout
                << "  max Pdynamic:     "
                << diagnostics[i]
                       .maximum_dynamic_probability
                << '\n';

            std::cout
                << "  min Ppersistent:  "
                << diagnostics[i]
                       .minimum_persistent_probability
                << '\n';

            std::cout
                << "  final Pdynamic:   "
                << diagnostics[i]
                       .final_dynamic_probability
                << '\n';

            std::cout
                << "  final map persistence trust: "
                << diagnostics[i]
                       .final_map_persistence_trust
                << '\n';

            std::cout
                << "  final map Z:      "
                << diagnostics[i]
                       .final_map_z
                << " m\n";

            std::cout
                << "  raw observations: "
                << diagnostics[i]
                       .final_raw_observations
                << '\n';

            std::cout
                << "  effective obs:    "
                << diagnostics[i]
                       .final_effective_observations
                << '\n';

            std::cout
                << "  min info weight:  "
                << diagnostics[i]
                       .minimum_information_weight
                << '\n';

            std::cout
                << "  min fusion weight:"
                << ' '
                << diagnostics[i]
                       .minimum_fusion_weight
                << '\n';

            std::cout
                << "  updates:          ";

            for (
                const auto updates :
                diagnostics[i]
                    .update_history
            ) {
                std::cout
                    << updates
                    << ' ';
            }

            std::cout
                << '\n';
        }

        std::cout
            << '\n';
    }

    std::cout
        << "BENCHMARK COMPLETED\n";

    return EXIT_SUCCESS;
}
