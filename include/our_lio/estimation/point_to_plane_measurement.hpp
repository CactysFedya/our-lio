#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/estimation/error_state_filter.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <Eigen/Core>

#include <cstddef>

namespace our_lio {

enum class CorrelationMode { iid, block, effective_count, group_mean };

enum class ObservabilityMode { legacy, scaled_report, scaled_project };

struct PointToPlaneMeasurementOptions {
    ObservabilityMode observability = ObservabilityMode::legacy;
    CorrelationMode correlation = CorrelationMode::iid;
    double max_plane_distance = 0.50;

    double huber_delta = 0.10;

    double measurement_std = 0.02;

    double map_covariance_scale = 0.0;

    // Независимая экспериментальная поправка дисперсии от ошибки нормали.
    bool use_soft_plane_geometry = false;
    bool gate_tangent_support = false;
    bool rank_normalized_innovation = false;
    bool reject_ambiguous_planes = false;

    bool use_polar_noise = false;
    bool use_plane_center_covariance = false;
    bool use_plane_normal_covariance = false;
    double lidar_angle_std_rad = .001;
    double map_point_std_m = .02;

    double min_variance = 1e-8;

    double max_variance = 1.0;

    double degeneracy_relative_threshold = 1e-5;

    bool project_degenerate_directions = false;

    /*
     * ------------------------------------------------
     * Temporal stability prior
     * ------------------------------------------------
     *
     * Disabled by default so V3/V3.1/V3.2 numerical
     * baselines remain unchanged.
     */
    bool use_stability_weighting = false;

    /*
     * New surfels start with an uninformative
     * 1/3,1/3,1/3 distribution.
     *
     * During warm-up they therefore receive neutral
     * information weight = 1.
     */
    std::size_t stability_warmup_updates = 3;

    /*
     * Relative information carried by each latent
     * state.
     *
     * Persistent = 1 implicitly.
     */
    double transient_information_scale = 0.35;

    double dynamic_information_scale = 0.02;

    double minimum_stability_weight = 0.02;

    /*
     * Geometry association used by the LiDAR
     * registration measurement.
     *
     * Disabled by default to preserve the frozen
     * V3.2 matcher.
     */
    SurfelAssociationOptions association;

    /*
     * Independent association used only for
     * post-fit temporal evidence identity.
     *
     * This may favor spatial continuity more strongly
     * than the geometry matcher because it does NOT
     * participate in the ESKF pose correction.
     */
    SurfelAssociationOptions temporal_association;
};

struct PointToPlaneLinearization {
    Mat15 normal_matrix =
        Mat15::Zero();

    Vec15 gradient =
        Vec15::Zero();

    std::size_t correspondences = 0;

    double mean_absolute_residual = 0.0;

    double mean_effective_std = 0.0;

    /*
     * Diagnostic only.
     *
     * 1.0 means stability had no attenuation.
     */
    double mean_stability_weight = 0.0;

    Mat6 pose_information =
        Mat6::Zero();

    Eigen::Matrix<double, 6, 1>
        pose_information_eigenvalues =
            Eigen::Matrix<double, 6, 1>::Zero();

    Mat6 pose_observability_projector =
        Mat6::Zero();

    std::size_t observable_directions = 0;

    double information_condition_ratio = 0.0;

    bool degenerate = true;
    double characteristic_lever_m = 1.;
    Vec6 prior_whitened_information = Vec6::Zero();
};

class PointToPlaneMeasurement {
public:
    [[nodiscard]]
    static PointToPlaneLinearization linearize(
        const PointCloud& scan,
        const VoxelMap& map,
        const Pose& pose,
        const PointToPlaneMeasurementOptions& options = {},
        const Mat6* prior_pose_covariance = nullptr
    );

    // Фиксированные пары и дисперсии в рамках одного локального решения MAP.
    [[nodiscard]] static IteratedModel makeIteratedModel(
        const PointCloud& scan, const VoxelMap& map, const Pose& match_pose,
        const Pose& prior_pose, const PointToPlaneMeasurementOptions& options,
        const Mat6* prior_pose_covariance = nullptr);

    /*
     * Collect post-fit evidence only.
     *
     * This function never modifies the map and never
     * changes the ESKF state.
     */
    [[nodiscard]]
    static SurfelEvidenceAccumulator
    collectStabilityEvidence(
        const PointCloud& scan,
        const VoxelMap& map,
        const Pose& corrected_pose,
        const PointToPlaneMeasurementOptions& options = {}
    );
};

}  // namespace our_lio
