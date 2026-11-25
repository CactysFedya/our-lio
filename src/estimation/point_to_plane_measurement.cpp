#include "our_lio/common/scan_profile.hpp"
#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace our_lio {

namespace {

Mat3 skew(
    const Vec3& value
) {
    Mat3 result;

    result <<
         0.0,       -value.z(),  value.y(),
         value.z(),  0.0,       -value.x(),
        -value.y(),  value.x(),  0.0;

    return result;
}

double huberWeight(
    const double residual,
    const double delta
) {
    const double absolute =
        std::abs(residual);

    if (
        absolute <= delta ||
        absolute < 1e-12
    ) {
        return 1.0;
    }

    return
        delta /
        absolute;
}

double effectiveVariance(
    const Surfel& surfel,
    const PointToPlaneMeasurementOptions& options
) {
    const double sensor_variance =
        options.measurement_std *
        options.measurement_std;

    double map_normal_variance =
        0.0;

    if (
        options.map_covariance_scale > 0.0 &&
        surfel.observations > 0
    ) {
        map_normal_variance =
            surfel.normal.dot(
                surfel.covariance *
                surfel.normal
            );

        map_normal_variance =
            std::max(
                0.0,
                map_normal_variance
            );

        const double effective_observations =
            surfel.effective_observations >
                    0.0
                ? surfel.effective_observations
                : static_cast<double>(
                    surfel.observations
                );

        map_normal_variance /=
            effective_observations;
    }

    double variance =
        sensor_variance +
        options.map_covariance_scale *
            map_normal_variance;

    return std::clamp(
        variance,
        options.min_variance,
        options.max_variance
    );
}

double geometryVariance(const Surfel& surfel, const Vec3& displacement, double sensor_variance) {
    const double lambda0 = std::max(0.0, surfel.normal.dot(surfel.covariance * surfel.normal));
    const double lambda2 = (surfel.covariance.trace() - 2.0 * lambda0) / (1.0 + surfel.planarity);
    const double gap = surfel.planarity * lambda2;
    const double numerical_floor = 32.0 * Eigen::NumTraits<double>::epsilon() *
        std::max(surfel.mean.squaredNorm(), std::abs(surfel.covariance.trace()));
    if (!(gap > numerical_floor) || !(surfel.effective_observations > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const Vec3 tangent = displacement - surfel.normal * surfel.normal.dot(displacement);
    // Верхняя оценка угловой дисперсии в iid-модели PCA.
    return tangent.squaredNorm() * (std::max(lambda0, sensor_variance) * lambda2) /
        (surfel.effective_observations * gap * gap);
}

double stabilityWeight(
    const Surfel& surfel,
    const PointToPlaneMeasurementOptions& options
) {
    if (
        !options.use_stability_weighting ||
        surfel.stability_updates <
            options.stability_warmup_updates
    ) {
        return 1.0;
    }

    const double transient_scale =
        std::clamp(
            options.transient_information_scale,
            0.0,
            1.0
        );

    const double dynamic_scale =
        std::clamp(
            options.dynamic_information_scale,
            0.0,
            1.0
        );

    const double minimum_weight =
        std::clamp(
            options.minimum_stability_weight,
            0.0,
            1.0
        );

    const double weight =
        surfel.stability.persistent +
        transient_scale *
            surfel.stability.transient +
        dynamic_scale *
            surfel.stability.dynamic;

    return std::clamp(
        weight,
        minimum_weight,
        1.0
    );
}

}  // namespace

PointToPlaneLinearization
PointToPlaneMeasurement::linearize(
    const PointCloud& scan,
    const VoxelMap& map,
    const Pose& pose,
    const PointToPlaneMeasurementOptions& options
) {
    PointToPlaneLinearization result;

    const double sensor_variance =
        options.measurement_std *
        options.measurement_std;

    if (sensor_variance <= 0.0) {
        return result;
    }

    double residual_sum = 0.0;

    double std_sum = 0.0;

    double stability_weight_sum = 0.0;

    for (const auto& point : scan) {
        const Vec3 rotated =
            pose.rotation *
            point.position;

        const Vec3 point_world =
            rotated +
            pose.translation;

        ScanTimer lookup_timer(ScanPhase::registration_lookup);
        const auto match =
            map.findBestSurfelMatch(
                point_world,
                options.max_plane_distance,
                options.association
            );

        lookup_timer.stop();
        recordAssociation(0, match);
        if (!match.has_value()) {
            continue;
        }

        const Surfel& surfel =
            match->surfel;

        const Vec3& normal =
            surfel.normal;

        const double residual =
            normal.dot(
                point_world -
                surfel.mean
            );

        Eigen::Matrix<double, 1, 15>
            jacobian =
                Eigen::Matrix<double, 1, 15>::Zero();

        jacobian.block<1, 3>(
            0,
            0
        ) =
            -normal.transpose() *
            pose.rotation *
            skew(
                point.position
            );

        jacobian.block<1, 3>(
            0,
            3
        ) =
            normal.transpose();

        const double effective_variance =
            effectiveVariance(
                surfel,
                options
            );

        const double geometry_variance = options.use_soft_plane_geometry
            ? geometryVariance(surfel, point_world - surfel.mean, sensor_variance) : 0.0;
        if (!std::isfinite(geometry_variance)) continue;
        const double total_variance = effective_variance + geometry_variance;
        const double effective_std = std::sqrt(total_variance);

        const double robust_weight =
            huberWeight(
                residual,
                options.huber_delta
            );

        /*
         * Stability prior comes from map state
         * BEFORE this scan is processed.
         */
        const double stability_weight =
            stabilityWeight(
                surfel,
                options
            );

        const double information_weight =
            robust_weight *
            stability_weight /
            total_variance;

        result.normal_matrix.noalias() +=
            information_weight *
            jacobian.transpose() *
            jacobian;

        result.gradient.noalias() +=
            information_weight *
            jacobian.transpose() *
            residual;

        if (active_scan_profile) {
            active_scan_profile->prefit_signed_sum_m += residual;
            if (active_scan_profile->paired_diagnostics) {
                active_scan_profile->fixed_pairs.push_back(
                    {point.position, surfel.mean, normal, residual,
                     static_cast<std::size_t>(&point - scan.data()),
                     {match->key.x, match->key.y, match->key.z}});
                active_scan_profile->fixed_prefit_abs_sum_m+=std::abs(residual);
            }
        }
        residual_sum +=
            std::abs(
                residual
            );

        std_sum +=
            effective_std;

        stability_weight_sum +=
            stability_weight;

        ++result.correspondences;
    }

    if (result.correspondences == 0) {
        return result;
    }

    const double correspondence_count =
        static_cast<double>(
            result.correspondences
        );

    result.mean_absolute_residual =
        residual_sum /
        correspondence_count;

    result.mean_effective_std =
        std_sum /
        correspondence_count;

    result.mean_stability_weight =
        stability_weight_sum /
        correspondence_count;

    result.pose_information =
        result.normal_matrix.block<6, 6>(
            0,
            0
        );

    Eigen::SelfAdjointEigenSolver<Mat6>
        eigen_solver(
            result.pose_information
        );

    if (
        eigen_solver.info() !=
        Eigen::Success
    ) {
        result.degenerate = true;

        return result;
    }

    result.pose_information_eigenvalues =
        eigen_solver.eigenvalues();

    const Mat6 pose_information_eigenvectors =
        eigen_solver.eigenvectors();

    const double maximum_eigenvalue =
        std::max(
            0.0,
            result
                .pose_information_eigenvalues
                .maxCoeff()
        );

    if (maximum_eigenvalue <= 0.0) {
        result.degenerate = true;

        return result;
    }

    const double threshold =
        maximum_eigenvalue *
        options.degeneracy_relative_threshold;

    for (
        Eigen::Index i = 0;
        i <
        result.pose_information_eigenvalues.size();
        ++i
    ) {
        if (
            result.pose_information_eigenvalues(i) >
            threshold
        ) {
            ++result.observable_directions;

            const Eigen::Matrix<double, 6, 1>
                direction =
                    pose_information_eigenvectors.col(i);

            result
                .pose_observability_projector
                .noalias() +=
                    direction *
                    direction.transpose();
        }
    }

    const double minimum_eigenvalue =
        std::max(
            0.0,
            result
                .pose_information_eigenvalues
                .minCoeff()
        );

    result.information_condition_ratio =
        minimum_eigenvalue /
        maximum_eigenvalue;

    result.degenerate =
        result.observable_directions <
        6;

    if (
        options.project_degenerate_directions &&
        result.degenerate
    ) {
        const Mat6 pose_normal =
            result.normal_matrix.block<6, 6>(
                0,
                0
            );

        const Eigen::Matrix<double, 6, 1>
            pose_gradient =
                result.gradient.head<6>();

        result.normal_matrix.block<6, 6>(
            0,
            0
        ) =
            result.pose_observability_projector *
            pose_normal *
            result.pose_observability_projector;

        result.gradient.head<6>() =
            result.pose_observability_projector *
            pose_gradient;
    }

    return result;
}

IteratedModel PointToPlaneMeasurement::makeIteratedModel(
    const PointCloud& scan, const VoxelMap& map, const Pose& match_pose,
    const Pose& prior_pose, const PointToPlaneMeasurementOptions& options
) {
    struct Factor {
        Vec3 local, center, normal;
        double precision;
        std::size_t index;
        VoxelKey key;
    };
    IteratedModel model;
    auto factors = std::make_shared<std::vector<Factor>>();
    factors->reserve(scan.size());
    model.indices.reserve(scan.size());
    const double sensor_variance = options.measurement_std * options.measurement_std;
    const double huber_delta = options.huber_delta;
    const auto loss = [huber_delta](double residual) {
        const double a = std::abs(residual);
        return a <= huber_delta ? .5 * a*a : huber_delta * (a-.5*huber_delta);
    };
    // Одинаковый штраф за каждую потерянную точку во всех наборах соответствий.
    const double missing_cost = loss(options.max_plane_distance) / sensor_variance;
    for (std::size_t i = 0; i < scan.size(); ++i) {
        const auto& local = scan[i].position;
        const auto world = match_pose.transform(local);
        const auto match = map.findBestSurfelMatch(world, options.max_plane_distance, options.association);
        if (!match) continue;
        const auto& s = match->surfel;
        const double geometric = options.use_soft_plane_geometry
            ? geometryVariance(s, prior_pose.transform(local) - s.mean, sensor_variance) : 0.;
        const double precision = stabilityWeight(s, options) / (effectiveVariance(s, options) + geometric);
        if (!(precision > 0.) || !std::isfinite(precision)) continue;
        model.indices.push_back(i);
        factors->push_back({local, s.mean, s.normal, precision, i, match->key});
    }
    const double penalty = (scan.size()-factors->size()) * missing_cost;
    model.evaluate = [factors, loss, huber_delta, penalty](const Pose& pose) {
        IteratedSystem result;
        result.cost = penalty;
        Mat6 h = Mat6::Zero();
        Vec6 b = Vec6::Zero();
        for (const auto& f : *factors) {
            const double residual = f.normal.dot(pose.transform(f.local) - f.center);
            const double weight = f.precision*huberWeight(residual, huber_delta);
            Vec6 jacobian;
            jacobian.head<3>() = f.local.cross(pose.rotation.transpose()*f.normal);
            jacobian.tail<3>() = f.normal;
            h.noalias() += weight * jacobian * jacobian.transpose();
            b += weight * residual * jacobian;
            result.cost += f.precision*loss(residual);
        }
        result.information.topLeftCorner<6,6>() = h;
        result.gradient.head<6>() = b;
        return result;
    };
    model.record = [factors](const Pose& prior) {
        if (!active_scan_profile || !active_scan_profile->paired_diagnostics) return;
        for (const auto& factor : *factors) {
            const double residual = factor.normal.dot(prior.transform(factor.local) - factor.center);
            active_scan_profile->fixed_prefit_abs_sum_m += std::abs(residual);
            active_scan_profile->fixed_pairs.push_back({factor.local,factor.center,factor.normal,
                residual, factor.index, {factor.key.x, factor.key.y, factor.key.z}});
        }
    };
    return model;
}

SurfelEvidenceAccumulator
PointToPlaneMeasurement::collectStabilityEvidence(
    const PointCloud& scan,
    const VoxelMap& map,
    const Pose& corrected_pose,
    const PointToPlaneMeasurementOptions& options
) {
    SurfelEvidenceAccumulator evidence;

    const double sensor_variance =
        options.measurement_std *
        options.measurement_std;

    if (sensor_variance <= 0.0) {
        return evidence;
    }

    for (const auto& point : scan) {
        const Vec3 point_world =
            corrected_pose.rotation *
            point.position +
            corrected_pose.translation;

        ScanTimer lookup_timer(ScanPhase::evidence_lookup);
        const auto match =
            map.findBestSurfelMatch(
                point_world,
                options.max_plane_distance,
                options.temporal_association
            );

        lookup_timer.stop();
        recordAssociation(1, match);
        if (!match.has_value()) {
            continue;
        }

        const Surfel& surfel =
            match->surfel;

        const double residual =
            surfel.normal.dot(
                point_world -
                surfel.mean
            );

        const double variance =
            effectiveVariance(
                surfel,
                options
            );

        const double effective_std =
            std::sqrt(
                variance
            );

        /*
         * No Huber weight and no stability weight here.
         *
         * This is raw post-fit geometric evidence for
         * the temporal model.
         */
        if (active_scan_profile) {
            active_scan_profile->postfit_signed_sum_m += residual;
            active_scan_profile->postfit_abs_sum_m += std::abs(residual);
        }
        evidence.add(
            match->key,
            residual,
            effective_std
        );
    }

    return evidence;
}

}  // namespace our_lio
