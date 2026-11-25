#include "our_lio/common/scan_profile.hpp"
#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>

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

struct PlaneParameterCovariance {
    double center_normal = 0.;
    Mat3 direction = Mat3::Zero();
    bool valid = true;
};

class MeasurementCovariance {
public:
    explicit MeasurementCovariance(const PointToPlaneMeasurementOptions& options)
        : options_(options), sensor_(options.measurement_std * options.measurement_std) {}

    double variance(const SurfelMatch& match, const Vec3& local, const Pose& pose) {
        const auto& surfel = match.surfel;
        const Vec3 displacement = pose.transform(local) - surfel.mean;
        double r = effectiveVariance(surfel, options_);
        if (options_.use_polar_noise && local.squaredNorm() > 1e-16) {
            const auto ray = local.normalized();
            const auto local_normal = pose.rotation.transpose() * surfel.normal;
            const double cosine2 = std::clamp(std::pow(ray.dot(local_normal),2), 0., 1.);
            const double tangential = local.squaredNorm() *
                options_.lidar_angle_std_rad * options_.lidar_angle_std_rad;
            r += sensor_ * (cosine2-1.) + tangential * (1.-cosine2);
        }
        if (options_.use_plane_center_covariance || options_.use_plane_normal_covariance) {
            auto [entry, inserted] = planes_.try_emplace(match.key);
            if (inserted) entry->second = fitCovariance(surfel);
            const auto& p = entry->second;
            if (!p.valid) return std::numeric_limits<double>::infinity();
            r += displacement.dot(p.direction * displacement);
            if (options_.correlation == CorrelationMode::iid) r += p.center_normal;
        }
        if (options_.use_soft_plane_geometry)
            r += geometryVariance(surfel, displacement, sensor_);
        return std::max(r, options_.min_variance);
    }

private:
    PlaneParameterCovariance fitCovariance(const Surfel& surfel) const {
        PlaneParameterCovariance result;
        const double n = std::min(double(surfel.observations), surfel.effective_observations);
        if (!(n > 1.)) {
            result.valid = false;
            return result;
        }
        const double center_variance = options_.map_point_std_m * options_.map_point_std_m / n;
        if (options_.use_plane_center_covariance) result.center_normal = center_variance;
        if (!options_.use_plane_normal_covariance) return result;

        const Eigen::SelfAdjointEigenSolver<Mat3> eig(surfel.covariance);
        if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
            result.valid = false;
            return result;
        }
        const auto l = eig.eigenvalues().cwiseMax(0.);
        const double floor = 32.*Eigen::NumTraits<double>::epsilon() *
            std::max(surfel.mean.squaredNorm(), l[2]);
        for (int j = 1; j < 3; ++j) {
            const double gap = l[j]-l[0];
            if (!(gap > floor)) {
                result.valid = false;
                return result;
            }
            const auto direction = eig.eigenvectors().col(j);
            result.direction.noalias() += center_variance*l[j]/(gap*gap) *
                direction*direction.transpose();
        }
        return result;
    }

    const PointToPlaneMeasurementOptions& options_;
    double sensor_;
    std::unordered_map<VoxelKey, PlaneParameterCovariance, VoxelKeyHash> planes_;
};

struct SurfaceBlock {
    Vec6 weighted_jacobian = Vec6::Zero();
    double weighted_residual = 0.;
    double weight = 0.;
    double common_variance = 0.;
    Mat6 iid_information = Mat6::Zero();
    Vec6 iid_gradient = Vec6::Zero();
};

bool experimentalAssociation(const PointToPlaneMeasurementOptions& options) {
    return options.gate_tangent_support || options.rank_normalized_innovation ||
           options.reject_ambiguous_planes;
}

std::optional<SurfelMatch> associateGeometry(
    const Vec3& local, const Vec3& world, const Mat3& rotation, const VoxelMap& map,
    const PointToPlaneMeasurementOptions& options, const Mat6* prior,
    MeasurementCovariance& covariance
) {
    if ((options.rank_normalized_innovation || options.reject_ambiguous_planes) && !prior) {
        throw std::invalid_argument("Innovation association requires a prior covariance");
    }
    const auto candidates = map.surfelCandidates(world);
    std::array<double, 27> nll;
    nll.fill(std::numeric_limits<double>::infinity());
    double best_score = std::numeric_limits<double>::infinity();
    std::size_t best = candidates.size;
    const double variance = options.measurement_std * options.measurement_std;
    for (std::size_t i = 0; i < candidates.size; ++i) {
        const auto& [key, surface] = candidates.entries[i];
        const Vec3 delta = world - surface->mean;
        const double residual = surface->normal.dot(delta);
        if (std::abs(residual) > options.max_plane_distance) continue;
        if (options.gate_tangent_support) {
            const double edge = map.voxelSize();
            const Vec3 low = edge * Vec3(key.x, key.y, key.z);
            const Vec3 projected = world - residual * surface->normal;
            const Vec3 outside = (low - projected).cwiseMax(
                projected - (low + Vec3::Constant(edge))).cwiseMax(0.);
            // 99% для трёх независимых компонент ошибки датчика.
            if (outside.squaredNorm() > 11.3448667301 * variance) continue;
        }
        if (options.rank_normalized_innovation || options.reject_ambiguous_planes) {
            Vec6 jacobian;
            jacobian.head<3>() = local.cross(rotation.transpose()*surface->normal);
            jacobian.tail<3>() = surface->normal;
            const bool fitted = options.use_polar_noise || options.use_plane_normal_covariance ||
                                options.use_plane_center_covariance || options.use_soft_plane_geometry;
            const double r = fitted ? covariance.variance({key,*surface}, local, {rotation,world-rotation*local})
                : effectiveVariance(*surface, options) + geometryVariance(*surface, delta, variance);
            const double innovation = jacobian.dot(*prior * jacobian) + r;
            if (!(innovation > 0.0) || !std::isfinite(innovation)) continue;
            const double nis = residual * residual / innovation;
            if (options.rank_normalized_innovation && nis > 6.63489660102) continue;
            nll[i] = nis + std::log(innovation / variance);
        }
        const double score = options.rank_normalized_innovation
            ? nll[i] : std::abs(residual) + 0.05 * delta.norm();
        if (score < best_score) {
            best = i;
            best_score = score;
        }
    }
    if (best == candidates.size) return std::nullopt;
    const auto& [key, surface] = candidates.entries[best];
    if (options.reject_ambiguous_planes) {
        for (std::size_t i = 0; i < candidates.size; ++i) {
            if (i == best || nll[i] - nll[best] >= 2.*std::log(3.)) continue;
            const auto* other = candidates.entries[i].second;
            const Vec3 dc = surface->mean - other->mean;
            const double cos_angle = std::abs(surface->normal.dot(other->normal));
            const double offset = std::max(std::abs(other->normal.dot(dc)),
                                           std::abs(surface->normal.dot(dc)));
            // Соседние куски одной плоскости не считают конкурирующими гипотезами.
            if (cos_angle < .984807753 || offset > 2.*options.measurement_std) return std::nullopt;
        }
    }
    return SurfelMatch{key, *surface};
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
    const PointToPlaneMeasurementOptions& options,
    const Mat6* prior_pose_covariance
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
    MeasurementCovariance covariance(options);
    std::unordered_map<VoxelKey, SurfaceBlock, VoxelKeyHash> blocks;
    const bool grouped = options.correlation != CorrelationMode::iid;
    const bool scaled = options.observability != ObservabilityMode::legacy;
    const bool trace_surfaces = active_scan_profile && active_scan_profile->surface_information;
    std::unordered_map<VoxelKey, SurfaceInformation, VoxelKeyHash> surfaces;
    double weighted_range2 = 0.;
    double weight_sum = 0.;
    const bool geometry = options.use_polar_noise || options.use_plane_center_covariance ||
                          options.use_plane_normal_covariance || options.use_soft_plane_geometry;

    for (const auto& point : scan) {
        const Vec3 rotated =
            pose.rotation *
            point.position;

        const Vec3 point_world =
            rotated +
            pose.translation;

        ScanTimer lookup_timer(ScanPhase::registration_lookup);
        const auto match = experimentalAssociation(options)
            ? associateGeometry(point.position, point_world, pose.rotation, map, options,
                                prior_pose_covariance, covariance)
            : map.findBestSurfelMatch(point_world, options.max_plane_distance, options.association);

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

        const double total_variance = geometry
            ? covariance.variance(*match, point.position, pose)
            : effectiveVariance(surfel, options);
        if (!(total_variance > 0.) || !std::isfinite(total_variance)) continue;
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

        if (scaled) {
            weighted_range2 += information_weight * point.position.squaredNorm();
            weight_sum += information_weight;
        }
        if (trace_surfaces) {
            const auto& key = match->key;
            auto [entry, inserted] = surfaces.try_emplace(key, SurfaceInformation{
                {key.x,key.y,key.z}, Mat6::Zero(), 0});
            (void)inserted;
            const Vec6 j = jacobian.head<6>().transpose();
            entry->second.information.noalias() += information_weight*j*j.transpose();
            ++entry->second.pairs;
        }

        if (grouped) {
            auto& block = blocks[match->key];
            const Vec6 j = jacobian.head<6>().transpose();
            block.weight += information_weight;
            block.weighted_jacobian += information_weight*j;
            block.weighted_residual += information_weight*residual;
            const double n = std::min(double(surfel.observations), surfel.effective_observations);
            block.common_variance = options.map_point_std_m*options.map_point_std_m / std::max(n,1.);
            if (options.correlation != CorrelationMode::block) {
                block.iid_information.noalias() += information_weight*j*j.transpose();
                block.iid_gradient += information_weight*residual*j;
            }
        }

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

    if (grouped) {
        auto a = result.normal_matrix.topLeftCorner<6,6>();
        auto b = result.gradient.head<6>();
        for (const auto& [key, group] : blocks) {
            (void)key;
            const double factor = 1. / (1. + group.common_variance*group.weight);
            if (options.correlation == CorrelationMode::block) {
                const double common_precision = factor*group.common_variance;
                a.noalias() -= common_precision*group.weighted_jacobian*group.weighted_jacobian.transpose();
                b -= common_precision*group.weighted_residual*group.weighted_jacobian;
            } else {
                a -= group.iid_information;
                b -= group.iid_gradient;
                if (options.correlation == CorrelationMode::effective_count) {
                    a += factor*group.iid_information;
                    b += factor*group.iid_gradient;
                } else if (group.weight > 0.) {
                    a.noalias() += (factor/group.weight)*group.weighted_jacobian*
                        group.weighted_jacobian.transpose();
                    b += (factor/group.weight)*group.weighted_residual*group.weighted_jacobian;
                }
            }
        }
        a = (.5*(a+a.transpose())).eval();
    }

    if (trace_surfaces) {
        auto& output = active_scan_profile->surface_terms;
        for (const auto& [_, surface] : surfaces) output.push_back(surface);
        std::sort(output.begin(), output.end(), [](const auto& a, const auto& b) {
            return a.voxel < b.voxel;
        });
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

    Mat6 scale = Mat6::Identity();
    if (scaled && weighted_range2 > 0. && weight_sum > 0.) {
        result.characteristic_lever_m = std::sqrt(weighted_range2 / weight_sum);
        scale.diagonal().head<3>().setConstant(1. / result.characteristic_lever_m);
    }
    const Mat6 spectrum_matrix = scaled
        ? (scale * result.pose_information * scale).eval() : result.pose_information;
    if (scaled && prior_pose_covariance) {
        const Eigen::LLT<Mat6> factor(*prior_pose_covariance);
        if (factor.info() == Eigen::Success) {
            const Mat6 root = factor.matrixL();
            Eigen::SelfAdjointEigenSolver<Mat6> prior_eig(
                root.transpose() * result.pose_information * root, Eigen::EigenvaluesOnly);
            if (prior_eig.info() == Eigen::Success)
                result.prior_whitened_information = prior_eig.eigenvalues();
        }
    }
    Eigen::SelfAdjointEigenSolver<Mat6> eigen_solver(spectrum_matrix);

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

    const bool projected = options.project_degenerate_directions ||
                           options.observability == ObservabilityMode::scaled_project;
    if (projected && result.degenerate) {
        if (scaled) {
            Mat6 inverse_scale = Mat6::Identity();
            inverse_scale.diagonal().head<3>().setConstant(result.characteristic_lever_m);
            const Mat6 q = result.pose_observability_projector;
            const Mat6 a = inverse_scale*q*spectrum_matrix*q*inverse_scale;
            result.normal_matrix.topLeftCorner<6,6>() = .5*(a+a.transpose());
            result.gradient.head<6>() = (inverse_scale*q*scale*result.gradient.head<6>()).eval();
        } else {
            const Mat6 pose_normal = result.normal_matrix.topLeftCorner<6,6>();
            const Vec6 pose_gradient = result.gradient.head<6>();
            result.normal_matrix.topLeftCorner<6,6>() =
                result.pose_observability_projector * pose_normal * result.pose_observability_projector;
            result.gradient.head<6>() = result.pose_observability_projector * pose_gradient;
        }
    }

    return result;
}

IteratedModel PointToPlaneMeasurement::makeIteratedModel(
    const PointCloud& scan, const VoxelMap& map, const Pose& match_pose,
    const Pose& prior_pose, const PointToPlaneMeasurementOptions& options,
    const Mat6* prior_pose_covariance
) {
    struct Factor {
        Vec3 local, center, normal;
        double precision, standard_deviation, stability;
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
    MeasurementCovariance covariance(options);
    for (std::size_t i = 0; i < scan.size(); ++i) {
        const auto& local = scan[i].position;
        const auto world = match_pose.transform(local);
        const auto match = experimentalAssociation(options)
            ? associateGeometry(local, world, match_pose.rotation, map, options,
                                prior_pose_covariance, covariance)
            : map.findBestSurfelMatch(world, options.max_plane_distance, options.association);
        if (!match) continue;
        const auto& s = match->surfel;
        const double stability = stabilityWeight(s, options);
        const double r = covariance.variance(*match, local, prior_pose);
        const double precision = stability/r;
        if (!(precision > 0.) || !std::isfinite(precision)) continue;
        model.indices.push_back(i);
        factors->push_back({local, s.mean, s.normal, precision, std::sqrt(r), stability, i, match->key});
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
            result.residual_abs_sum += std::abs(residual);
            result.variance_std_sum += f.standard_deviation;
            result.stability_sum += f.stability;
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
