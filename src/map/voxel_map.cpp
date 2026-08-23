#include "our_lio/map/voxel_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace our_lio {

std::size_t VoxelKeyHash::operator()(
    const VoxelKey& key
) const noexcept {
    const auto h1 =
        std::hash<int>{}(key.x);

    const auto h2 =
        std::hash<int>{}(key.y);

    const auto h3 =
        std::hash<int>{}(key.z);

    return
        h1 ^
        (
            h2 +
            0x9e3779b9 +
            (h1 << 6U) +
            (h1 >> 2U)
        ) ^
        (
            h3 +
            0x9e3779b9 +
            (h2 << 6U) +
            (h2 >> 2U)
        );
}

void SurfelEvidence::add(
    const double residual_m,
    const double effective_std_m
) {
    constexpr double kMinimumStd =
        1e-9;

    const double sigma =
        std::max(
            std::abs(
                effective_std_m
            ),
            kMinimumStd
        );

    normalized_residual_sum +=
        std::abs(
            residual_m
        ) /
        sigma;

    ++correspondences;
}

double
SurfelEvidence::meanNormalizedResidual() const noexcept {
    if (correspondences == 0) {
        return 0.0;
    }

    return
        normalized_residual_sum /
        static_cast<double>(
            correspondences
        );
}

void
SurfelEvidenceAccumulator::clear() {
    evidence_.clear();
}

void
SurfelEvidenceAccumulator::add(
    const VoxelKey& key,
    const double residual_m,
    const double effective_std_m
) {
    evidence_[key].add(
        residual_m,
        effective_std_m
    );
}

std::size_t
SurfelEvidenceAccumulator::size() const noexcept {
    return evidence_.size();
}

const std::unordered_map<
    VoxelKey,
    SurfelEvidence,
    VoxelKeyHash
>&
SurfelEvidenceAccumulator::entries() const noexcept {
    return evidence_;
}

VoxelMap::VoxelMap(
    const double voxel_size
)
    : voxel_size_(voxel_size) {}

void VoxelMap::clear() {
    voxels_.clear();
}

VoxelKey VoxelMap::keyFromPoint(
    const Vec3& point
) const {
    return {
        static_cast<int>(
            std::floor(
                point.x() /
                voxel_size_
            )
        ),
        static_cast<int>(
            std::floor(
                point.y() /
                voxel_size_
            )
        ),
        static_cast<int>(
            std::floor(
                point.z() /
                voxel_size_
            )
        )
    };
}

void VoxelMap::insert(
    const PointCloud& cloud
) {
    for (const auto& point : cloud) {
        auto& voxel =
            voxels_[
                keyFromPoint(
                    point.position
                )
            ];

        voxel.sum +=
            point.position;

        voxel.sum_outer +=
            point.position *
            point.position.transpose();

        ++voxel.count;

        voxel.weight_sum +=
            1.0;
    }
}

MapFusionResult
VoxelMap::insertStabilityAware(
    const PointCloud& cloud,
    const StabilityMapFusionOptions& options
) {
    MapFusionResult result;

    double total_weight =
        0.0;

    const double transient_scale =
        std::clamp(
            options.transient_geometry_scale,
            0.0,
            1.0
        );

    const double dynamic_scale =
        std::clamp(
            options.dynamic_geometry_scale,
            0.0,
            1.0
        );

    const double minimum_weight =
        std::clamp(
            options.minimum_geometry_weight,
            0.0,
            1.0
        );

    const double unmatched_weight =
        std::clamp(
            options.unmatched_geometry_weight,
            minimum_weight,
            1.0
        );

    for (const auto& point : cloud) {
        double geometry_weight =
            unmatched_weight;

        const auto match =
            findBestSurfelMatch(
                point.position,
                options.max_match_plane_distance,
                options.association
            );

        if (match.has_value()) {
            ++result.matched_points;

            const Surfel& surfel =
                match->surfel;

            /*
             * Fast current-state geometry confidence.
             *
             * This is the frozen historical
             * stability-aware fusion rule.
             */
            double fast_geometry_weight =
                1.0;

            if (
                surfel.stability_updates >=
                options.warmup_updates
            ) {
                fast_geometry_weight =
                    surfel.stability.persistent +
                    transient_scale *
                        surfel.stability.transient +
                    dynamic_scale *
                        surfel.stability.dynamic;

                fast_geometry_weight =
                    std::clamp(
                        fast_geometry_weight,
                        minimum_weight,
                        1.0
                    );
            }

            if (
                options.use_map_persistence_trust
            ) {
                /*
                 * Experimental slow-only ablation:
                 *
                 *   w_map = G_t
                 *
                 * Retained because it demonstrates that
                 * replacing the fast response with a
                 * slow state is insufficient.
                 */
                if (
                    surfel.map_persistence_updates <
                    options.warmup_updates
                ) {
                    geometry_weight =
                        1.0;
                } else {
                    geometry_weight =
                        std::clamp(
                            surfel.map_persistence_trust,
                            minimum_weight,
                            1.0
                        );
                }
            } else if (
                options.cap_with_map_persistence_trust &&
                surfel.map_persistence_updates >=
                    options.warmup_updates
            ) {
                /*
                 * Hysteretic dual-timescale map fusion.
                 *
                 * Fast attack:
                 *   current HMM can immediately suppress.
                 *
                 * Slow release:
                 *   long-term map trust can keep geometry
                 *   suppressed after current residuals
                 *   become small again.
                 */
                const double slow_geometry_weight =
                    std::clamp(
                        surfel.map_persistence_trust,
                        minimum_weight,
                        1.0
                    );

                geometry_weight =
                    std::min(
                        fast_geometry_weight,
                        slow_geometry_weight
                    );
            } else {
                geometry_weight =
                    fast_geometry_weight;
            }
        }

        auto& voxel =
            voxels_[
                keyFromPoint(
                    point.position
                )
            ];

        voxel.sum +=
            geometry_weight *
            point.position;

        voxel.sum_outer +=
            geometry_weight *
            point.position *
            point.position.transpose();

        voxel.weight_sum +=
            geometry_weight;

        ++voxel.count;

        total_weight +=
            geometry_weight;

        ++result.points;
    }

    if (result.points > 0) {
        result.mean_geometry_weight =
            total_weight /
            static_cast<double>(
                result.points
            );
    }

    return result;
}

void VoxelMap::finalize() {
    constexpr std::size_t kMinPoints =
        6;

    for (auto& [key, voxel] : voxels_) {
        (void)key;

        /*
         * Rebuild derived geometry only.
         *
         * Stability is stored separately in the
         * persistent Accumulator and survives this.
         */
        voxel.surfel = {};

        if (
            voxel.count <
            kMinPoints
        ) {
            continue;
        }

        if (
            voxel.weight_sum <=
            1e-12
        ) {
            continue;
        }

        const double n =
            voxel.weight_sum;

        const Vec3 mean =
            voxel.sum /
            n;

        Mat3 covariance =
            voxel.sum_outer /
            n -
            mean *
            mean.transpose();

        covariance =
            0.5 *
            (
                covariance +
                covariance.transpose()
            );

        Eigen::SelfAdjointEigenSolver<Mat3>
            solver(
                covariance
            );

        if (
            solver.info() !=
            Eigen::Success
        ) {
            continue;
        }

        const auto eigenvalues =
            solver.eigenvalues();

        const auto eigenvectors =
            solver.eigenvectors();

        const double l0 =
            std::max(
                eigenvalues(0),
                0.0
            );

        const double l1 =
            std::max(
                eigenvalues(1),
                0.0
            );

        const double l2 =
            std::max(
                eigenvalues(2),
                0.0
            );

        if (l2 < 1e-9) {
            continue;
        }

        const double planarity =
            (
                l1 -
                l0
            ) /
            std::max(
                l2,
                1e-12
            );

        if (
            l0 >
            0.15 *
            std::max(
                l1,
                1e-12
            )
        ) {
            continue;
        }

        Surfel surfel;

        surfel.mean =
            mean;

        surfel.covariance =
            covariance;

        surfel.normal =
            eigenvectors
                .col(0)
                .normalized();

        surfel.observations =
            voxel.count;

        surfel.effective_observations =
            voxel.weight_sum;

        surfel.planarity =
            planarity;

        surfel.valid =
            true;

        /*
         * Expose persistent temporal state through
         * the current surfel snapshot.
         */
        surfel.stability =
            voxel.stability;

        surfel.stability_updates =
            voxel.stability_updates;

        /*
         * Preserve the slow-timescale map state when
         * rebuilding the exposed surfel snapshot.
         */
        surfel.map_persistence_trust =
            voxel.map_persistence_trust;

        surfel.map_persistence_updates =
            voxel.map_persistence_updates;

        voxel.surfel =
            surfel;
    }
}

std::optional<SurfelMatch>
VoxelMap::findBestSurfelMatch(
    const Vec3& point_world,
    const double max_plane_distance,
    const SurfelAssociationOptions& association
) const {
    const VoxelKey center =
        keyFromPoint(
            point_world
        );

    const Surfel* best =
        nullptr;

    VoxelKey best_key;

    double best_score =
        std::numeric_limits<double>::infinity();

    for (
        int dx = -1;
        dx <= 1;
        ++dx
    ) {
        for (
            int dy = -1;
            dy <= 1;
            ++dy
        ) {
            for (
                int dz = -1;
                dz <= 1;
                ++dz
            ) {
                const VoxelKey key {
                    center.x + dx,
                    center.y + dy,
                    center.z + dz
                };

                const auto it =
                    voxels_.find(
                        key
                    );

                if (
                    it ==
                    voxels_.end()
                ) {
                    continue;
                }

                const Surfel& surfel =
                    it->second.surfel;

                if (!surfel.valid) {
                    continue;
                }

                const double plane_distance =
                    std::abs(
                        surfel.normal.dot(
                            point_world -
                            surfel.mean
                        )
                    );

                if (
                    plane_distance >
                    max_plane_distance
                ) {
                    continue;
                }

                const Vec3 delta =
                    point_world -
                    surfel.mean;

                double score = 0.0;

                if (
                    association
                        .use_normalized_tangent_metric
                ) {
                    /*
                     * ------------------------------------------------
                     * Geometry-aware spatial association
                     * ------------------------------------------------
                     *
                     * Separate displacement into:
                     *
                     * normal component:
                     *
                     *     dn = |n^T delta|
                     *
                     * tangent component:
                     *
                     *     dt =
                     *       ||delta - n(n^T delta)||
                     *
                     * Both are normalized before they are
                     * combined, otherwise metres in the normal
                     * direction and metres in the tangent plane
                     * have an arbitrary relative scale.
                     */

                    const double signed_plane_distance =
                        surfel.normal.dot(
                            delta
                        );

                    const Vec3 tangent_delta =
                        delta -
                        surfel.normal *
                        signed_plane_distance;

                    const double tangent_distance =
                        tangent_delta.norm();

                    const double normal_scale =
                        std::max(
                            max_plane_distance,
                            1e-9
                        );

                    const double tangent_scale =
                        std::max(
                            voxel_size_,
                            1e-9
                        );

                    const double normalized_normal =
                        plane_distance /
                        normal_scale;

                    const double normalized_tangent =
                        tangent_distance /
                        tangent_scale;

                    const double tangent_weight =
                        std::max(
                            0.0,
                            association.tangent_weight
                        );

                    score =
                        normalized_normal *
                            normalized_normal +
                        tangent_weight *
                        normalized_tangent *
                            normalized_tangent;
                } else {
                    /*
                     * Frozen historical V3/V3.2 matcher.
                     */
                    const double center_distance =
                        delta.norm();

                    score =
                        plane_distance +
                        0.05 *
                        center_distance;
                }

                if (
                    score <
                    best_score
                ) {
                    best_score =
                        score;

                    best =
                        &surfel;

                    best_key =
                        key;
                }
            }
        }
    }

    if (best == nullptr) {
        return std::nullopt;
    }

    return SurfelMatch{
        best_key,
        *best
    };
}

std::optional<Surfel>
VoxelMap::findBestSurfel(
    const Vec3& point_world,
    const double max_plane_distance
) const {
    const auto match =
        findBestSurfelMatch(
            point_world,
            max_plane_distance
        );

    if (!match.has_value()) {
        return std::nullopt;
    }

    return
        match->surfel;
}

std::optional<Surfel>
VoxelMap::findSurfel(
    const VoxelKey& key
) const {
    const auto it =
        voxels_.find(
            key
        );

    if (
        it ==
        voxels_.end()
    ) {
        return std::nullopt;
    }

    if (
        !it->second.surfel.valid
    ) {
        return std::nullopt;
    }

    return
        it->second.surfel;
}

void VoxelMap::applyStabilityEvidence(
    const SurfelEvidenceAccumulator& evidence,
    const std::uint64_t scan_id,
    const TemporalStabilityOptions& options,
    const MapPersistenceOptions& persistence_options
) {
    for (
        const auto& [
            key,
            observation
        ] :
        evidence.entries()
    ) {
        if (
            observation.correspondences ==
            0
        ) {
            continue;
        }

        const auto it =
            voxels_.find(
                key
            );

        if (
            it ==
            voxels_.end()
        ) {
            continue;
        }

        Accumulator& voxel =
            it->second;

        if (
            !voxel.surfel.valid
        ) {
            continue;
        }

        /*
         * Critical temporal rule:
         *
         * one voxel/surfel can receive at most
         * one HMM transition for one LiDAR scan.
         */
        if (
            voxel.has_stability_scan &&
            voxel.last_stability_scan ==
                scan_id
        ) {
            continue;
        }

        TemporalStabilityModel model(
            options
        );

        model.reset(
            voxel.stability
        );

        /*
         * Aggregated observation is already:
         *
         * mean(|r| / sigma)
         *
         * therefore sigma=1 converts it directly
         * to the HMM normalized residual.
         */
        voxel.stability =
            model.update(
                observation
                    .meanNormalizedResidual(),
                1.0
            );

        ++voxel.stability_updates;

        /*
         * Slow-timescale map persistence.
         *
         * Fast HMM posterior S(k) has already been
         * calculated above. Update long-term map trust
         * exactly once for the same physical scan.
         */
        MapPersistenceState persistence(
            persistence_options
        );

        persistence.reset(
            voxel.map_persistence_trust
        );

        voxel.map_persistence_trust =
            persistence.update(
                voxel.stability
            );

        ++voxel.map_persistence_updates;

        voxel.has_stability_scan =
            true;

        voxel.last_stability_scan =
            scan_id;

        /*
         * Refresh exposed snapshot immediately.
         */
        voxel.surfel.stability =
            voxel.stability;

        voxel.surfel.stability_updates =
            voxel.stability_updates;

        voxel.surfel.map_persistence_trust =
            voxel.map_persistence_trust;

        voxel.surfel.map_persistence_updates =
            voxel.map_persistence_updates;
    }
}

StabilityMapUpdateResult
VoxelMap::filterMapUpdateCloud(
    const PointCloud& world_cloud,
    const double max_plane_distance,
    const StabilityMapUpdateOptions& options
) const {
    StabilityMapUpdateResult result;

    result.accepted_cloud.reserve(
        world_cloud.size()
    );

    /*
     * Frozen historical behavior.
     */
    if (!options.enabled) {
        result.accepted_cloud =
            world_cloud;

        return result;
    }

    const double minimum_persistent =
        std::clamp(
            options.minimum_persistent_probability,
            0.0,
            1.0
        );

    for (
        const auto& point :
        world_cloud
    ) {
        const auto match =
            findBestSurfelMatch(
                point.position,
                max_plane_distance
            );

        if (!match.has_value()) {
            ++result.unmatched_points;

            if (
                options.allow_unmatched_points
            ) {
                result.accepted_cloud.push_back(
                    point
                );
            } else {
                ++result.rejected_points;
            }

            continue;
        }

        ++result.matched_points;

        const Surfel& surfel =
            match->surfel;

        /*
         * Untrained map elements are neutral.
         */
        if (
            surfel.stability_updates <
            options.warmup_updates
        ) {
            result.accepted_cloud.push_back(
                point
            );

            continue;
        }

        /*
         * Long-lived geometry is updated only when
         * current posterior belief says this map
         * element is persistent.
         *
         * Transient and dynamic observations still
         * exist in the temporal model but do NOT
         * corrupt persistent geometric statistics.
         */
        if (
            surfel.stability.persistent >=
            minimum_persistent
        ) {
            result.accepted_cloud.push_back(
                point
            );

            continue;
        }

        ++result.rejected_points;
    }

    return result;
}

std::size_t
VoxelMap::voxelCount() const noexcept {
    return voxels_.size();
}

double
VoxelMap::voxelSize() const noexcept {
    return voxel_size_;
}

}  // namespace our_lio
