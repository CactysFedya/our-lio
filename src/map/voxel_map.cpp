#include "our_lio/common/scan_profile.hpp"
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
    const double voxel_size,
    const FinalizeMode finalize_mode,
    const PlaneValidity plane_validity
)
    : voxel_size_(voxel_size), finalize_mode_(finalize_mode),
      plane_validity_(plane_validity) {}

VoxelMap::Accumulator& VoxelMap::geometryVoxel(const VoxelKey& key) {
    auto [entry, created] = voxels_.try_emplace(key);
    auto& voxel=entry->second;
    if (created) voxel.birth_scan=observation_scan_;
    voxel.last_geometry_scan=observation_scan_;
    if (finalize_mode_ == FinalizeMode::dirty && !voxel.geometry_dirty) {
        dirty_keys_.push_back(key);
        voxel.geometry_dirty = true;
    }
    return voxel;
}

void VoxelMap::clear() {
    voxels_.clear();
    dirty_keys_.clear();
    observation_scan_=0;

    candidates_.clear();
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
        auto& voxel = geometryVoxel(keyFromPoint(point.position));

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
    /*
     * Frozen compatibility path.
     *
     * Candidate probation requires an explicit
     * physical scan identity, therefore the historical
     * API deliberately keeps it disabled.
     */
    StabilityMapFusionOptions historical_options =
        options;

    historical_options.enable_candidate_probation =
        false;

    return
        insertStabilityAware(
            cloud,
            0,
            historical_options
        );
}

MapFusionResult
VoxelMap::insertStabilityAware(
    const PointCloud& cloud,
    const std::uint64_t scan_id,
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

        const VoxelKey point_key =
            keyFromPoint(
                point.position
            );

        ScanTimer lookup_timer(ScanPhase::fusion_lookup);
        const auto match =
            findBestSurfelMatch(
                point.position,
                options.max_match_plane_distance,
                options.association
            );

        lookup_timer.stop();
        recordAssociation(2, match);
        if (!match.has_value()) {
            ++result.unmatched_points;

            if (
                options.enable_candidate_probation
            ) {
                ++result.candidate_points;

                auto [candidate_it, inserted] =
                    candidates_.try_emplace(
                        point_key,
                        options.candidate
                    );

                (void)inserted;

                /*
                 * Geometry is accumulated point-wise,
                 * while CandidateVoxel itself guarantees
                 * only one temporal confirmation per
                 * physical scan_id.
                 */
                (void)candidate_it->second.observePoint(
                    point.position,
                    scan_id,
                    unmatched_weight
                );

                /*
                 * This point has NOT modified the
                 * authoritative persistent map.
                 *
                 * Its effective persistent-map weight
                 * for this scan is therefore zero.
                 */
                ++result.points;

                continue;
            }
        }

        if (match.has_value()) {
            /*
             * If this location is now explainable by
             * persistent geometry, any obsolete local
             * candidate is no longer needed.
             */
            if (
                options.enable_candidate_probation
            ) {
                candidates_.erase(
                    point_key
                );
            }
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

        /*
         * Destination-aware trust.
         *
         * The association surfel decides whether the
         * observation geometrically corresponds to the
         * map and supplies the normal fusion weight.
         *
         * But if geometry will modify another existing
         * voxel, that destination's own long-term trust
         * must also be respected.
         */
        if (
            options
                .cap_with_destination_persistence_trust
        ) {
            const auto destination_it =
                voxels_.find(
                    point_key
                );

            if (
                destination_it !=
                    voxels_.end()
            ) {
                const Accumulator&
                    destination =
                        destination_it->second;

                if (
                    destination
                        .map_persistence_updates >=
                    options.warmup_updates
                ) {
                    const double
                        destination_weight =
                            std::clamp(
                                destination
                                    .map_persistence_trust,
                                minimum_weight,
                                1.0
                            );

                    geometry_weight =
                        std::min(
                            geometry_weight,
                            destination_weight
                        );
                }
            }
        }

        /*
         * ------------------------------------------------
         * Instantaneous geometric innovation protection.
         * ------------------------------------------------
         *
         * Temporal state is necessarily causal and can
         * need several scans to transition from
         * persistent to dynamic.
         *
         * Innovation reacts to the CURRENT observation,
         * before that temporal transition has completed.
         */
        if (
            options.use_innovation_weight &&
            match.has_value()
        ) {
            const Surfel& innovation_surfel =
                match->surfel;

            const double sensor_variance =
                options.innovation_measurement_std *
                options.innovation_measurement_std;

            if (
                sensor_variance >
                    0.0 &&
                innovation_surfel.normal
                        .squaredNorm() >
                    1e-12
            ) {
                double map_normal_variance =
                    0.0;

                if (
                    options
                            .innovation_map_covariance_scale >
                        0.0 &&
                    innovation_surfel.observations >
                        0
                ) {
                    map_normal_variance =
                        innovation_surfel.normal.dot(
                            innovation_surfel.covariance *
                            innovation_surfel.normal
                        );

                    map_normal_variance =
                        std::max(
                            0.0,
                            map_normal_variance
                        );

                    const double
                        effective_observations =
                            innovation_surfel
                                        .effective_observations >
                                    0.0
                                ? innovation_surfel
                                      .effective_observations
                                : static_cast<double>(
                                      innovation_surfel
                                          .observations
                                  );

                    if (
                        effective_observations >
                        0.0
                    ) {
                        map_normal_variance /=
                            effective_observations;
                    }
                }

                const double variance =
                    std::clamp(
                        sensor_variance +
                            options
                                .innovation_map_covariance_scale *
                                map_normal_variance,
                        options.innovation_min_variance,
                        options.innovation_max_variance
                    );

                const double residual =
                    innovation_surfel.normal.dot(
                        point.position -
                        innovation_surfel.mean
                    );

                const double normalized_innovation =
                    std::abs(
                        residual
                    ) /
                    std::sqrt(
                        variance
                    );

                const double innovation_scale =
                    std::max(
                        options.innovation_scale_sigma,
                        1e-9
                    );

                const double scaled =
                    normalized_innovation /
                    innovation_scale;

                const double innovation_weight =
                    std::exp(
                        -0.5 *
                        scaled *
                        scaled
                    );

                geometry_weight =
                    std::min(
                        geometry_weight,
                        innovation_weight
                    );
            }
        }

        /*
         * Historical behavior stores geometry in the
         * voxel containing the corrected point.
         *
         * The experimental identity-consistent mode
         * instead updates the exact surfel identity
         * that supplied temporal confidence.
         */
        VoxelKey fusion_key =
            point_key;

        if (
            options.fuse_to_matched_surfel_key &&
            match.has_value()
        ) {
            fusion_key =
                match->key;
        }

        auto& voxel = geometryVoxel(fusion_key);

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

    /*
     * ------------------------------------------------
     * Candidate lifecycle is evaluated only AFTER the
     * complete physical scan has been accumulated.
     * ------------------------------------------------
     */
    if (
        options.enable_candidate_probation
    ) {
        for (
            auto it =
                candidates_.begin();
            it !=
                candidates_.end();
        ) {
            CandidateVoxel& candidate =
                it->second;

            if (
                candidate.promoted()
            ) {
                const double effective =
                    candidate
                        .effectiveObservations();

                if (
                    effective >
                    0.0
                ) {
                    const Vec3 mean =
                        candidate.mean();

                    const Mat3 covariance =
                        candidate.covariance();

                    auto& voxel = geometryVoxel(it->first);

                    /*
                     * Reconstruct accumulated first and
                     * second moments exactly from:
                     *
                     *   covariance =
                     *       E[xx^T] - mu mu^T
                     */
                    voxel.sum +=
                        effective *
                        mean;

                    voxel.sum_outer +=
                        effective *
                        (
                            covariance +
                            mean *
                                mean.transpose()
                        );

                    voxel.weight_sum +=
                        effective;

                    voxel.count +=
                        candidate.pointCount();
                }

                ++result.promoted_candidates;

                it =
                    candidates_.erase(
                        it
                    );

                continue;
            }

            if (
                candidate.expired(
                    scan_id
                )
            ) {
                ++result.expired_candidates;

                it =
                    candidates_.erase(
                        it
                    );

                continue;
            }

            ++it;
        }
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
    ScanTimer timer(ScanPhase::finalize);
    if (finalize_mode_ == FinalizeMode::full) {
        if (active_scan_profile) active_scan_profile->finalize_visited += voxels_.size();
        for (auto& entry : voxels_) rebuildSurfel(entry.second);
        return;
    }

    if (active_scan_profile) active_scan_profile->finalize_visited += dirty_keys_.size();
    for (const auto& key : dirty_keys_) {
        auto& voxel = voxels_.at(key);
        rebuildSurfel(voxel);
        voxel.geometry_dirty = false;
    }
    dirty_keys_.clear();
}

void VoxelMap::rebuildSurfel(Accumulator& voxel) const {
    constexpr std::size_t kMinPoints = 6;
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
        return;
    }

    if (
        voxel.weight_sum <=
        1e-12
    ) {
        return;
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

    if (plane_validity_ != PlaneValidity::legacy && !covariance.allFinite()) {
        return;
    }

    if (active_scan_profile) ++active_scan_profile->finalize_eigensolves;
    Eigen::SelfAdjointEigenSolver<Mat3>
        solver(
            covariance
        );

    if (
        solver.info() !=
        Eigen::Success
    ) {
        return;
    }

    const auto eigenvalues =
        solver.eigenvalues();

    if (plane_validity_ == PlaneValidity::eigensupport) {
        // Допускаем отрицательное собственное значение только в пределах ошибки моментов.
        const double moment_scale = std::max(mean.squaredNorm(), covariance.norm());
        const double roundoff = 32.0 * std::numeric_limits<double>::epsilon() * moment_scale;
        if (!eigenvalues.allFinite() || eigenvalues(0) < -roundoff) return;
    }

    if (plane_validity_ == PlaneValidity::rank) {
        // Порог округления глобальных моментов и собственных значений в м².
        const double scale = std::max({mean.squaredNorm(), covariance.norm(), voxel_size_ * voxel_size_});
        const double roundoff = 32.0 * std::numeric_limits<double>::epsilon() * scale;
        if (!eigenvalues.allFinite() || eigenvalues(0) < -roundoff ||
            eigenvalues(1) - std::max(0.0, eigenvalues(0)) <= roundoff) return;
    }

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
        return;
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
        return;
    }

    if (plane_validity_ == PlaneValidity::eigensupport) {
        // Порог поддержки задан в метрах и масштабируется с размером вокселя.
        const double gap_std_m = 0.06 * voxel_size_;
        const double area_std_m = 0.075 * voxel_size_;
        const double max_normal_std_m = 0.0875 * voxel_size_;
        if (l1 - l0 < gap_std_m * gap_std_m ||
            std::sqrt(l1 * l2) < area_std_m * area_std_m ||
            l0 > std::min(0.10 * l1, max_normal_std_m * max_normal_std_m)) {
            return;
        }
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

SurfelCandidates VoxelMap::surfelCandidates(const Vec3& point_world) const {
    SurfelCandidates result;
    const auto center = keyFromPoint(point_world);
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const VoxelKey key{center.x + dx, center.y + dy, center.z + dz};
                const auto found = voxels_.find(key);
                if (found != voxels_.end() && found->second.surfel.valid) {
                    result.entries[result.size++] = {key, &found->second.surfel};
                }
            }
        }
    }
    return result;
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

        ScanTimer hmm_timer(ScanPhase::hmm);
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
        hmm_timer.stop();

        /*
         * Slow-timescale map persistence.
         *
         * Fast HMM posterior S(k) has already been
         * calculated above. Update long-term map trust
         * exactly once for the same physical scan.
         */
        const auto prior_trust=voxel.map_persistence_trust;
        ScanTimer persistence_timer(ScanPhase::persistence);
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
        persistence_timer.stop();
        if (active_scan_profile && active_scan_profile->surfel_history) {
            active_scan_profile->history.push_back({key.x,key.y,key.z,scan_id,
                voxel.birth_scan,voxel.last_geometry_scan,observation.correspondences,
                voxel.stability_updates,observation.meanNormalizedResidual(),
                voxel.stability.persistent,voxel.stability.transient,voxel.stability.dynamic,
                prior_trust,voxel.map_persistence_trust});
        }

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
        ScanTimer lookup_timer(ScanPhase::fusion_lookup);
        const auto match =
            findBestSurfelMatch(
                point.position,
                max_plane_distance
            );

        lookup_timer.stop();
        recordAssociation(2, match);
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

std::vector<Surfel>
VoxelMap::surfelSnapshot() const {

    std::vector<Surfel> snapshot;

    snapshot.reserve(
        voxels_.size()
    );

    for (const auto& [key, voxel] : voxels_) {
        (void) key;

        if (!voxel.surfel.valid) {
            continue;
        }

        snapshot.push_back(
            voxel.surfel
        );
    }

    return snapshot;
}

std::size_t
VoxelMap::voxelCount() const noexcept {
    return voxels_.size();
}

std::size_t
VoxelMap::candidateCount() const noexcept {
    return
        candidates_.size();
}

double
VoxelMap::voxelSize() const noexcept {
    return voxel_size_;
}

}  // namespace our_lio
