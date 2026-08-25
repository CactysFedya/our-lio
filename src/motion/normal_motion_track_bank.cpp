#include "our_lio/motion/normal_motion_track_bank.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>
#include <vector>

namespace our_lio {

namespace {

Vec3 normalizedOrZero(
    const Vec3& value
) {
    const double norm =
        value.norm();

    if (
        !std::isfinite(norm) ||
        norm <= 1e-12
    ) {
        return Vec3::Zero();
    }

    return value / norm;
}

struct AssociationCandidate {
    std::size_t observation_index = 0;

    std::size_t track_index = 0;

    double score = 0.0;
};

}  // namespace

NormalMotionTrackBank::NormalMotionTrackBank(
    NormalMotionTrackOptions options
)
    : options_(std::move(options)) {

    options_.voxel_neighbor_radius =
        std::max(
            0,
            options_.voxel_neighbor_radius
        );

    options_.max_position_distance_m =
        std::max(
            1e-6,
            options_.max_position_distance_m
        );

    options_.minimum_normal_alignment =
        std::clamp(
            options_.minimum_normal_alignment,
            0.0,
            1.0
        );

    options_.normal_score_weight =
        std::max(
            0.0,
            options_.normal_score_weight
        );

    options_.minimum_dt_s =
        std::max(
            0.0,
            options_.minimum_dt_s
        );

    options_.maximum_dt_s =
        std::max(
            options_.minimum_dt_s,
            options_.maximum_dt_s
        );

    options_.velocity_alpha =
        std::clamp(
            options_.velocity_alpha,
            0.0,
            1.0
        );

    options_.innovation_alpha =
        std::clamp(
            options_.innovation_alpha,
            0.0,
            1.0
        );
}

void
NormalMotionTrackBank::clear() {
    tracks_.clear();

    next_track_id_ = 1;
}

NormalMotionTrackUpdateResult
NormalMotionTrackBank::update(
    const std::vector<
        NormalMotionTrackObservation
    >& observations,
    const std::uint64_t timestamp_ns
) {
    NormalMotionTrackUpdateResult result;

    result.observations =
        observations.size();

    /*
     * Build a local spatial index over ACTIVE tracks.
     *
     * This avoids O(N_tracks * N_observations).
     */
    std::unordered_map<
        VoxelKey,
        std::vector<std::size_t>,
        VoxelKeyHash
    > tracks_by_key;

    tracks_by_key.reserve(
        tracks_.size()
    );

    for (
        std::size_t i = 0;
        i < tracks_.size();
        ++i
    ) {
        tracks_by_key[
            tracks_[i].key
        ].push_back(
            i
        );
    }

    std::vector<AssociationCandidate>
        candidates;

    candidates.reserve(
        observations.size() * 4
    );

    const int radius =
        options_.voxel_neighbor_radius;

    /*
     * Generate only local candidate associations.
     *
     * Velocity is deliberately NOT part of this score
     * in V2-A.2.
     */
    for (
        std::size_t oi = 0;
        oi < observations.size();
        ++oi
    ) {
        const auto& observation =
            observations[oi];

        if (
            observation.timestamp_ns != 0 &&
            observation.timestamp_ns != timestamp_ns
        ) {
            continue;
        }

        const Vec3 observation_normal =
            normalizedOrZero(
                observation.normal
            );

        if (
            observation_normal.squaredNorm() <=
            1e-12
        ) {
            continue;
        }

        for (
            int dx = -radius;
            dx <= radius;
            ++dx
        ) {
            for (
                int dy = -radius;
                dy <= radius;
                ++dy
            ) {
                for (
                    int dz = -radius;
                    dz <= radius;
                    ++dz
                ) {
                    const VoxelKey candidate_key {
                        observation.key.x + dx,
                        observation.key.y + dy,
                        observation.key.z + dz
                    };

                    const auto index_it =
                        tracks_by_key.find(
                            candidate_key
                        );

                    if (
                        index_it ==
                        tracks_by_key.end()
                    ) {
                        continue;
                    }

                    for (
                        const std::size_t ti :
                        index_it->second
                    ) {
                        const auto& track =
                            tracks_[ti];

                        if (
                            timestamp_ns <=
                            track.last_timestamp_ns
                        ) {
                            continue;
                        }

                        const double dt_s =
                            static_cast<double>(
                                timestamp_ns -
                                track.last_timestamp_ns
                            ) *
                            1e-9;

                        if (
                            dt_s <
                                options_.minimum_dt_s ||
                            dt_s >
                                options_.maximum_dt_s
                        ) {
                            continue;
                        }

                        Vec3 aligned_normal =
                            observation_normal;

                        const double signed_alignment =
                            track.normal.dot(
                                aligned_normal
                            );

                        const double alignment =
                            std::abs(
                                signed_alignment
                            );

                        if (
                            alignment <
                            options_
                                .minimum_normal_alignment
                        ) {
                            continue;
                        }

                        /*
                         * Resolve the normal sign against the
                         * previous track state.
                         */
                        if (
                            signed_alignment < 0.0
                        ) {
                            aligned_normal =
                                -aligned_normal;
                        }

                        /*
                         * V2-A.2 validation rule:
                         *
                         * Association MUST remain
                         * independent from the motion
                         * estimate being evaluated.
                         *
                         * Do not predict position using
                         * normal_velocity_mps here.
                         *
                         * Otherwise:
                         *
                         *   estimated velocity
                         *       -> association
                         *       -> observation
                         *       -> estimated velocity
                         *
                         * would make predictability
                         * validation circular.
                         *
                         * Motion is observed only AFTER
                         * a geometry/time association
                         * has been established.
                         */
                        const Vec3 predicted_position =
                            track.position;

                        const double position_error =
                            (
                                observation.position -
                                predicted_position
                            ).norm();

                        if (
                            position_error >
                            options_
                                .max_position_distance_m
                        ) {
                            continue;
                        }

                        const double normalized_position =
                            position_error /
                            options_
                                .max_position_distance_m;

                        const double score =
                            normalized_position *
                                normalized_position +
                            options_
                                .normal_score_weight *
                            (
                                1.0 -
                                alignment
                            );

                        candidates.push_back(
                            AssociationCandidate{
                                .observation_index = oi,
                                .track_index = ti,
                                .score = score
                            }
                        );
                    }
                }
            }
        }
    }

    /*
     * Deterministic greedy one-to-one assignment.
     */
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](
            const AssociationCandidate& a,
            const AssociationCandidate& b
        ) {
            if (a.score != b.score) {
                return a.score < b.score;
            }

            if (
                a.track_index !=
                b.track_index
            ) {
                return
                    a.track_index <
                    b.track_index;
            }

            return
                a.observation_index <
                b.observation_index;
        }
    );

    std::vector<bool> observation_used(
        observations.size(),
        false
    );

    std::vector<bool> track_used(
        tracks_.size(),
        false
    );

    for (const auto& candidate : candidates) {
        if (
            observation_used[
                candidate.observation_index
            ] ||
            track_used[
                candidate.track_index
            ]
        ) {
            continue;
        }

        const auto& observation =
            observations[
                candidate.observation_index
            ];

        auto& track =
            tracks_[
                candidate.track_index
            ];

        Vec3 observation_normal =
            normalizedOrZero(
                observation.normal
            );

        if (
            track.normal.dot(
                observation_normal
            ) < 0.0
        ) {
            observation_normal =
                -observation_normal;
        }

        const double dt_s =
            static_cast<double>(
                timestamp_ns -
                track.last_timestamp_ns
            ) *
            1e-9;

        Vec3 motion_normal =
            track.normal +
            observation_normal;

        motion_normal =
            normalizedOrZero(
                motion_normal
            );

        if (
            motion_normal.squaredNorm() <=
            1e-12
        ) {
            motion_normal =
                observation_normal;
        }

        const Vec3 displacement =
            observation.position -
            track.position;

        const double velocity_observation =
            motion_normal.dot(
                displacement
            ) /
            dt_s;

        /*
         * V2-A.4 diagnostic uncertainty only.
         *
         * If the two scan-level normal coordinates have
         * standard errors sigma_(k-1) and sigma_k:
         *
         * sigma_v =
         *   sqrt(sigma_(k-1)^2 + sigma_k^2) / dt
         *
         * No estimator or association feedback.
         */
        double velocity_observation_std_mps = 0.0;

        bool has_velocity_observation_std = false;

        if (
            track.has_normal_position_std &&
            observation.has_normal_position_std &&
            std::isfinite(
                track.last_normal_position_std_m
            ) &&
            std::isfinite(
                observation.normal_position_std_m
            ) &&
            track.last_normal_position_std_m >= 0.0 &&
            observation.normal_position_std_m >= 0.0
        ) {
            velocity_observation_std_mps =
                std::sqrt(
                    track.last_normal_position_std_m *
                    track.last_normal_position_std_m +
                    observation.normal_position_std_m *
                    observation.normal_position_std_m
                ) /
                dt_s;

            has_velocity_observation_std =
                std::isfinite(
                    velocity_observation_std_mps
                );
        }

        if (
            std::isfinite(
                velocity_observation
            )
        ) {
            track
                .last_velocity_observation_mps =
                velocity_observation;

            track
                .last_velocity_observation_std_mps =
                has_velocity_observation_std
                ? velocity_observation_std_mps
                : 0.0;

            track.has_velocity_observation_std =
                has_velocity_observation_std;

            if (
                !track.velocity_initialized
            ) {
                track.normal_velocity_mps =
                    velocity_observation;

                track
                    .mean_abs_velocity_innovation_mps =
                    0.0;

                track.velocity_initialized =
                    true;
            } else {
                const double innovation =
                    velocity_observation -
                    track.normal_velocity_mps;

                track
                    .mean_abs_velocity_innovation_mps =
                    (
                        1.0 -
                        options_.innovation_alpha
                    ) *
                    track
                        .mean_abs_velocity_innovation_mps +
                    options_.innovation_alpha *
                    std::abs(
                        innovation
                    );

                track.normal_velocity_mps +=
                    options_.velocity_alpha *
                    innovation;
            }

            ++track.velocity_updates;
        }

        track.key =
            observation.key;

        track.position =
            observation.position;

        track.last_normal_position_std_m =
            observation.has_normal_position_std
            ? observation.normal_position_std_m
            : 0.0;

        track.has_normal_position_std =
            observation.has_normal_position_std;

        track.normal =
            observation_normal;

        track.last_timestamp_ns =
            timestamp_ns;

        ++track.age_updates;

        track.missed_updates = 0;

        observation_used[
            candidate.observation_index
        ] = true;

        track_used[
            candidate.track_index
        ] = true;

        ++result.matched;
    }

    /*
     * Create tracks for unmatched observations.
     */
    for (
        std::size_t oi = 0;
        oi < observations.size();
        ++oi
    ) {
        if (observation_used[oi]) {
            continue;
        }

        const auto& observation =
            observations[oi];

        const Vec3 normal =
            normalizedOrZero(
                observation.normal
            );

        if (
            normal.squaredNorm() <=
            1e-12
        ) {
            continue;
        }

        NormalMotionTrack track;

        track.id =
            next_track_id_++;

        track.key =
            observation.key;

        track.position =
            observation.position;

        track.last_normal_position_std_m =
            observation.has_normal_position_std
            ? observation.normal_position_std_m
            : 0.0;

        track.has_normal_position_std =
            observation.has_normal_position_std;

        track.normal =
            normal;

        track.last_timestamp_ns =
            timestamp_ns;

        track.age_updates = 1;

        tracks_.push_back(
            track
        );

        ++result.created;
    }

    /*
     * Age unmatched previous tracks.
     */
    for (
        std::size_t ti = 0;
        ti < track_used.size();
        ++ti
    ) {
        if (!track_used[ti]) {
            ++tracks_[ti].missed_updates;
        }
    }

    const std::size_t before_expire =
        tracks_.size();

    tracks_.erase(
        std::remove_if(
            tracks_.begin(),
            tracks_.end(),
            [this](
                const NormalMotionTrack& track
            ) {
                return
                    track.missed_updates >
                    options_
                        .maximum_missed_updates;
            }
        ),
        tracks_.end()
    );

    result.expired =
        before_expire -
        tracks_.size();

    result.active =
        tracks_.size();

    return result;
}

const std::vector<NormalMotionTrack>&
NormalMotionTrackBank::tracks() const noexcept {
    return tracks_;
}

}  // namespace our_lio
