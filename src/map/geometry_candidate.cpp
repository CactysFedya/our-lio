#include "our_lio/map/geometry_candidate.hpp"

#include <algorithm>

namespace our_lio {

GeometryCandidateState::GeometryCandidateState(
    const GeometryCandidateOptions& options
)
    : options_(options) {
    reset();
}

void GeometryCandidateState::reset() {
    has_observation_ =
        false;

    last_seen_scan_ =
        0;

    observation_scans_ =
        0;

    promoted_ =
        false;
}

bool GeometryCandidateState::observe(
    const std::uint64_t scan_id
) {
    /*
     * Once promoted, the candidate layer has finished
     * its job. The map integration layer will remove
     * it and transfer geometry into persistent storage.
     */
    if (promoted_) {
        return false;
    }

    const std::size_t required =
        std::max<std::size_t>(
            1,
            options_.required_observation_scans
        );

    if (!has_observation_) {
        has_observation_ =
            true;

        last_seen_scan_ =
            scan_id;

        observation_scans_ =
            1;

        if (
            observation_scans_ >=
            required
        ) {
            promoted_ =
                true;

            return true;
        }

        return false;
    }

    /*
     * Duplicate scan:
     *
     * 2500 points from one scan must NOT count as
     * 2500 confirmations.
     *
     * Out-of-order evidence is also ignored.
     */
    if (
        scan_id <=
        last_seen_scan_
    ) {
        return false;
    }

    const std::uint64_t missed_scans =
        scan_id -
        last_seen_scan_ -
        1;

    if (
        missed_scans >
        options_.max_missed_scans
    ) {
        /*
         * Temporal continuity was lost.
         *
         * Treat the current observation as the first
         * support of a new probation sequence.
         */
        observation_scans_ =
            1;
    } else {
        ++observation_scans_;
    }

    last_seen_scan_ =
        scan_id;

    if (
        observation_scans_ >=
        required
    ) {
        promoted_ =
            true;

        return true;
    }

    return false;
}

bool
GeometryCandidateState::promoted() const noexcept {
    return promoted_;
}

bool GeometryCandidateState::expired(
    const std::uint64_t current_scan_id
) const noexcept {
    if (
        !has_observation_ ||
        promoted_
    ) {
        return false;
    }

    if (
        current_scan_id <=
        last_seen_scan_
    ) {
        return false;
    }

    const std::uint64_t scans_since_seen =
        current_scan_id -
        last_seen_scan_;

    return
        scans_since_seen >
        options_.max_missed_scans + 1;
}

std::size_t
GeometryCandidateState::observationScans() const noexcept {
    return observation_scans_;
}

bool
GeometryCandidateState::hasObservation() const noexcept {
    return has_observation_;
}

std::uint64_t
GeometryCandidateState::lastSeenScan() const noexcept {
    return last_seen_scan_;
}

}  // namespace our_lio
