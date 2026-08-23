#include "our_lio/motion/pose_history.hpp"

#include <Eigen/Geometry>

#include <algorithm>

namespace our_lio {

void PoseHistory::clear() {
    poses_.clear();
}

void PoseHistory::add(
    const std::uint64_t timestamp_ns,
    const Pose& pose
) {
    if (
        !poses_.empty() &&
        timestamp_ns <= poses_.back().timestamp_ns
    ) {
        return;
    }

    poses_.push_back({
        timestamp_ns,
        pose
    });
}

bool PoseHistory::covers(
    const std::uint64_t timestamp_ns
) const noexcept {
    if (poses_.empty()) {
        return false;
    }

    return
        timestamp_ns >= poses_.front().timestamp_ns &&
        timestamp_ns <= poses_.back().timestamp_ns;
}

std::size_t PoseHistory::size() const noexcept {
    return poses_.size();
}

std::optional<Pose> PoseHistory::interpolate(
    const std::uint64_t timestamp_ns
) const {
    if (!covers(timestamp_ns)) {
        return std::nullopt;
    }

    const auto upper = std::lower_bound(
        poses_.begin(),
        poses_.end(),
        timestamp_ns,
        [](
            const TimedPose& pose,
            const std::uint64_t timestamp
        ) {
            return pose.timestamp_ns < timestamp;
        }
    );

    if (upper == poses_.begin()) {
        return upper->pose;
    }

    if (upper == poses_.end()) {
        return poses_.back().pose;
    }

    if (upper->timestamp_ns == timestamp_ns) {
        return upper->pose;
    }

    const auto lower = std::prev(upper);

    const double interval =
        static_cast<double>(
            upper->timestamp_ns -
            lower->timestamp_ns
        );

    const double offset =
        static_cast<double>(
            timestamp_ns -
            lower->timestamp_ns
        );

    const double alpha =
        offset / interval;

    const Eigen::Quaterniond q0(
        lower->pose.rotation
    );

    const Eigen::Quaterniond q1(
        upper->pose.rotation
    );

    Pose result;

    result.rotation =
        q0.slerp(alpha, q1)
          .normalized()
          .toRotationMatrix();

    result.translation =
        (1.0 - alpha) *
            lower->pose.translation +
        alpha *
            upper->pose.translation;

    return result;
}

}  // namespace our_lio
