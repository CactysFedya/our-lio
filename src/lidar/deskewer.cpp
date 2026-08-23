#include "our_lio/lidar/deskewer.hpp"

namespace our_lio {

DeskewResult Deskewer::deskew(
    const PointCloud& cloud,
    const PoseHistory& pose_history,
    const std::uint64_t reference_timestamp_ns
) {
    DeskewResult result;

    result.cloud.reserve(
        cloud.size()
    );

    const auto reference_pose =
        pose_history.interpolate(
            reference_timestamp_ns
        );

    if (!reference_pose.has_value()) {
        result.dropped_points =
            cloud.size();

        return result;
    }

    const Pose world_to_reference =
        reference_pose->inverse();

    for (const auto& point : cloud) {
        const auto measurement_pose =
            pose_history.interpolate(
                point.timestamp_ns
            );

        if (!measurement_pose.has_value()) {
            ++result.dropped_points;
            continue;
        }

        const Vec3 point_world =
            measurement_pose->transform(
                point.position
            );

        Point corrected;

        corrected.position =
            world_to_reference.transform(
                point_world
            );

        corrected.timestamp_ns =
            reference_timestamp_ns;

        result.cloud.push_back(
            corrected
        );

        ++result.corrected_points;
    }

    return result;
}

}  // namespace our_lio
