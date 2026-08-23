#pragma once

#include "our_lio/common/types.hpp"
#include "our_lio/motion/pose_history.hpp"

#include <cstdint>

namespace our_lio {

struct DeskewResult {
    PointCloud cloud;

    std::size_t corrected_points = 0;
    std::size_t dropped_points = 0;
};

class Deskewer {
public:
    [[nodiscard]]
    static DeskewResult deskew(
        const PointCloud& cloud,
        const PoseHistory& pose_history,
        std::uint64_t reference_timestamp_ns
    );
};

}  // namespace our_lio
