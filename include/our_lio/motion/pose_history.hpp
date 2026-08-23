#pragma once

#include "our_lio/common/types.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace our_lio {

struct TimedPose {
    std::uint64_t timestamp_ns = 0;
    Pose pose;
};

class PoseHistory {
public:
    void clear();

    void add(
        std::uint64_t timestamp_ns,
        const Pose& pose
    );

    [[nodiscard]]
    std::optional<Pose> interpolate(
        std::uint64_t timestamp_ns
    ) const;

    [[nodiscard]]
    bool covers(
        std::uint64_t timestamp_ns
    ) const noexcept;

    [[nodiscard]]
    std::size_t size() const noexcept;

private:
    std::vector<TimedPose> poses_;
};

}  // namespace our_lio
