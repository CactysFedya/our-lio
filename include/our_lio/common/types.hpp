#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <vector>

namespace our_lio {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

struct Point {
    Vec3 position = Vec3::Zero();
    std::uint64_t timestamp_ns = 0;
};

using PointCloud = std::vector<Point>;

struct Pose {
    Mat3 rotation = Mat3::Identity();
    Vec3 translation = Vec3::Zero();

    [[nodiscard]]
    Vec3 transform(const Vec3& p) const {
        return rotation * p + translation;
    }

    [[nodiscard]]
    Pose inverse() const {
        Pose out;
        out.rotation = rotation.transpose();
        out.translation = -(out.rotation * translation);
        return out;
    }
};

}  // namespace our_lio
