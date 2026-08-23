#pragma once

#include "our_lio/common/types.hpp"

#include <Eigen/Eigenvalues>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace our_lio {

struct VoxelKey {
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator==(const VoxelKey&) const = default;
};

struct VoxelKeyHash {
    std::size_t operator()(const VoxelKey& key) const noexcept;
};

struct Surfel {
    Vec3 mean = Vec3::Zero();
    Mat3 covariance = Mat3::Zero();
    Vec3 normal = Vec3::Zero();

    std::size_t observations = 0;

    double planarity = 0.0;
    bool valid = false;
};

class VoxelMap {
public:
    explicit VoxelMap(double voxel_size);

    void clear();

    void insert(const PointCloud& cloud);

    void finalize();

    [[nodiscard]]
    std::optional<Surfel> findBestSurfel(
        const Vec3& point_world,
        double max_plane_distance
    ) const;

    [[nodiscard]]
    std::size_t voxelCount() const noexcept;

    [[nodiscard]]
    double voxelSize() const noexcept;

private:
    struct Accumulator {
        Vec3 sum = Vec3::Zero();
        Mat3 sum_outer = Mat3::Zero();
        std::size_t count = 0;

        Surfel surfel;
    };

    [[nodiscard]]
    VoxelKey keyFromPoint(const Vec3& point) const;

    double voxel_size_;

    std::unordered_map<
        VoxelKey,
        Accumulator,
        VoxelKeyHash
    > voxels_;
};

}  // namespace our_lio
