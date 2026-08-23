#include "our_lio/map/voxel_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace our_lio {

std::size_t VoxelKeyHash::operator()(
    const VoxelKey& key
) const noexcept {
    const auto h1 = std::hash<int>{}(key.x);
    const auto h2 = std::hash<int>{}(key.y);
    const auto h3 = std::hash<int>{}(key.z);

    return h1 ^
           (h2 + 0x9e3779b9 + (h1 << 6U) + (h1 >> 2U)) ^
           (h3 + 0x9e3779b9 + (h2 << 6U) + (h2 >> 2U));
}

VoxelMap::VoxelMap(const double voxel_size)
    : voxel_size_(voxel_size) {}

void VoxelMap::clear() {
    voxels_.clear();
}

VoxelKey VoxelMap::keyFromPoint(
    const Vec3& point
) const {
    return {
        static_cast<int>(std::floor(point.x() / voxel_size_)),
        static_cast<int>(std::floor(point.y() / voxel_size_)),
        static_cast<int>(std::floor(point.z() / voxel_size_))
    };
}

void VoxelMap::insert(
    const PointCloud& cloud
) {
    for (const auto& point : cloud) {
        auto& voxel = voxels_[keyFromPoint(point.position)];

        voxel.sum += point.position;
        voxel.sum_outer +=
            point.position * point.position.transpose();

        ++voxel.count;
    }
}

void VoxelMap::finalize() {
    constexpr std::size_t kMinPoints = 6;

    for (auto& [key, voxel] : voxels_) {
        (void)key;

        voxel.surfel = {};

        if (voxel.count < kMinPoints) {
            continue;
        }

        const double n = static_cast<double>(voxel.count);

        const Vec3 mean = voxel.sum / n;

        Mat3 covariance =
            voxel.sum_outer / n -
            mean * mean.transpose();

        covariance =
            0.5 * (covariance + covariance.transpose());

        Eigen::SelfAdjointEigenSolver<Mat3> solver(covariance);

        if (solver.info() != Eigen::Success) {
            continue;
        }

        const auto eigenvalues = solver.eigenvalues();
        const auto eigenvectors = solver.eigenvectors();

        const double l0 = std::max(eigenvalues(0), 0.0);
        const double l1 = std::max(eigenvalues(1), 0.0);
        const double l2 = std::max(eigenvalues(2), 0.0);

        if (l2 < 1e-9) {
            continue;
        }

        const double planarity =
            (l1 - l0) / std::max(l2, 1e-12);

        if (l0 > 0.15 * std::max(l1, 1e-12)) {
            continue;
        }

        Surfel surfel;

        surfel.mean = mean;
        surfel.covariance = covariance;
        surfel.normal = eigenvectors.col(0).normalized();
        surfel.observations = voxel.count;
        surfel.planarity = planarity;
        surfel.valid = true;

        voxel.surfel = surfel;
    }
}

std::optional<Surfel> VoxelMap::findBestSurfel(
    const Vec3& point_world,
    const double max_plane_distance
) const {
    const auto center = keyFromPoint(point_world);

    const Surfel* best = nullptr;

    double best_score =
        std::numeric_limits<double>::infinity();

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const VoxelKey key {
                    center.x + dx,
                    center.y + dy,
                    center.z + dz
                };

                const auto it = voxels_.find(key);

                if (it == voxels_.end()) {
                    continue;
                }

                const Surfel& surfel = it->second.surfel;

                if (!surfel.valid) {
                    continue;
                }

                const double plane_distance =
                    std::abs(
                        surfel.normal.dot(
                            point_world - surfel.mean
                        )
                    );

                if (plane_distance > max_plane_distance) {
                    continue;
                }

                const double center_distance =
                    (point_world - surfel.mean).norm();

                const double score =
                    plane_distance +
                    0.05 * center_distance;

                if (score < best_score) {
                    best_score = score;
                    best = &surfel;
                }
            }
        }
    }

    if (best == nullptr) {
        return std::nullopt;
    }

    return *best;
}

std::size_t VoxelMap::voxelCount() const noexcept {
    return voxels_.size();
}

double VoxelMap::voxelSize() const noexcept {
    return voxel_size_;
}

}  // namespace our_lio
