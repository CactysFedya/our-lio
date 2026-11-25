#include "our_lio/estimation/point_to_plane_measurement.hpp"
#include "our_lio/map/voxel_map.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using our_lio::FinalizeMode;
using our_lio::PlaneValidity;
using our_lio::PointCloud;
using our_lio::Vec3;
using our_lio::VoxelMap;

void require(bool pass, const char *label) {
  if (!pass)
    throw std::runtime_error(label);
}

PointCloud patch(double step, double noise = 0, double height = .5) {
  PointCloud cloud;
  for (int x = -3; x <= 3; ++x) {
    for (int y = -3; y <= 3; ++y) {
      cloud.push_back({Vec3(.5 + step * x, .5 + step * y,
                            height + ((x + y) % 2 ? noise : -noise)),
                       0});
    }
  }
  return cloud;
}

void check(const PointCloud &input, bool legacy_expected, bool support_expected,
           const char *label) {
  for (auto mode : {FinalizeMode::full, FinalizeMode::dirty}) {
    VoxelMap legacy(1., mode);
    VoxelMap support(1., mode, PlaneValidity::eigensupport);
    for (auto *map : {&legacy, &support}) {
      map->insert(input);
      map->finalize();
      map->finalize();
    }
    require(!legacy.surfelSnapshot().empty() == legacy_expected, label);
    require(!support.surfelSnapshot().empty() == support_expected, label);
  }
}
} // namespace

int main() try {
  const auto plane = patch(.085);
  check(plane, true, true, "ideal plane");
  check(patch(.085, .025), true, true, "noisy plane");
  check(patch(.009), true, false, "tiny support");

  PointCloud line;
  for (int i = 1; i <= 8; ++i)
    line.push_back({Vec3(i / 16., .25, .25), 0});
  check(line, true, false, "line");
  check(PointCloud(20, {Vec3(.5, .5, .5), 0}), false, false,
        "identical points");

  auto corner = plane;
  for (const auto &point : plane) {
    corner.push_back({Vec3(.5, point.position.x(), point.position.y()), 0});
  }
  check(corner, false, false, "mixed right angle");

  auto parallel = patch(.085, 0, .44);
  const auto second = patch(.085, 0, .56);
  parallel.insert(parallel.end(), second.begin(), second.end());
  check(parallel, true, false, "mixed parallel surfaces");

  const auto rotation = Eigen::AngleAxisd(.48, Vec3(1., 2., -3.).normalized());
  auto rotated = plane;
  const Vec3 center(.49, .52, .59);
  for (auto &point : rotated)
    point.position = rotation * (point.position - Vec3::Constant(.5)) + center;
  std::reverse(rotated.begin(), rotated.end());
  check(rotated, true, true, "rotation, translation, permutation");
  VoxelMap map(1., FinalizeMode::dirty, PlaneValidity::eigensupport);
  map.insert(rotated);
  map.finalize();
  const auto snap = map.surfelSnapshot();
  require(snap.size() == 1 && std::abs(snap.front().normal.dot(
                                  rotation * Vec3::UnitZ())) > 1 - 1e-12,
          "plane normal");

  std::stringstream bytes;
  map.saveCheckpoint(bytes);
  VoxelMap restored(1., FinalizeMode::full, PlaneValidity::eigensupport);
  restored.loadCheckpoint(bytes);
  require(restored.surfelSnapshot().front().normal == snap.front().normal,
          "checkpoint normal");
  bytes.seekg(0);
  VoxelMap legacy(1.);
  bool rejected = false;
  try {
    legacy.loadCheckpoint(bytes);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected && legacy.voxelCount() == 0,
          "checkpoint criterion mismatch");
  for (const auto mode : {FinalizeMode::full, FinalizeMode::dirty}) {
    VoxelMap exact(1., mode, PlaneValidity::rank);
    auto tilted = line;
    for (auto &p : tilted)
      p.position = rotation * (p.position - Vec3(.3, .25, .25)) + center;
    exact.insert(tilted);
    exact.finalize();
    require(exact.surfelSnapshot().empty(),
            "rotated and translated rank-one line");

    exact.clear();
    exact.insert(patch(.009));
    exact.finalize();
    require(exact.surfelSnapshot().size() == 1, "rank keeps narrow plane");

    exact.clear();
    exact.insert(plane);
    exact.finalize();
    our_lio::PointToPlaneMeasurementOptions options;
    const PointCloud query{{Vec3(.66, .68, .51), 0}};
    const auto base =
        our_lio::PointToPlaneMeasurement::linearize(query, exact, {}, options);
    options.use_soft_plane_geometry = true;
    const auto soft =
        our_lio::PointToPlaneMeasurement::linearize(query, exact, {}, options);
    require(base.correspondences == 1 && soft.correspondences == 1,
            "soft keeps supported plane");
    const auto pca = exact.surfelSnapshot().front();
    const auto eigen =
        Eigen::SelfAdjointEigenSolver<our_lio::Mat3>(pca.covariance)
            .eigenvalues()
            .eval();
    const double gap = eigen[1] - eigen[0];
    const double sigma2 = options.measurement_std * options.measurement_std;
    const Vec3 d = query.front().position - pca.mean;
    const double tangent2 = (d - pca.normal.dot(d) * pca.normal).squaredNorm();
    const double variance =
        sigma2 + tangent2 * sigma2 * eigen[2] / (49 * gap * gap);
    require(std::abs(soft.normal_matrix(5, 5) * variance - 1.) < 1e-10,
            "soft analytical variance");
    require(soft.normal_matrix.trace() < base.normal_matrix.trace(),
            "soft lowers information");

    std::stringstream snapshot;
    exact.saveCheckpoint(snapshot);
    VoxelMap rank_restored(1., FinalizeMode::dirty, PlaneValidity::rank);
    rank_restored.loadCheckpoint(snapshot);
    require(rank_restored.surfelSnapshot().front().normal == pca.normal,
            "rank checkpoint");
  }
  std::cout
      << "PASS eigensupport fixtures, normal, full/dirty and checkpoint\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
