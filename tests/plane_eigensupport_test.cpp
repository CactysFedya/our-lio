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
  std::cout
      << "PASS eigensupport fixtures, normal, full/dirty and checkpoint\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
