#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <iostream>
#include <stdexcept>

namespace {
using namespace our_lio;

void require(bool satisfied, const char *label) {
  if (!satisfied)
    throw std::runtime_error(label);
}

PointCloud plane(double z) {
  PointCloud points;
  for (int x = 1; x <= 7; ++x) {
    for (int y = 1; y <= 7; ++y)
      points.push_back({Vec3(.1 * x, .1 * y, z), 0});
  }
  return points;
}
} // namespace

int main() try {
  VoxelMap map(1., FinalizeMode::dirty, PlaneValidity::rank);
  map.insert(plane(.2));
  map.finalize();
  const PointCloud outside{{Vec3(1.3, .4, .21), 0}};
  const PointCloud inside{{Vec3(.4, .4, .21), 0}};
  PointToPlaneMeasurementOptions options;
  auto match = [&](const PointCloud &q, const Mat6 *prior = nullptr) {
    return PointToPlaneMeasurement::linearize(q, map, {}, options, prior)
        .correspondences;
  };
  require(match(outside) == 1, "legacy permits extrapolation");
  options.gate_tangent_support = true;
  require(match(outside) == 0 && match(inside) == 1,
          "tangent support handling");

  options = {};
  options.rank_normalized_innovation = true;
  const Mat6 prior = .0001 * Mat6::Identity();
  require(match(inside, &prior) == 1, "consistent normalized innovation");
  require(match({{Vec3(.4, .4, .39), 0}}, &prior) == 0,
          "implausible normalized innovation");

  map.clear();
  map.insert(plane(.9));
  map.insert(plane(1.1));
  map.finalize();
  const PointCloud midway{{Vec3(.4, .4, 1.), 0}};
  options = {};
  require(match(midway) == 1, "legacy matches two-layer ambiguity");
  options.reject_ambiguous_planes = true;
  const Mat6 uncertain = .03 * Mat6::Identity();
  require(match(midway, &uncertain) == 0,
          "reject equal candidates on distinct layers");
  require(match({{Vec3(.4, .4, .9), 0}}, &prior) == 1, "retain resolved layer");
  std::cout << "PASS support, innovation and ambiguous layers\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
