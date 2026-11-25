#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace our_lio;
void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}
} // namespace

int main() try {
  VoxelMap map(2., FinalizeMode::dirty, PlaneValidity::rank);
  PointCloud patch;
  for (int i = 1; i < 8; ++i)
    for (int j = 1; j < 8; ++j)
      patch.push_back({Vec3(.1 * i, .1 * j, .6), 0});
  map.insert(patch);
  map.finalize();
  PointToPlaneMeasurementOptions opts;
  const PointCloud query{{Vec3(.6, .4, .61), 0}};
  auto variance = [&] {
    const auto system =
        PointToPlaneMeasurement::linearize(query, map, {}, opts);
    require(system.correspondences == 1, "missing well-conditioned plane");
    return 1. / system.normal_matrix(5, 5);
  };
  const double r = opts.measurement_std * opts.measurement_std;
  require(std::abs(variance() - r) < 1e-14, "legacy variance");
  opts.use_plane_center_covariance = true;
  require(std::abs(variance() - r * (1. + 1. / 49.)) < 1e-14,
          "centroid uncertainty");
  opts.use_plane_normal_covariance = true;
  const double tangent = .2 * .2;
  const double lambda = .04;
  require(std::abs(variance() -
                   r * (1. + 1. / 49. + tangent / (lambda * 49.))) < 1e-14,
          "normal uncertainty and support");
  opts.use_plane_center_covariance = opts.use_plane_normal_covariance = false;
  opts.use_polar_noise = true;
  const auto &q = query.front().position;
  const double c2 = q.z() * q.z() / q.squaredNorm();
  const double expected = r * c2 + q.squaredNorm() * 1e-6 * (1. - c2);
  require(std::abs(variance() - expected) < 1e-14, "radial and angular noise");
  std::cout << "PASS LiDAR projection, center and normal uncertainty\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
