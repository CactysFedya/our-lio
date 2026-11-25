#include "our_lio/common/scan_profile.hpp"
#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main() try {
  using namespace our_lio;
  VoxelMap m(1., FinalizeMode::dirty, PlaneValidity::rank);
  PointCloud points;
  for (int x = 1; x < 8; ++x)
    for (int y = 1; y < 8; ++y)
      points.push_back({Vec3(.1 * x, .1 * y, .4), 0});
  m.insert(points);
  m.finalize();
  auto scan = points;
  for (auto &p : scan)
    p.position.z() += .01;
  PointToPlaneMeasurementOptions options;
  options.observability = ObservabilityMode::scaled_project;
  ScanProfile profile;
  profile.surface_information = true;
  ScanProfileScope scope(&profile);
  const Mat6 prior = Mat6::Identity() * .01;
  auto result =
      PointToPlaneMeasurement::linearize(scan, m, {}, options, &prior);
  for (int k : {2, 3, 4})
    if (result.normal_matrix.row(k).norm() > 1e-9 ||
        std::abs(result.gradient(k)) > 1e-9)
      throw std::runtime_error("spurious yaw or along-plane correction");
  if (result.observable_directions != 3 || profile.surface_terms.size() != 1 ||
      !profile.surface_terms[0].information.isApprox(result.pose_information,
                                                     1e-13) ||
      result.prior_whitened_information[5] <= 1.)
    throw std::runtime_error("wrong rank or surface information");
  std::cout << "PASS floor nullspace, scaled projection and information "
               "contributions\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
