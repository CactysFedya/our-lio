#include "our_lio/estimation/point_to_plane_measurement.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() try {
  using namespace our_lio;
  VoxelMap map(1., FinalizeMode::dirty, PlaneValidity::rank);
  PointCloud patch;
  for (int i = 1; i < 8; ++i)
    for (int j = 1; j < 8; ++j)
      patch.push_back({Vec3(.1 * i, .1 * j, .6), 0});
  map.insert(patch);
  map.finalize();
  PointCloud scan;
  Eigen::Matrix<double, 4, 6> j;
  Eigen::Vector4d residual;
  for (int i = 0; i < 4; ++i) {
    const Vec3 point(.3 + i * .1, .4, .61 + i * .006);
    scan.push_back({point, 0});
    j.row(i) << .4, -point.x(), 0., 0., 0., 1.;
    residual(i) = point.z() - .6;
  }
  PointToPlaneMeasurementOptions opts;
  const double variance = opts.measurement_std * opts.measurement_std;
  const double tau = opts.map_point_std_m * opts.map_point_std_m / patch.size();
  const Eigen::Matrix4d covariance =
      variance * Eigen::Matrix4d::Identity() + tau * Eigen::Matrix4d::Ones();
  opts.correlation = CorrelationMode::block;
  const auto measured = PointToPlaneMeasurement::linearize(scan, map, {}, opts);
  if (!measured.normal_matrix.topLeftCorner<6, 6>().isApprox(
          j.transpose() * covariance.ldlt().solve(j), 1e-12) ||
      !measured.gradient.head<6>().isApprox(
          j.transpose() * covariance.ldlt().solve(residual), 1e-12))
    throw std::runtime_error("Woodbury differs from dense reference");
  opts.use_plane_center_covariance = true;
  const auto no_double_count =
      PointToPlaneMeasurement::linearize(scan, map, {}, opts);
  if (!measured.normal_matrix.isApprox(no_double_count.normal_matrix, 1e-14))
    throw std::runtime_error("center uncertainty included twice");
  for (auto kind :
       {CorrelationMode::effective_count, CorrelationMode::group_mean}) {
    opts.correlation = kind;
    const auto model = PointToPlaneMeasurement::linearize(scan, map, {}, opts);
    if (std::abs(model.normal_matrix(5, 5) - measured.normal_matrix(5, 5)) >
        1e-9)
      throw std::runtime_error("constant translation mode information changed");
  }
  std::cout << "PASS block whitening, approximations and common center counted "
               "once\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
