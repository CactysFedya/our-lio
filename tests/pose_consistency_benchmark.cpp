#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include "our_lio/common/scan_profile.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using our_lio::ErrorStateFilter;
using our_lio::FinalizeMode;
using our_lio::ImuSample;
using our_lio::ImuState;
using our_lio::Mat3;
using our_lio::Mat6;
using our_lio::PointCloud;
using our_lio::Pose;
using our_lio::TightlyCoupledLioOdometry;
using our_lio::TightlyCoupledLioOptions;
using our_lio::Vec3;
using Vec6 = Eigen::Matrix<double, 6, 1>;

constexpr std::uint64_t kStep = 5'000'000;
constexpr std::uint64_t kScan = 20 * kStep;
constexpr double kDt = .005;
constexpr double kLidarStd = .02;
constexpr double kFloor = .137;
const Vec3 kVelocity(.55, .03, 0);

Mat3 expRotation(const Vec3 &v) {
  const double angle = v.norm();
  return angle == 0 ? Mat3::Identity()
                    : Eigen::AngleAxisd(angle, v / angle).toRotationMatrix();
}

Vec3 logRotation(const Mat3 &r) {
  const Eigen::AngleAxisd angle(r);
  return angle.axis() * angle.angle();
}

Vec6 poseError(const Pose &estimate, const Pose &truth,
               std::uint64_t estimate_stamp, std::uint64_t truth_stamp) {
  if (estimate_stamp != truth_stamp) {
    throw std::runtime_error("Pose and truth stamps differ");
  }
  Vec6 error;
  error << logRotation(estimate.rotation.transpose() * truth.rotation),
      truth.translation - estimate.translation;
  return error;
}

template <int N>
double quadratic(const Eigen::Matrix<double, N, 1> &error,
                 const Eigen::Matrix<double, N, N> &covariance) {
  if (!error.allFinite() || !covariance.allFinite() ||
      !covariance.isApprox(covariance.transpose(), 1e-10)) {
    throw std::runtime_error("Non-finite or asymmetric error/covariance");
  }
  const Eigen::LLT<Eigen::Matrix<double, N, N>> chol(covariance);
  if (chol.info() != Eigen::Success) {
    throw std::runtime_error("Covariance is not SPD");
  }
  return chol.matrixL().solve(error).squaredNorm();
}

Vec3 nees(const Vec6 &e, const Mat6 &p) {
  return {quadratic<3>(e.head<3>(), p.topLeftCorner<3, 3>()),
          quadratic<3>(e.tail<3>(), p.bottomRightCorner<3, 3>()),
          quadratic<6>(e, p)};
}

struct Random {
  std::mt19937_64 engine;
  std::normal_distribution<double> normal;
  explicit Random(std::uint64_t seed) : engine(seed) {}
  double scalar() { return normal(engine); }
  Vec3 vector() {
    const double x = scalar();
    const double y = scalar();
    return {x, y, scalar()};
  }
};

void selfTest() {
  Pose estimate;
  estimate.rotation = expRotation({.19, .2, -.3});
  estimate.translation = {4, -2, 1};
  Mat6 l = Mat6::Identity() * .05;
  l(3, 0) = .031;
  l(5, 1) = -.025;
  l(2, 1) = .02;
  const Mat6 p = l * l.transpose();
  const Mat3 q = expRotation({.4, -.22, .31});
  const Vec3 t(19, 20, 30);
  Mat6 frame = Mat6::Identity();
  frame.bottomRightCorner<3, 3>() = q;
  auto reframe = [&](Pose x) {
    x.rotation = q * x.rotation;
    x.translation = q * x.translation + t;
    return x;
  };

  Random rng(90210);
  Vec3 averages = Vec3::Zero();
  for (int i = 0; i < 6000; ++i) {
    Vec6 z;
    for (auto &value : z)
      value = rng.scalar();
    const Vec6 e = l * z;
    Pose truth;
    truth.rotation = estimate.rotation * expRotation(e.head<3>());
    truth.translation = estimate.translation + e.tail<3>();
    const auto measured = poseError(estimate, truth, 7, 7);
    const Vec3 values = nees(measured, p);
    if (!measured.isApprox(e, 1e-11) ||
        std::abs(values.z() - z.squaredNorm()) > 1e-9 ||
        !values.isApprox(
            nees(poseError(reframe(estimate), reframe(truth), 7, 7),
                 frame * p * frame.transpose()),
            1e-11)) {
      throw std::runtime_error(
          "Error chart, whitening or frame invariance failed");
    }
    averages += values;
  }
  averages /= 6000;
  if ((averages - Vec3(3, 3, 6)).cwiseAbs().maxCoeff() > .14) {
    throw std::runtime_error("Gaussian NEES control failed");
  }
  auto rejects = [](auto operation) {
    try {
      operation();
    } catch (const std::runtime_error &) {
      return;
    }
    throw std::logic_error("Invalid diagnostic inputs were accepted");
  };
  rejects([&] { poseError(estimate, estimate, 6, 7); });
  rejects([&] { nees(Vec6::Zero(), -p); });
  rejects([&] {
    Mat6 asymmetric = p;
    asymmetric(0, 3) += 1;
    nees(Vec6::Zero(), asymmetric);
  });
  // Инверсия углового знака сохраняет маргиналы, но изменяет полную норму.
  Vec6 signed_error;
  signed_error << .1, -.1, 0, .05, 0, .04;
  const auto correct = nees(signed_error, p);
  signed_error.head<3>() *= -1;
  const auto flipped = nees(signed_error, p);
  if (!correct.head<2>().isApprox(flipped.head<2>()) ||
      std::abs(correct.z() - flipped.z()) < 1) {
    throw std::runtime_error("Cross-covariance sign fixture failed");
  }
  std::cout << "PASS independent Gaussian NEES [rotation, position, pose] "
            << averages.transpose() << " n=6000\n";
}

struct ResearchMotion {
  Vec3 velocity, amplitude, angular_rate, angular_amplitude;
  double frequency, angular_frequency;
  explicit ResearchMotion(std::uint64_t seed) {
    std::mt19937_64 engine(seed ^ 0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> u(-1., 1.);
    velocity = Vec3(.48 + .30*u(engine), .18*u(engine), .035*u(engine));
    amplitude = Vec3(.16*u(engine), .30*u(engine), .08*u(engine));
    angular_rate = Vec3(.035*u(engine), .035*u(engine), .22*u(engine));
    angular_amplitude = Vec3(.12*u(engine), .12*u(engine), .35*u(engine));
    frequency = .45 + .22*u(engine);
    angular_frequency = .7 + .25*u(engine);
  }
  Vec3 position(double t) const {
    return Vec3(.073, -.027, 1.046) + velocity*t +
           amplitude*std::sin(frequency*t);
  }
  Vec3 speed(double t) const {
    return velocity + amplitude*(frequency*std::cos(frequency*t));
  }
  Vec3 acceleration(double t) const {
    return amplitude*(-frequency*frequency*std::sin(frequency*t));
  }
  Mat3 rotation(double t) const {
    return expRotation(Vec3(.06, -.04, .13) + angular_rate*t +
                       angular_amplitude*std::sin(angular_frequency*t));
  }
};

Pose truthAt(std::uint64_t stamp, const ResearchMotion *motion = nullptr) {
  const double seconds = static_cast<double>(stamp) * 1e-9;
  Pose truth;
  if (motion) {
    truth.translation = motion->position(seconds);
    truth.rotation = motion->rotation(seconds);
    return truth;
  }
  truth.translation = kVelocity * seconds + Vec3(.073, -.027, 1.046);
  truth.rotation = expRotation(Vec3(.06, -.04, .13 + .16 * seconds));
  return truth;
}

struct Target {
  Vec3 world;
  Vec3 normal;
  int group;
};

std::vector<Target> environment(std::string_view scenario) {
  std::vector<Target> targets;
  auto add = [&](int axis, double offset, int group) {
    const int first = (axis + 1) % 3;
    const int second = (axis + 2) % 3;
    const auto extent = [&](int coordinate) {
      return coordinate == 0 && scenario == "long" ? 73
             : coordinate == 2                     ? 13
                                                   : 29;
    };
    const auto origin = [&](int coordinate) {
      return coordinate == 0 && scenario == "long" ? -6.893
             : coordinate == 2                     ? .187
                                                   : -2.713;
    };
    for (int i = 0; i < extent(first); ++i) {
      for (int j = 0; j < extent(second); ++j) {
        Vec3 point;
        point[axis] = offset;
        point[first] = origin(first) + .19 * i;
        point[second] = origin(second) + .19 * j;
        Vec3 normal = Vec3::Unit(axis);
        if ((scenario == "oblique" || scenario == "crease") && group == 1) {
          const auto r =
              Eigen::AngleAxisd(scenario == "crease" ? .68 : .4, Vec3::UnitX());
          const Vec3 pivot(0, offset, kFloor);
          point = pivot + r * (point - pivot);
          normal = r * normal;
        }
        if (scenario == "sparse" && (i + 2 * j) % 11 == 0)
          continue;
        targets.push_back({point, normal, group});
      }
    }
  };
  if (scenario != "plane")
    add(1, -2.83, 1);
  if (scenario != "plane" && scenario != "wall" && scenario != "oblique" &&
      scenario != "crease" && scenario != "slide")
    add(1, 2.91, 2);
  if (scenario != "plane" && scenario != "corridor" && scenario != "wall" &&
      scenario != "oblique" && scenario != "sparse" && scenario != "long" &&
      scenario != "crease" && scenario != "slide") {
    add(0, -2.85, 3);
    add(0, 2.93, 4);
  }
  if (scenario == "parallel" || scenario == "microgap")
    add(2, kFloor + (scenario == "microgap" ? .058 : .12), 5);
  // Последняя точка находится на полу и имеет stamp конца скана.
  add(2, kFloor, 0);
  return targets;
}

std::vector<ImuSample> imuSequence(int scans, Random &rng, const ResearchMotion *motion = nullptr) {
  std::vector<ImuSample> samples;
  const Vec3 path_axis(.06, -.04, .13);
  const double eps = 1e-5;
  Vec3 gyro_bias = 1e-4 * rng.vector();
  Vec3 accel_bias = 1e-3 * rng.vector();
  for (int index = 0; index <= scans * 20; ++index) {
    const auto stamp = kStep * static_cast<std::uint64_t>(index);
    const Mat3 r = truthAt(stamp, motion).rotation;
    const Vec3 omega =
        logRotation(
            r.transpose() *
            (motion ? motion->rotation(index*kDt + eps)
                    : expRotation(path_axis + Vec3(0, 0, .16 * (index * kDt + eps))))) /
        eps;
    Vec3 world_accel(0, 0, 9.80665);
    if (motion) world_accel += motion->acceleration(index*kDt);
    const Vec3 specific = r.transpose() * world_accel;
    ImuSample sample;
    sample.timestamp_ns = stamp;
    sample.angular_velocity_rps =
        omega + gyro_bias + (.002 / std::sqrt(kDt)) * rng.vector();
    sample.acceleration_mps2 =
        specific + accel_bias + (.05 / std::sqrt(kDt)) * rng.vector();
    samples.push_back(sample);
    gyro_bias += (1e-4 * std::sqrt(kDt)) * rng.vector();
    accel_bias += (1e-3 * std::sqrt(kDt)) * rng.vector();
  }
  return samples;
}

struct Inputs {
  ImuState initial;
  std::vector<ImuSample> imu;
  std::vector<PointCloud> scans;
  PointCloud world;
  PointCloud surveyed;
  PointCloud first_scan;
};

Inputs generate(std::string_view scenario, std::uint64_t seed, int scans, const ResearchMotion *motion = nullptr) {
  Random initial_rng(seed * 8);
  Random lidar_rng(seed * 8 + 1);
  Random imu_rng(seed * 8 + 2);
  Random shared_rng(seed * 8 + 3);
  Random surveyed_rng(seed * 8 + 4);
  Random first_rng(seed * 8 + 5);
  const auto targets = environment(scenario);
  Inputs data;
  data.initial.pose = truthAt(0, motion);
  data.initial.pose.rotation *= expRotation(.015 * initial_rng.vector());
  data.initial.pose.translation += .035 * initial_rng.vector();
  if (scenario == "offset")
    data.initial.pose.translation += Vec3(.16, .11, .07);
  if (scenario == "slide")
    data.initial.pose.translation += Vec3(.12, .0, .0);
  data.initial.velocity = (motion ? motion->speed(0) : kVelocity) + .025 * initial_rng.vector();
  data.imu = imuSequence(scans, imu_rng, motion);
  for (const auto &target : targets) {
    data.world.push_back({target.world, 0});
    const double ds =
        .012 * surveyed_rng.scalar() + .010 * (target.world.x() + .25);
    data.surveyed.push_back({target.world + ds * target.normal, 0});
    data.first_scan.push_back({truthAt(0, motion).inverse().transform(target.world) +
                                   kLidarStd * first_rng.vector(),
                               0});
  }
  std::array<double, 6> offsets{};
  for (int index = 0; index < scans; ++index) {
    for (auto &offset : offsets) {
      const double rho = scenario == "temporal" && index > 0 ? .9 : 0.;
      offset =
          rho * offset + std::sqrt(1 - rho * rho) * .018 * shared_rng.scalar();
    }
    auto &cloud = data.scans.emplace_back();
    cloud.reserve(targets.size());
    for (std::size_t j = 0; j < targets.size(); ++j) {
      const auto stamp = static_cast<std::uint64_t>(index) * kScan +
                         kScan * j / (targets.size() - 1);
      const auto &target = targets[j];
      const double offset = scenario == "shared" || scenario == "temporal"
                                ? offsets[target.group]
                                : 0.;
      const auto local = truthAt(stamp, motion).inverse().transform(
          target.world + offset * target.normal);
      Vec3 noise = kLidarStd * lidar_rng.vector();
      if (scenario == "polar") {
        const Vec3 ray = local.normalized();
        const Vec3 angular = lidar_rng.vector();
        noise = ray * noise.dot(ray) +
                .001 * local.norm() * (angular - ray * angular.dot(ray));
      }
      cloud.push_back({local + noise, stamp});
    }
  }
  return data;
}

struct GeometryMetrics {
  std::size_t surfels = 0;
  std::size_t correctPairs = 0;
  std::size_t floorSurfels = 0;
  double rmse = 0;
  double thickness = 0;
  std::size_t falseFloorLayerSurfels = 0;
};

GeometryMetrics geometryMetrics(const our_lio::VoxelMap &map,
                                const std::vector<Target> &targets,
                                const our_lio::ScanProfile &profile) {
  std::array<const Target *, 6> planes{};
  for (const auto &target : targets)
    planes[target.group] = &target;
  const auto classify = [&](const Vec3 &point, const Vec3 &normal) {
    int label = -1;
    double best = std::numeric_limits<double>::infinity();
    for (const auto *plane : planes) {
      if (!plane || std::abs(plane->normal.dot(normal)) < .9)
        continue;
      const double distance = std::abs(plane->normal.dot(point - plane->world));
      if (distance < best) {
        best = distance;
        label = plane->group;
      }
    }
    return std::pair{label, best};
  };
  GeometryMetrics out;
  for (const auto &pair : profile.fixed_pairs) {
    const auto [label, distance] = classify(pair.center, pair.normal);
    if (label == targets.at(pair.point_index).group && distance < .15)
      ++out.correctPairs;
  }

  std::vector<double> floor_errors;
  double squares = 0.;
  const auto surfels = map.surfelSnapshot();
  out.surfels = surfels.size();
  std::size_t classified = 0;
  for (const auto &surfel : surfels) {
    const auto [label, distance] = classify(surfel.mean, surfel.normal);
    if (label >= 0) {
      ++classified;
      squares += distance * distance;
    }
    const auto &center = surfel.mean;
    if (label == 0 && std::abs(center.x()) < 2. && std::abs(center.y()) < 2. &&
        distance < .30) {
      floor_errors.push_back(center.z() - kFloor);
    }
  }
  out.floorSurfels = floor_errors.size();
  out.rmse = classified ? std::sqrt(squares / classified)
                        : std::numeric_limits<double>::quiet_NaN();
  if (floor_errors.empty()) {
    out.thickness = std::numeric_limits<double>::quiet_NaN();
  } else {
    std::sort(floor_errors.begin(), floor_errors.end());
    const auto last = static_cast<double>(floor_errors.size() - 1);
    out.thickness = floor_errors[static_cast<std::size_t>(.95 * last)] -
                    floor_errors[static_cast<std::size_t>(.05 * last)];
    if (planes[5] == nullptr) {
      for (const double error : floor_errors) {
        // Диагностический счётчик surfel за пределами основной полосы.
        out.falseFloorLayerSurfels += std::abs(error) > .08;
      }
    }
  }
  return out;
}

TightlyCoupledLioOptions makeOptions(std::string_view scenario,
                                     std::string_view map,
                                     std::string_view variant) {
  TightlyCoupledLioOptions opts;
  opts.min_correspondences = 50;
  opts.finalize_mode = variant == "v1" || variant.ends_with("-full")
                           ? FinalizeMode::full
                           : FinalizeMode::dirty;
  const bool c1 = variant == "c1" || variant == "c1-full";
  if (c1)
    opts.plane_validity = our_lio::PlaneValidity::eigensupport;
  const bool c3 = variant.starts_with("it");
  const bool c4 = variant.starts_with("geo");
  const bool grouped = variant.starts_with("group");
  const bool c6 = variant.starts_with("obs");
  const bool c2new = variant.starts_with("recheck");
  const bool rank =
      variant.starts_with("rank") || c3 || c4 || grouped || c6 || c2new;
  if (c2new) {
    opts.lidar_measurement.gate_tangent_support =
        variant.ends_with("-support") || variant.ends_with("-all");
    opts.lidar_measurement.reject_ambiguous_planes =
        variant.ends_with("-ambiguity") || variant.ends_with("-all");
    opts.lidar_measurement.rank_normalized_innovation =
        variant.find("innovation") != std::string_view::npos ||
        variant.ends_with("-all");
    if (variant.starts_with("recheck-it3")) {
      opts.iterated = {3, true};
    } else {
      opts.lidar_measurement.observability =
          variant.starts_with("recheck-projected") ? our_lio::ObservabilityMode::scaled_project
                                                   : our_lio::ObservabilityMode::scaled_report;
    }
  }
  if (c6)
    opts.lidar_measurement.observability =
        variant == "obs-project" ? our_lio::ObservabilityMode::scaled_project
                                 : our_lio::ObservabilityMode::scaled_report;
  if (variant == "group-block")
    opts.lidar_measurement.correlation = our_lio::CorrelationMode::block;
  if (variant == "group-effective" || variant.starts_with("recheck-group"))
    opts.lidar_measurement.correlation =
        our_lio::CorrelationMode::effective_count;
  if (variant == "group-mean")
    opts.lidar_measurement.correlation = our_lio::CorrelationMode::group_mean;
  opts.lidar_measurement.use_polar_noise =
      variant == "geo-polar" || variant == "geo-all" || variant == "geo-it3";
  opts.lidar_measurement.use_plane_center_covariance =
      variant == "geo-center" || variant == "geo-all" || variant == "geo-it3" ||
      variant.starts_with("recheck-geom");
  opts.lidar_measurement.use_plane_normal_covariance =
      variant == "geo-normal" || variant == "geo-all" || variant == "geo-it3" ||
      variant.starts_with("recheck-geom");
  if (variant == "geo-it3")
    opts.iterated.max_iterations = 3;
  if (c3) {
    opts.iterated.max_iterations = static_cast<unsigned>(variant[2] - '0');
    opts.iterated.rematch = variant.ends_with("-rematch");
  }
  if (rank)
    opts.plane_validity = our_lio::PlaneValidity::rank;
  opts.lidar_measurement.use_soft_plane_geometry =
      variant.starts_with("rank-soft");
  const bool b = variant == "b" || c1 || rank;
  opts.checked_correction = opts.reset_covariance = opts.imu_model.midpoint = b;
  opts.imu_model.discretization = b ? our_lio::ImuDiscretization::simpson
                                    : our_lio::ImuDiscretization::legacy;
  opts.frozen_map = map != "live";
  opts.initial_covariance.diagonal() << Vec3::Constant(.015 * .015),
      Vec3::Constant(.035 * .035), Vec3::Constant(.025 * .025),
      Vec3::Constant(1e-8), Vec3::Constant(1e-6);
  if (scenario == "mis-r")
    opts.lidar_measurement.measurement_std = .01;
  if (scenario == "mis-q") {
    opts.eskf_noise.accel_noise_density *= .5;
    opts.eskf_noise.gyro_noise_density *= .5;
  }
  return opts;
}

PointCloud referenceCloud(const Inputs &data, std::string_view map) {
  PointCloud reference = data.first_scan;
  if (map == "oracle" || map == "surveyed") {
    reference = map == "oracle" ? data.world : data.surveyed;
    const auto inverse = data.initial.pose.inverse();
    for (auto &p : reference)
      p.position = inverse.transform(p.position);
  }
  return reference;
}

void run(const Inputs &data, std::string_view scenario, std::uint64_t seed,
         std::string_view map, std::string_view variant) {
  const auto opts = makeOptions(scenario, map, variant);
  TightlyCoupledLioOdometry odometry(opts);
  odometry.initialize(referenceCloud(data, map), data.initial);
  const auto targets = environment(scenario);
  ImuState previous = data.initial;
  const auto truth_start = truthAt(0);
  const Mat3 initial_frame =
      data.initial.pose.rotation * truth_start.rotation.transpose();
  const double yaw = std::atan2(initial_frame(1, 0), initial_frame(0, 0));
  Pose gauge;
  gauge.rotation = expRotation({0, 0, yaw});
  gauge.translation =
      data.initial.pose.translation - gauge.rotation * truth_start.translation;
  for (std::size_t i = 0; i < data.scans.size(); ++i) {
    const auto stamp = (i + 1) * kScan;
    const auto &scan = data.scans[i];
    const auto begin = data.imu.begin() + static_cast<std::ptrdiff_t>(20 * i);
    const std::vector<ImuSample> imu(begin, begin + 21);
    ErrorStateFilter prior(odometry.state(), odometry.covariance(),
                           opts.eskf_noise, opts.imu_model);
    if (odometry.state().timestamp_ns == imu.front().timestamp_ns) {
      for (std::size_t k = 1; k < imu.size(); ++k)
        prior.predict(imu[k - 1], imu[k]);
    }
    our_lio::ScanProfile profile;
    profile.paired_diagnostics = true;
    profile.surface_information =
        variant == "obs-diag" || variant.starts_with("recheck");
    profile.fixed_pairs.reserve(scan.size());
    const auto started = std::chrono::steady_clock::now();
    const auto result = [&] {
      our_lio::ScanProfileScope scope(&profile);
      return odometry.process(scan, imu, stamp);
    }();
    const double latency = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    GeometryMetrics geometry;
    if (result.deskew.cloud.size() == scan.size()) {
      geometry = geometryMetrics(odometry.map(), targets, profile);
    }
    const auto &state = odometry.state();
    const bool aligned = state.timestamp_ns == stamp;
    std::cout << scenario << ',' << seed << ',' << map << ',' << variant << ','
              << i + 1 << ',' << stamp << ',' << state.timestamp_ns << ','
              << result.success << ','
              << static_cast<int>(result.correction_status) << ','
              << result.lidar_linearization.correspondences << ',' << latency
              << ',' << odometry.map().voxelCount() << ',' << geometry.surfels
              << ',' << geometry.correctPairs << ',' << geometry.floorSurfels
              << ',' << geometry.rmse << ',' << geometry.thickness << ','
              << geometry.falseFloorLayerSurfels << ','
              << result.iteration_report.steps << ','
              << result.iteration_report.rematches << ','
              << result.iteration_report.rejected_rematches << ','
              << result.iteration_report.cost_initial << ','
              << result.iteration_report.cost_final << ','
              << result.lidar_linearization.characteristic_lever_m << ','
              << result.lidar_linearization.observable_directions << ','
              << result.lidar_linearization.pose_information_eigenvalues[0]
              << ','
              << result.lidar_linearization.pose_information_eigenvalues[5]
              << ',' << result.lidar_linearization.prior_whitened_information[0]
              << ',' << result.lidar_linearization.prior_whitened_information[5]
              << ',' << profile.surface_terms.size();
    const auto &h = result.lidar_linearization.pose_information;
    double peak_x = 0., peak_y = 0., peak_z = 0.;
    for (const auto &surface : profile.surface_terms) {
      peak_x = std::max(peak_x, surface.information(3, 3));
      peak_y = std::max(peak_y, surface.information(4, 4));
      peak_z = std::max(peak_z, surface.information(5, 5));
    }
    std::cout << ',' << h(3, 3) << ',' << h(4, 4) << ',' << h(5, 5) << ','
              << peak_x << ',' << peak_y << ',' << peak_z;
    if (!aligned) {
      previous = state;
      std::cout << ",,,,,,,,,,,,,,\n";
      continue;
    }
    const auto truth = truthAt(stamp);
    const auto e = poseError(state.pose, truth, state.timestamp_ns, stamp);
    const double gauge_position =
        (state.pose.translation - gauge.transform(truth.translation)).norm();
    const double gauge_rotation = logRotation(state.pose.rotation.transpose() *
                                              gauge.rotation * truth.rotation)
                                      .norm();
    const Mat6 p = odometry.covariance().topLeftCorner<6, 6>();
    const auto n = nees(e, p);
    const auto truth_relative =
        truthAt(stamp - kScan).inverse().transform(truthAt(stamp).translation);
    const double rpe_p =
        (previous.pose.inverse().transform(state.pose.translation) -
         truth_relative)
            .norm();
    const Mat3 relative =
        previous.pose.rotation.transpose() * state.pose.rotation;
    const Mat3 truth_r =
        truthAt(stamp - kScan).rotation.transpose() * truthAt(stamp).rotation;
    const double rpe_r = logRotation(relative.transpose() * truth_r).norm();
    std::cout << ',' << e.tail<3>().norm() << ',' << e.head<3>().norm() << ',';
    if (previous.timestamp_ns == stamp - kScan)
      std::cout << rpe_p << ',' << rpe_r;
    else
      std::cout << ',';
    std::cout << ',' << n.y() << ',' << n.x() << ',' << n.z() << ','
              << p.bottomRightCorner<3, 3>().trace() << ','
              << p.topLeftCorner<3, 3>().trace() << ',';
    if (prior.state().timestamp_ns == stamp) {
      const auto &pose = prior.state().pose;
      const auto &point = scan.back().position;
      Vec6 j;
      j.head<3>() = point.cross(pose.rotation.transpose() * Vec3::UnitZ());
      j.tail<3>() = Vec3::UnitZ();
      const double r = pose.transform(point).z() - kFloor;
      double r_sensor = std::pow(opts.lidar_measurement.measurement_std, 2);
      if (opts.lidar_measurement.use_polar_noise) {
        const double cos2 = std::pow(
            point.normalized().dot(pose.rotation.transpose() * Vec3::UnitZ()),
            2);
        r_sensor =
            r_sensor * cos2 +
            std::pow(opts.lidar_measurement.lidar_angle_std_rad * point.norm(),
                     2) *
                (1. - cos2);
      }
      const double s =
          j.dot(prior.covariance().topLeftCorner<6, 6>() * j) + r_sensor;
      if (s > 0 && std::isfinite(s))
        std::cout << r * r / s << ',' << r << ',' << s;
      else
        std::cout << ",,";
    } else {
      std::cout << ",,";
    }
    std::cout << ',' << gauge_position << ',' << gauge_rotation << '\n';
    previous = state;
  }
}

// Research-only export. No changes to the estimator or normal benchmark.
void neuralExport(std::string_view scenario, int seed, int scans, bool varied,
                  std::string_view variant, bool diagnostics,
                  std::string_view init_mode) {
  const ResearchMotion profile(static_cast<std::uint64_t>(seed));
  const ResearchMotion *motion = varied ? &profile : nullptr;
  auto data = generate(scenario, static_cast<std::uint64_t>(seed), scans, motion);
  // Truth-assisted initialization for causal ablation only; no truth
  // is supplied to the estimator after initialization.
  if (init_mode == "orientation" || init_mode == "both")
    data.initial.pose.rotation = truthAt(0, motion).rotation;
  if (init_mode == "velocity" || init_mode == "both")
    data.initial.velocity = motion ? motion->speed(0.) : kVelocity;
  // Keep the initial pose, map and velocity unchanged. Gravity lives in
  // the estimator's world frame, which need not be gravity-aligned.
  if (init_mode == "gravity-oracle") {
    data.initial.gravity = data.initial.pose.rotation *
        truthAt(0, motion).rotation.transpose() * Vec3(0.,0.,-9.80665);
  }
  if (init_mode == "gravity-static") {
    // Separate simulated, known-stationary calibration at the starting
    // attitude, NOT a contiguous stop-to-motion trajectory. Match the
    // initial accel bias of imuSequence; use independent white noise.
    Random bias_rng(static_cast<std::uint64_t>(seed)*8+2);
    const Vec3 unused_gyro_bias = 1e-4*bias_rng.vector();
    (void)unused_gyro_bias;
    const Vec3 accel_bias = 1e-3*bias_rng.vector();
    Random calibration_rng(static_cast<std::uint64_t>(seed)*8+6);
    const Vec3 specific = truthAt(0, motion).rotation.transpose()*Vec3(0.,0.,9.80665);
    Vec3 mean = Vec3::Zero();
    for (int k=0;k<400;++k)
      mean += specific + accel_bias + (.05/std::sqrt(kDt))*calibration_rng.vector();
    mean /= 400.;
    if (!mean.allFinite() || mean.norm()<1e-9)
      throw std::runtime_error("Invalid stationary acceleration average");
    data.initial.gravity = -9.80665 * data.initial.pose.rotation * mean.normalized();
  }
  const auto opts = makeOptions(scenario, "live", variant);
  TightlyCoupledLioOdometry odometry(opts);
  odometry.initialize(referenceCloud(data, "live"), data.initial);
  const Pose start_est = odometry.state().pose;
  const Pose start_truth = truthAt(0, motion);
  ErrorStateFilter imu_only(odometry.state(), odometry.covariance(),
                            opts.eskf_noise, opts.imu_model);
  const auto emit = [](const Vec3 &v) {
    for (int k = 0; k < 3; ++k) std::cout << ',' << v[k];
  };
  for (std::size_t i = 0; i < data.scans.size(); ++i) {
    const auto stamp = (i + 1) * kScan;
    const ImuState previous = odometry.state();
    const auto begin = data.imu.begin() + static_cast<std::ptrdiff_t>(20 * i);
    const std::vector<ImuSample> imu(begin, begin + 21);
    Vec3 a = Vec3::Zero(), w = Vec3::Zero();
    for (const auto &sample : imu) {
      a += sample.acceleration_mps2;
      w += sample.angular_velocity_rps;
    }
    a /= static_cast<double>(imu.size());
    w /= static_cast<double>(imu.size());
    Vec3 av = Vec3::Zero(), wv = Vec3::Zero();
    for (const auto &sample : imu) {
      av += (sample.acceleration_mps2 - a).cwiseAbs2();
      wv += (sample.angular_velocity_rps - w).cwiseAbs2();
    }
    av = (av / static_cast<double>(imu.size())).cwiseSqrt();
    wv = (wv / static_cast<double>(imu.size())).cwiseSqrt();
    ErrorStateFilter prior(previous, odometry.covariance(),
                           opts.eskf_noise, opts.imu_model);
    if (diagnostics) {
      if (previous.timestamp_ns == imu.front().timestamp_ns)
        for (std::size_t k=1; k<imu.size(); ++k)
          prior.predict(imu[k-1], imu[k]);
      if (imu_only.state().timestamp_ns == imu.front().timestamp_ns)
        for (std::size_t k=1; k<imu.size(); ++k)
          imu_only.predict(imu[k-1], imu[k]);
    }
    const auto result = odometry.process(data.scans[i], imu, stamp);
    const auto &state = odometry.state();
    const Mat3 re = previous.pose.rotation.transpose() * state.pose.rotation;
    const Vec3 te = previous.pose.rotation.transpose() *
                    (state.pose.translation - previous.pose.translation);
    const Vec3 er = logRotation(re);
    const auto &lin = result.lidar_linearization;
    const auto &cov = odometry.covariance();
    const bool valid = result.success && previous.timestamp_ns == stamp - kScan &&
        state.timestamp_ns == stamp && er.allFinite() && te.allFinite() &&
        a.allFinite() && w.allFinite() && av.allFinite() && wv.allFinite() &&
        state.gyro_bias.allFinite() && state.accel_bias.allFinite() &&
        cov.allFinite() && lin.pose_information_eigenvalues.allFinite();
    std::cout << scenario << ',' << seed << ',' << i + 1 << ',' << stamp
              << ',' << state.timestamp_ns << ',' << valid
              << ',' << static_cast<int>(result.correction_status);
    emit(a); emit(w); emit(av); emit(wv); emit(te); emit(er);
    emit(state.gyro_bias); emit(state.accel_bias);
    std::cout << ',' << lin.correspondences
              << ',' << lin.observable_directions
              << ',' << lin.pose_information_eigenvalues[0]
              << ',' << lin.pose_information_eigenvalues[5];
    for (int k = 0; k < 6; ++k) std::cout << ',' << cov(k,k);
    if (valid) {
      const Pose t0 = truthAt(stamp - kScan, motion), t1 = truthAt(stamp, motion);
      const Mat3 rg = t0.rotation.transpose() * t1.rotation;
      const Vec3 tg = t0.rotation.transpose() * (t1.translation - t0.translation);
      // Right correction E = D_est^-1 * D_gt, tangent [rho, phi].
      const Vec3 phi = logRotation(re.transpose() * rg);
      const Vec3 trans = re.transpose() * (tg - te);
      const double theta = phi.norm();
      const double c = theta < 1e-4 ? 1.0/12.0 + theta*theta/720.0
          : (1.0 - 0.5*theta/std::tan(0.5*theta))/(theta*theta);
      const Vec3 rho = trans - 0.5*phi.cross(trans) +
                       c*phi.cross(phi.cross(trans));
      emit(rho); emit(phi);
    } else {
      std::cout << ",,,,,,";
    }
    if (diagnostics) {
      // Fixed common start pose, exactly as in the offline composition.
      // Score aligned prediction-only states as well as accepted updates.
      std::cout << ',' << variant;
      const Pose gt = truthAt(stamp, motion);
      const Pose gt_prev = truthAt(stamp - kScan, motion);
      if (state.timestamp_ns == stamp && state.pose.translation.allFinite() &&
          state.pose.rotation.allFinite()) {
        const Vec3 ep = start_est.rotation.transpose() *
                        (state.pose.translation - start_est.translation);
        const Vec3 gp = start_truth.rotation.transpose() *
                        (gt.translation - start_truth.translation);
        const Mat3 eR = start_est.rotation.transpose() * state.pose.rotation;
        const Mat3 gR = start_truth.rotation.transpose() * gt.rotation;
        std::cout << ',' << (ep-gp).norm() << ','
                  << logRotation(eR.transpose()*gR).norm();
      } else {
        std::cout << ",,";
      }
      std::cout << ',' << (gt.translation-gt_prev.translation).norm()
                << ',' << lin.mean_absolute_residual
                << ',' << lin.characteristic_lever_m;
      // Diagnostic information matrix is in the ESKF measurement chart
      // at the predicted pose, not in the right-increment output chart.
      for (int j=0; j<6; ++j)
        for (int k=j; k<6; ++k)
          std::cout << ',' << lin.pose_information(j,k);
      for (int j=0; j<6; ++j)
        for (int k=j; k<6; ++k)
          std::cout << ',' << lin.pose_observability_projector(j,k);
      // Conditional translation information (rotation held fixed).
      // ESKF position error is world-additive; a right translation
      // correction of the current increment is in the current body frame.
      const Mat3 body_tt = state.pose.rotation.transpose() *
          lin.pose_information.bottomRightCorner<3,3>() * state.pose.rotation;
      for (int j=0; j<3; ++j)
        for (int k=j; k<3; ++k)
          std::cout << ',' << body_tt(j,k);
      const auto &ip = prior.state();
      const auto &io = imu_only.state();
      const bool prior_ok = ip.timestamp_ns == stamp &&
          state.timestamp_ns == stamp && ip.pose.translation.allFinite() &&
          previous.velocity.allFinite() && state.pose.rotation.allFinite();
      const double dt = static_cast<double>(kScan)*1e-9;
      std::cout << ',' << prior_ok;
      if (prior_ok) {
        // Right translation shifts, retaining the posterior orientation.
        emit(state.pose.rotation.transpose() *
             (ip.pose.translation-state.pose.translation));
        emit(state.pose.rotation.transpose() *
             (previous.pose.translation+dt*previous.velocity-state.pose.translation));
        emit(previous.pose.rotation.transpose()*previous.velocity);
        emit(state.pose.rotation.transpose()*state.velocity);
      } else {
        for (int k=0;k<12;++k) std::cout << ',';
      }
      const bool imu_ok = io.timestamp_ns == stamp &&
          io.pose.translation.allFinite() && io.pose.rotation.allFinite();
      std::cout << ',' << imu_ok;
      if (imu_ok) {
        const Vec3 ep = start_est.rotation.transpose() *
                        (io.pose.translation-start_est.translation);
        const Vec3 gp = start_truth.rotation.transpose() *
                        (gt.translation-start_truth.translation);
        const Mat3 eR = start_est.rotation.transpose()*io.pose.rotation;
        const Mat3 gR = start_truth.rotation.transpose()*gt.rotation;
        std::cout << ',' << (ep-gp).norm() << ','
                  << logRotation(eR.transpose()*gR).norm();
      } else std::cout << ",,";
      const Vec3 gt_velocity = motion ? motion->speed(static_cast<double>(stamp)*1e-9) : kVelocity;
      const Vec3 estimated_up = state.pose.rotation.transpose()*(-state.gravity.normalized());
      const Vec3 true_up = gt.rotation.transpose()*Vec3::UnitZ();
      const double tilt = std::atan2(estimated_up.cross(true_up).norm(),
                                     estimated_up.dot(true_up));
      std::cout << ',' << init_mode << ','
                << (state.velocity-gt_velocity).norm() << ',' << tilt
                << ',' << (start_est.rotation.transpose()*state.velocity -
                           start_truth.rotation.transpose()*gt_velocity).norm();
    }
    std::cout << '\n';
  }
}

using VoxelKey = std::array<int, 3>;
struct SupportPoints {
  Vec3 low = Vec3::Constant(std::numeric_limits<double>::infinity());
  Vec3 high = -low;
  std::array<std::size_t, 6> labels{};
};

void diagnose(std::string_view scenario, std::string_view mode, int seed,
              std::ostream &scans, std::ostream &rejected) {
  const auto inputs = generate(scenario, seed, 8);
  const auto opts = makeOptions(scenario, mode, "b");
  const auto reference = referenceCloud(inputs, mode);
  const auto targets = environment(scenario);
  TightlyCoupledLioOdometry base(opts);
  base.initialize(reference, inputs.initial);
  our_lio::VoxelMap alternative(opts.voxel_size, FinalizeMode::dirty,
                                our_lio::PlaneValidity::eigensupport);
  our_lio::VoxelMap legacy_snapshot(opts.voxel_size, FinalizeMode::dirty);
  std::map<VoxelKey, SupportPoints> labels;
  auto addCloud = [&](const PointCloud &points, const Pose &pose) {
    PointCloud world;
    for (std::size_t k = 0; k < points.size(); ++k) {
      const Vec3 p = pose.transform(points[k].position);
      const auto key = (p / opts.voxel_size).array().floor().cast<int>().eval();
      auto &support = labels[{key.x(), key.y(), key.z()}];
      support.low = support.low.cwiseMin(p);
      support.high = support.high.cwiseMax(p);
      ++support.labels[targets[k].group];
      world.push_back({p, 0});
    }
    for (auto *map : {&alternative, &legacy_snapshot}) {
      map->insert(world);
      map->finalize();
    }
  };
  addCloud(reference, inputs.initial.pose);
  for (std::size_t i = 0; i < inputs.scans.size(); ++i) {
    const auto begin = inputs.imu.begin() + static_cast<std::ptrdiff_t>(20 * i);
    const std::vector<ImuSample> imu(begin, begin + 21);
    const auto stamp = imu.back().timestamp_ns;
    ErrorStateFilter prior(base.state(), base.covariance(), opts.eskf_noise,
                           opts.imu_model);
    for (std::size_t k = 1; k < imu.size(); ++k)
      prior.predict(imu[k - 1], imu[k]);
    our_lio::ScanProfile old_profile, new_profile;
    old_profile.paired_diagnostics = new_profile.paired_diagnostics = true;
    const auto result = [&] {
      our_lio::ScanProfileScope scope(&old_profile);
      return base.process(inputs.scans[i], imu, stamp);
    }();
    const auto candidate = [&] {
      our_lio::ScanProfileScope scope(&new_profile);
      return our_lio::PointToPlaneMeasurement::linearize(
          result.deskew.cloud, alternative, prior.state().pose,
          opts.lidar_measurement);
    }();
    std::vector<const our_lio::FixedPlanePair *> remapped(targets.size());
    for (const auto &pair : new_profile.fixed_pairs) {
      remapped.at(pair.point_index) = &pair;
    }
    std::map<VoxelKey, std::pair<std::size_t, std::size_t>> lost_voxels;
    std::size_t lost = 0, changed = 0, floor_lost = 0;
    our_lio::Mat15 fixed_info = our_lio::Mat15::Zero();
    our_lio::Vec15 fixed_gradient = our_lio::Vec15::Zero();
    for (const auto &pair : old_profile.fixed_pairs) {
      const auto *mate = remapped.at(pair.point_index);
      if (!mate || mate->voxel != pair.voxel) {
        lost += mate == nullptr;
        changed += mate != nullptr;
        floor_lost += !mate && targets.at(pair.point_index).group == 0;
        auto &counts = lost_voxels[pair.voxel];
        ++counts.first;
        counts.second += mate == nullptr;
      }
      const Vec3 world_query = prior.state().pose.transform(pair.local);
      // Полный перебор того же вокселя отделяет потерю геометрии от rematch.
      const auto surfel =
          alternative.findSurfel({pair.voxel[0], pair.voxel[1], pair.voxel[2]});
      if (!surfel)
        continue;
      our_lio::Vec15 j = our_lio::Vec15::Zero();
      j.head<3>() = pair.local.cross(prior.state().pose.rotation.transpose() *
                                     pair.normal);
      j.segment<3>(3) = pair.normal;
      const double residual = pair.normal.dot(world_query - pair.center);
      const double w =
          std::min(1., .10 / std::max(std::abs(residual), 1e-12)) / (.02 * .02);
      fixed_info.noalias() += w * j * j.transpose();
      fixed_gradient += w * residual * j;
    }
    const auto correction = [&](const auto &info, const auto &gradient) {
      auto filter = prior;
      const auto status = filter.correctChecked(info, gradient, true);
      if (status != our_lio::CorrectionStatus::accepted)
        throw std::runtime_error("Diagnostic counterfactual solve rejected");
      return poseError(prior.state().pose, filter.state().pose, stamp, stamp);
    };
    const auto old_delta = correction(result.lidar_linearization.normal_matrix,
                                      result.lidar_linearization.gradient);
    const auto new_delta =
        correction(candidate.normal_matrix, candidate.gradient);
    const auto fixed_delta = correction(fixed_info, fixed_gradient);
    scans << scenario << ',' << mode << ',' << seed << ',' << i + 1 << ','
          << old_profile.fixed_pairs.size() << ','
          << new_profile.fixed_pairs.size() << ',' << lost << ',' << changed
          << ',' << floor_lost;
    for (const Mat6 &a : {Mat6(result.lidar_linearization.pose_information),
                          Mat6(candidate.pose_information),
                          Mat6(fixed_info.topLeftCorner<6, 6>())}) {
      // Характерное плечо 3 м для сравнения угловых и поступательных
      // направлений.
      Mat6 scale = Mat6::Identity();
      scale.topLeftCorner<3, 3>() /= 3.;
      const auto eig = Eigen::SelfAdjointEigenSolver<Mat6>(scale * a * scale)
                           .eigenvalues()
                           .eval();
      for (double x : a.diagonal())
        scans << ',' << x;
      for (double x : eig)
        scans << ',' << x;
    }
    for (const auto &delta : {old_delta, new_delta, fixed_delta})
      for (double x : delta)
        scans << ',' << x;
    const auto gt = truthAt(stamp);
    const auto error = gt.translation - prior.state().pose.translation;
    for (double x : error)
      scans << ',' << x;
    scans << '\n';
    for (const auto &[key, counts] : lost_voxels) {
      const our_lio::VoxelKey voxel{key[0], key[1], key[2]};
      if (alternative.findSurfel(voxel))
        continue;
      const auto current = legacy_snapshot.findSurfel(voxel);
      if (!current)
        continue;
      const auto &support = labels.at(key);
      const auto eig = Eigen::SelfAdjointEigenSolver<Mat3>(current->covariance)
                           .eigenvalues()
                           .eval();
      rejected << scenario << ',' << mode << ',' << seed << ',' << i + 1;
      for (int x : key)
        rejected << ',' << x;
      for (double x : eig)
        rejected << ',' << x;
      rejected << ',' << std::sqrt(std::max(0., eig[1] * eig[2])) << ','
               << current->observations;
      for (double x : support.high - support.low)
        rejected << ',' << x;
      for (double x : current->normal)
        rejected << ',' << x;
      for (auto count : support.labels)
        rejected << ',' << count;
      rejected << ',' << counts.first << ',' << counts.second << '\n';
    }
    if (mode == "live" && result.success)
      addCloud(result.deskew.cloud, result.corrected_pose);
  }
}

int boundedArg(const char *text, int minimum, int maximum) {
  const std::string_view view(text);
  int number = 0;
  const auto parsed =
      std::from_chars(view.data(), view.data() + view.size(), number);
  if (parsed.ec != std::errc{} || parsed.ptr != view.data() + view.size() ||
      number < minimum || number > maximum) {
    throw std::runtime_error("Invalid count");
  }
  return number;
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
    selfTest();
    return 0;
  }
  if (argc == 4 && std::string_view(argv[1]) == "--diagnose") {
    std::ofstream scans(argv[2]), rejected(argv[3]);
    if (!scans || !rejected)
      throw std::runtime_error("Cannot write diagnostic CSV");
    scans << "scenario,map,seed,scan,old_matches,new_matches,lost,remapped,"
             "lost_floor";
    for (const auto prefix : {"old", "new", "fixed"}) {
      for (int k = 0; k < 6; ++k)
        scans << ',' << prefix << "_info_" << k;
      for (int k = 0; k < 6; ++k)
        scans << ',' << prefix << "_eig_" << k;
    }
    for (const auto prefix : {"old", "new", "fixed"})
      for (int k = 0; k < 6; ++k)
        scans << ',' << prefix << "_delta_" << k;
    scans << ",truth_dx,truth_dy,truth_dz\n" << std::setprecision(17);
    rejected << "scenario,map,seed,scan,x,y,z,l0,l1,l2,area,count,span_x,span_"
                "y,span_z,"
                "nx,ny,nz,floor,y_neg,y_pos,x_neg,x_pos,upper,changed,lost\n"
             << std::setprecision(17);
    for (const auto scenario : {"parallel", "wall"})
      for (const auto map : {"oracle", "surveyed", "self-frozen", "live"})
        for (int seed = 17201; seed < 17213; ++seed)
          diagnose(scenario, map, seed, scans, rejected);
    return scans && rejected ? 0 : 1;
  }
  if ((argc == 5 || argc == 6 || argc == 7) &&
      (std::string_view(argv[1]) == "--neural-data" ||
       std::string_view(argv[1]) == "--neural-varied")) {
    const bool varied = std::string_view(argv[1]) == "--neural-varied";
    const bool diagnostics = argc >= 6;
    const std::string_view variant = diagnostics ? argv[5] : "b";
    const std::string_view init_mode = argc == 7 ? argv[6] : "baseline";
    if (init_mode != "baseline" && init_mode != "orientation" &&
        init_mode != "velocity" && init_mode != "both" &&
        init_mode != "gravity-oracle" && init_mode != "gravity-static")
      throw std::runtime_error("Invalid research initialization mode");
    if (variant != "b" && variant != "rank" &&
        variant != "obs-diag" && variant != "obs-project")
      throw std::runtime_error("Neural export variant must be b, rank, obs-diag or obs-project");
    const int runs = boundedArg(argv[2], 1, 4096);
    const int scans = boundedArg(argv[3], 2, 100);
    const int first = boundedArg(argv[4], 1, 1'000'000);
    std::cout << std::setprecision(17)
              << "scenario,seed,scan,stamp_ns,estimate_stamp_ns,valid,status";
    for (const auto prefix : {"acc_mean", "gyro_mean", "acc_std", "gyro_std",
                              "increment_t", "increment_r", "gyro_bias", "acc_bias"})
      for (const auto axis : {"x", "y", "z"})
        std::cout << ",f_" << prefix << '_' << axis;
    std::cout << ",f_matches,f_observable,f_info_min,f_info_max";
    for (int k = 0; k < 6; ++k) std::cout << ",f_cov_" << k;
    std::cout << ",y_rho_x,y_rho_y,y_rho_z,y_phi_x,y_phi_y,y_phi_z";
    if (diagnostics) {
      std::cout << ",variant,d_position_error_m,d_rotation_error_rad,"
                   "d_truth_step_m,d_mean_abs_residual_m,d_lever_m";
      for (const auto prefix : {"d_info_", "d_projector_"})
        for (int j=0; j<6; ++j)
          for (int k=j; k<6; ++k)
            std::cout << ',' << prefix << j << k;
      for (int j=0; j<3; ++j)
        for (int k=j; k<3; ++k)
          std::cout << ",d_body_tt_" << j << k;
      std::cout << ",d_prior_valid";
      for (const auto prefix : {"d_prior_shift_", "d_cv_shift_",
                                "d_prev_body_vel_", "d_post_body_vel_"})
        for (const auto axis : {"x","y","z"})
          std::cout << ',' << prefix << axis;
      std::cout << ",d_imu_only_valid,d_imu_only_position_error_m,"
                   "d_imu_only_rotation_error_rad,d_init_mode,"
                   "d_world_velocity_error_mps,d_tilt_error_rad,"
                   "d_aligned_velocity_error_mps";
    }
    std::cout << '\n';
    for (const auto scenario : {"iid", "shared", "temporal", "corridor",
                                "plane", "parallel", "wall", "oblique",
                                "sparse", "offset", "polar", "microgap",
                                "crease", "slide", "long"})
      for (int seed = first; seed < first + runs; ++seed)
        neuralExport(scenario, seed, scans, varied, variant, diagnostics, init_mode);
    return 0;
  }
  if (argc < 3 || argc > 4) {
    throw std::runtime_error(
        "Usage: pose_consistency_benchmark RUNS SCANS [FIRST_SEED]");
  }
  const int runs = boundedArg(argv[1], 1, 4096);
  const int scans = boundedArg(argv[2], 2, 100);
  const int first_seed = argc == 4 ? boundedArg(argv[3], 1, 1'000'000) : 13001;
  std::cout
      << std::setprecision(17)
      << "scenario,seed,map,variant,scan,truth_stamp_ns,estimate_stamp_ns,"
         "accepted,status,"
         "matches,latency_ms,voxels,valid_surfels,correct_pairs,floor_surfels,"
         "map_plane_rmse_m,floor_thickness_m,outside_floor_band,"
         "iterations,rematches,rejected_rematches,cost_initial,cost_final,"
         "lever_m,observable,min_info,max_info,min_prior_info,max_prior_info,"
         "surface_count,"
         "info_x,info_y,info_z,peak_surfel_x,peak_surfel_y,peak_surfel_z,"
         "position_m,"
         "rotation_rad,rpe_m,rpe_rad,nees_"
         "position,"
         "nees_rotation,nees_pose,trace_p_position_m2,trace_p_rotation_rad2,"
         "oracle_nis_1d,"
         "oracle_residual_m,oracle_s_m2,gauge_position_m,gauge_rotation_rad\n";
  const std::vector<std::string_view> scenarios =
      first_seed >= 37101
          ? std::vector<std::string_view>{"microgap", "crease", "slide", "long"}
      : first_seed >= 23101
          ? std::vector<std::string_view>{"oblique", "sparse", "offset",
                                          "polar", "long"}
          : std::vector<std::string_view>{"iid",      "shared", "temporal",
                                          "corridor", "plane",  "parallel",
                                          "mis-r",    "mis-q",  "wall"};
  for (const auto scenario : scenarios) {
    for (int seed = first_seed; seed < first_seed + runs; ++seed) {
      const auto inputs =
          generate(scenario, static_cast<std::uint64_t>(seed), scans);
      for (const auto map : {"oracle", "surveyed", "self-frozen", "live"}) {
        for (const auto variant :
             {"v1", "dirty", "b", "rank", "rank-full", "it1", "it3",
              "geo-center", "geo-normal", "group-effective", "obs-diag",
              "obs-project", "recheck-innovation", "recheck-geom-innovation",
              "recheck-it3-innovation"})
          run(inputs, scenario, seed, map, variant);
      }
    }
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
