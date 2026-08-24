# Our-LIO

**Research LiDAR–inertial odometry prototype with a tightly coupled ESKF, surfel/voxel mapping, degeneracy protection, and stability-aware map fusion.**

[English](README.md) · [Русский](README.ru.md)

`C++20` · `Eigen` · `LiDAR` · `IMU` · `ESKF` · `Point-to-plane` · `Surfel map` · `ROS 2 (optional)`

> Status: active research / engineering prototype. Our-LIO is an odometry and mapping research project, not a complete production SLAM stack.

## Why this project exists

Our-LIO is a from-scratch exploration of a LiDAR–inertial estimation pipeline. The project started from geometric point-to-plane registration and progressively added IMU propagation, scan deskew, an error-state Kalman filter, tightly coupled LiDAR updates, observability/degeneracy handling, temporal stability analysis, and persistent-map protection.

The main goal is to keep the estimator understandable and experimentally controllable: individual components have focused tests, ablation benchmarks, and explicit integration boundaries.

## Pipeline

```text
LiDAR points                         IMU measurements
     |                                      |
     |                                      v
     |                              IMU propagation
     |                                      |
     +-------------> scan deskew <----------+
                         |
                         v
                  predicted state
                         |
                         v
               voxel / surfel map
                         |
                         v
             point-to-plane association
                         |
                         v
             tightly coupled ESKF update
                         |
              +----------+-----------+
              |                      |
              v                      v
           odometry          observability / stability
                                     |
                                     v
                         stability-aware map fusion
                                     |
                                     v
                              persistent map
```

## Implemented components

### LiDAR and motion handling

- point-to-plane registration;
- pose history and interpolation;
- LiDAR scan deskew;
- voxel/surfel map representation and association.

### Inertial estimation

- deterministic IMU propagation;
- rotation and acceleration integration tests;
- error-state filter;
- ESKF-based LiDAR–inertial odometry;
- raw point-to-plane ESKF measurement update;
- tightly coupled LIO sequence estimator.

### Robustness and map stability

- geometry observability analysis;
- corridor / degenerate-geometry tests;
- degeneracy protection;
- temporal surfel stability;
- stability-aware measurements and map updates;
- persistent-map protection;
- candidate geometry / candidate voxel staging;
- protection against transient innovation corrupting established map geometry.

### Integration and evaluation

- ROS 2 input probe;
- ROS 2 LIO runner;
- odometry → TF bridge;
- map/stability visualization support;
- synthetic regression tests;
- real-data benchmark helpers;
- component and map-fusion ablation benchmarks;
- analysis scripts for persistent geometry and map coverage.

The native core intentionally remains independent of ROS 2. ROS support is an optional build layer.

## Repository layout

```text
include/our_lio/       public C++ interfaces
src/
  estimation/          LIO, ESKF and measurement updates
  imu/                 IMU propagation
  lidar/               deskew
  map/                 voxel/surfel map and candidate geometry
  motion/              pose history
  registration/        geometric registration
  stability/           temporal stability and persistence

tests/                 unit, sequence, integration and ablation tests
tools/analysis/         offline map / benchmark analysis
tools/ros2/             optional ROS 2 integration tools
```

## Build

### Core

Requirements:

- CMake >= 3.20
- C++20 compiler
- Eigen3

```bash
git clone https://github.com/CactysFedya/our-lio.git
cd our-lio

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Optional ROS 2 integration

The core does not require ROS 2. To build the integration tools, provide a ROS 2 environment with `ament_cmake`, `rclcpp`, `sensor_msgs`, `nav_msgs`, `geometry_msgs`, and `tf2_ros`, then enable:

```bash
cmake -S . -B build-ros2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DOUR_LIO_BUILD_ROS2=ON

cmake --build build-ros2 -j
```

## Test coverage

The repository contains focused tests for the main development stages, including:

- registration;
- IMU propagation / rotation / acceleration;
- pose history and deskew;
- LIO integration and sequential odometry;
- error-state filtering;
- ESKF LIO;
- point-to-plane ESKF updates;
- tightly coupled LIO;
- geometry observability and uncertainty;
- degeneracy protection;
- temporal stability;
- stability-aware measurement and map fusion;
- persistent-map behavior;
- candidate/new-static-geometry handling;
- map snapshots and integration.

Several A/B and ablation benchmark executables are also kept in the repository because the project is developed as an experimental system rather than only as a final black-box implementation.

## Design principles

1. **Estimator core first.** ROS 2 is an adapter layer, not a dependency of `our_lio_core`.
2. **Tightly coupled estimation.** LiDAR residuals update the error-state estimator rather than being treated only as a post-hoc pose correction.
3. **Explicit observability.** Weak geometry and corridor-like degeneracy are modeled as estimator concerns.
4. **Persistent-map safety.** New or unstable geometry should not immediately obtain the same authority as established structure.
5. **Testable stages.** Major estimator and mapping mechanisms are exercised independently before full-sequence integration.

## Research direction

The current project focuses on local LiDAR–inertial odometry and stable map construction. Natural extensions include longer real-world evaluation, improved calibration/noise modeling, global constraints, GNSS/RTK integration, loop/global optimization where needed, and deployment-oriented profiling.

## What this project is not

Our-LIO currently does **not** claim to be a complete SLAM product. In particular, the repository does not present loop closure, a global pose graph, GNSS/RTK fusion, or long-term multi-session mapping as finished features.

That boundary is intentional: the repository focuses on the estimator, local geometry, robustness, and persistent-map behavior.

## Version

The CMake project currently identifies itself as `0.1.0`.

## License

A public software license has not yet been selected for this repository. Until one is added, the source code remains copyrighted by its author and normal open-source redistribution rights are not granted automatically.
