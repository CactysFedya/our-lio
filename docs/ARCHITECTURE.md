# Our-LIO Architecture

[README](../README.md) · [Русский README](../README.ru.md)

## Scope

Our-LIO separates the estimator core from middleware and visualization. The core is a C++20 library built around Eigen; ROS 2 tools are optional and enabled with `OUR_LIO_BUILD_ROS2`.

## Layered view

```text
+--------------------------------------------------+
| Optional integration                             |
| ROS 2 runner · input probe · odometry/TF bridge  |
+--------------------------------------------------+
| Persistent-map and stability layer               |
| temporal stability · map persistence · candidates|
+--------------------------------------------------+
| Estimation layer                                 |
| ESKF · point-to-plane update · tightly coupled LIO|
+--------------------------------------------------+
| Geometry / motion layer                          |
| registration · voxel/surfel map · deskew         |
+--------------------------------------------------+
| Inertial layer                                   |
| IMU propagation · pose history                   |
+--------------------------------------------------+
```

## Modules

### `src/imu`

IMU propagation used to evolve the motion state between LiDAR updates.

### `src/motion`

Pose history used by scan-motion compensation and interpolation.

### `src/lidar`

LiDAR deskew support.

### `src/registration`

Geometric point-to-plane registration primitives.

### `src/estimation`

Estimator development stages and tightly coupled update path:

- IMU/LIO integration;
- standalone LIO odometry;
- error-state filter;
- ESKF LIO;
- point-to-plane measurement update;
- tightly coupled LIO odometry.

### `src/map`

Voxel/surfel map infrastructure plus candidate/new-geometry staging used by persistence logic.

### `src/stability`

Temporal stability and map-persistence mechanisms used to prevent transient observations from immediately obtaining the same map authority as established structure.

## Runtime concept

```text
IMU stream
   |
   v
state propagation ------------------+
   |                                |
   |                                v
   |                         pose history
   |                                |
   +----------------------------+   |
                                |   |
LiDAR scan --------------------> deskew
                                |
                                v
                       map association
                                |
                                v
                      point-to-plane residuals
                                |
                                v
                        ESKF correction
                                |
                 +--------------+--------------+
                 |                             |
                 v                             v
              odometry                 stability evidence
                                               |
                                               v
                                      persistent-map update
```

## Dependency boundary

`our_lio_core` depends on Eigen but does not require ROS 2.

ROS 2 integration is compiled only when:

```text
OUR_LIO_BUILD_ROS2=ON
```

The optional layer currently uses `ament_cmake`, `rclcpp`, `sensor_msgs`, `nav_msgs`, `geometry_msgs`, and `tf2_ros`.

## Testing strategy

The repository uses small focused executables and sequence/integration tests rather than relying only on end-to-end ROS runs. Tests cover registration, inertial propagation, deskew, estimator stages, observability, degeneracy handling, stability, persistence, candidate geometry, and map snapshots. Separate A/B and ablation executables are kept for research comparisons.

## Current boundary

The architecture intentionally stops short of claiming a complete global SLAM system. Loop closure, global pose-graph optimization, GNSS/RTK fusion, and multi-session mapping are future/global-system concerns rather than finished components of the current repository.
