cmake_minimum_required(VERSION 3.20)

project(
    our_lio
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED NO_MODULE)

add_library(our_lio_core
    src/map/voxel_map.cpp
    src/registration/point_to_plane.cpp
)

target_include_directories(
    our_lio_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(
    our_lio_core
    PUBLIC
        Eigen3::Eigen
)

target_compile_options(
    our_lio_core
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

add_executable(
    registration_test
    tests/registration_test.cpp
)

target_link_libraries(
    registration_test
    PRIVATE
        our_lio_core
)

enable_testing()

add_test(
    NAME registration_test
    COMMAND registration_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/imu/imu_propagator.cpp
)

add_executable(
    imu_propagation_test
    tests/imu_propagation_test.cpp
)

target_link_libraries(
    imu_propagation_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME imu_propagation_test
    COMMAND imu_propagation_test
)

add_executable(
    imu_rotation_test
    tests/imu_rotation_test.cpp
)

target_link_libraries(
    imu_rotation_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME imu_rotation_test
    COMMAND imu_rotation_test
)

add_executable(
    imu_acceleration_test
    tests/imu_acceleration_test.cpp
)

target_link_libraries(
    imu_acceleration_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME imu_acceleration_test
    COMMAND imu_acceleration_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/motion/pose_history.cpp
        src/lidar/deskewer.cpp
)

add_executable(
    pose_history_test
    tests/pose_history_test.cpp
)

target_link_libraries(
    pose_history_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME pose_history_test
    COMMAND pose_history_test
)

add_executable(
    deskew_test
    tests/deskew_test.cpp
)

target_link_libraries(
    deskew_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME deskew_test
    COMMAND deskew_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/estimation/imu_integration.cpp
)

add_executable(
    lio_integration_test
    tests/lio_integration_test.cpp
)

target_link_libraries(
    lio_integration_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME lio_integration_test
    COMMAND lio_integration_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/estimation/lio_odometry.cpp
)

add_executable(
    lio_sequence_test
    tests/lio_sequence_test.cpp
)

target_link_libraries(
    lio_sequence_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME lio_sequence_test
    COMMAND lio_sequence_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/estimation/error_state_filter.cpp
)

add_executable(
    error_state_filter_test
    tests/error_state_filter_test.cpp
)

target_link_libraries(
    error_state_filter_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME error_state_filter_test
    COMMAND error_state_filter_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/estimation/eskf_lio_odometry.cpp
)

add_executable(
    eskf_lio_sequence_test
    tests/eskf_lio_sequence_test.cpp
)

target_link_libraries(
    eskf_lio_sequence_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME eskf_lio_sequence_test
    COMMAND eskf_lio_sequence_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/estimation/point_to_plane_measurement.cpp
)

add_executable(
    point_to_plane_eskf_test
    tests/point_to_plane_eskf_test.cpp
)

target_link_libraries(
    point_to_plane_eskf_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME point_to_plane_eskf_test
    COMMAND point_to_plane_eskf_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/estimation/tightly_coupled_lio_odometry.cpp
)

add_executable(
    tightly_coupled_lio_sequence_test
    tests/tightly_coupled_lio_sequence_test.cpp
)

target_link_libraries(
    tightly_coupled_lio_sequence_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME tightly_coupled_lio_sequence_test
    COMMAND tightly_coupled_lio_sequence_test
)

add_executable(
    geometry_observability_test
    tests/geometry_observability_test.cpp
)

target_link_libraries(
    geometry_observability_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME geometry_observability_test
    COMMAND geometry_observability_test
)

add_executable(
    geometry_uncertainty_test
    tests/geometry_uncertainty_test.cpp
)

target_link_libraries(
    geometry_uncertainty_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME geometry_uncertainty_test
    COMMAND geometry_uncertainty_test
)

add_executable(
    corridor_observability_test
    tests/corridor_observability_test.cpp
)

target_link_libraries(
    corridor_observability_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME corridor_observability_test
    COMMAND corridor_observability_test
)

add_executable(
    degeneracy_protection_test
    tests/degeneracy_protection_test.cpp
)

target_link_libraries(
    degeneracy_protection_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME degeneracy_protection_test
    COMMAND degeneracy_protection_test
)

add_executable(
    protected_corridor_lio_sequence_test
    tests/protected_corridor_lio_sequence_test.cpp
)

target_link_libraries(
    protected_corridor_lio_sequence_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME protected_corridor_lio_sequence_test
    COMMAND protected_corridor_lio_sequence_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/stability/temporal_stability.cpp
    src/stability/map_persistence.cpp
)

add_executable(
    temporal_stability_test
    tests/temporal_stability_test.cpp
)

target_link_libraries(
    temporal_stability_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME temporal_stability_test
    COMMAND temporal_stability_test
)

add_executable(
    surfel_stability_integration_test
    tests/surfel_stability_integration_test.cpp
)

target_link_libraries(
    surfel_stability_integration_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME surfel_stability_integration_test
    COMMAND surfel_stability_integration_test
)

add_executable(
    stability_aware_measurement_test
    tests/stability_aware_measurement_test.cpp
)

target_link_libraries(
    stability_aware_measurement_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME stability_aware_measurement_test
    COMMAND stability_aware_measurement_test
)

add_executable(
    stability_feedback_sequence_test
    tests/stability_feedback_sequence_test.cpp
)

target_link_libraries(
    stability_feedback_sequence_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME stability_feedback_sequence_test
    COMMAND stability_feedback_sequence_test
)

add_executable(
    stability_aware_map_update_test
    tests/stability_aware_map_update_test.cpp
)

target_link_libraries(
    stability_aware_map_update_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME stability_aware_map_update_test
    COMMAND stability_aware_map_update_test
)

add_executable(
    stability_aware_map_fusion_test
    tests/stability_aware_map_fusion_test.cpp
)

target_link_libraries(
    stability_aware_map_fusion_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME stability_aware_map_fusion_test
    COMMAND stability_aware_map_fusion_test
)

add_executable(
    dynamic_scene_ab_benchmark
    tests/dynamic_scene_ab_benchmark.cpp
)

target_link_libraries(
    dynamic_scene_ab_benchmark
    PRIVATE
        our_lio_core
)

add_executable(
    dynamic_motion_ab_benchmark
    tests/dynamic_motion_ab_benchmark.cpp
)

target_link_libraries(
    dynamic_motion_ab_benchmark
    PRIVATE
        our_lio_core
)

add_executable(
    surfel_association_test
    tests/surfel_association_test.cpp
)

target_link_libraries(
    surfel_association_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME surfel_association_test
    COMMAND surfel_association_test
)

add_executable(
    dynamic_motion_ablation_benchmark
    tests/dynamic_motion_ablation_benchmark.cpp
)

target_link_libraries(
    dynamic_motion_ablation_benchmark
    PRIVATE
        our_lio_core
)


add_executable(
    map_persistence_test
    tests/map_persistence_test.cpp
)

target_link_libraries(
    map_persistence_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME map_persistence_test
    COMMAND map_persistence_test
)

add_executable(
    map_persistence_integration_test
    tests/map_persistence_integration_test.cpp
)

target_link_libraries(
    map_persistence_integration_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME map_persistence_integration_test
    COMMAND map_persistence_integration_test
)

target_sources(
    our_lio_core
    PRIVATE
        src/map/geometry_candidate.cpp
)

add_executable(
    geometry_candidate_test
    tests/geometry_candidate_test.cpp
)

target_link_libraries(
    geometry_candidate_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME geometry_candidate_test
    COMMAND geometry_candidate_test
)


target_sources(
    our_lio_core
    PRIVATE
        src/map/candidate_voxel.cpp
)


add_executable(
    candidate_voxel_test
    tests/candidate_voxel_test.cpp
)

target_link_libraries(
    candidate_voxel_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME candidate_voxel_test
    COMMAND candidate_voxel_test
)


add_executable(
    candidate_map_integration_test
    tests/candidate_map_integration_test.cpp
)

target_link_libraries(
    candidate_map_integration_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME candidate_map_integration_test
    COMMAND candidate_map_integration_test
)

add_executable(
    new_static_geometry_benchmark
    tests/new_static_geometry_benchmark.cpp
)

target_link_libraries(
    new_static_geometry_benchmark
    PRIVATE
        our_lio_core
)



# ---------------------------------------------------------
# Optional ROS 2 integration tools.
#
# OFF by default: our_lio_core remains ROS-independent.
# ---------------------------------------------------------

option(
    OUR_LIO_BUILD_ROS2
    "Build optional ROS 2 integration tools"
    OFF
)


add_executable(
    voxel_map_snapshot_test
    tests/voxel_map_snapshot_test.cpp
)

target_link_libraries(
    voxel_map_snapshot_test
    PRIVATE
        our_lio_core
)

add_test(
    NAME voxel_map_snapshot_test
    COMMAND voxel_map_snapshot_test
)

option(OUR_LIO_BUILD_ROSBAG "Enable direct MCAP replay in the ROS 2 runner" OFF)
if(OUR_LIO_BUILD_ROSBAG AND NOT OUR_LIO_BUILD_ROS2)
    message(FATAL_ERROR "OUR_LIO_BUILD_ROSBAG requires OUR_LIO_BUILD_ROS2")
endif()

if(OUR_LIO_BUILD_ROS2)

    find_package(
        ament_cmake REQUIRED
    )

    find_package(
        rclcpp REQUIRED
    )

    find_package(
        sensor_msgs REQUIRED
    )

    find_package(
        nav_msgs REQUIRED
    )


    find_package(
        geometry_msgs REQUIRED
    )

    find_package(
        tf2_ros REQUIRED
    )

    add_executable(
        our_lio_input_probe
        tools/ros2/input_probe.cpp
    )

    target_link_libraries(
        our_lio_input_probe
        our_lio_core
    )

    ament_target_dependencies(
        our_lio_input_probe
        rclcpp
        sensor_msgs
    )

    add_executable(
        our_lio_odometry_tf_bridge
        tools/ros2/odometry_tf_bridge.cpp
    )

    ament_target_dependencies(
        our_lio_odometry_tf_bridge
        rclcpp
        nav_msgs
        geometry_msgs
        tf2_ros
    )


    add_executable(
        our_lio_ros2_runner
        tools/ros2/our_lio_ros2_runner.cpp
    )

    target_link_libraries(
        our_lio_ros2_runner
        our_lio_core
    )

    ament_target_dependencies(
        our_lio_ros2_runner
        rclcpp
        sensor_msgs
        nav_msgs
    )
    if(OUR_LIO_BUILD_ROSBAG)
        find_package(rosbag2_cpp REQUIRED)
        find_package(rosbag2_storage REQUIRED)
        ament_target_dependencies(our_lio_ros2_runner rosbag2_cpp rosbag2_storage)
        target_compile_definitions(our_lio_ros2_runner PRIVATE OUR_LIO_HAS_ROSBAG=1)
    endif()

endif()


add_executable(dirty_voxels_test tests/dirty_voxels_test.cpp)
target_link_libraries(dirty_voxels_test PRIVATE our_lio_core)
add_test(NAME dirty_voxels_test COMMAND dirty_voxels_test)

if(UNIX)
    add_executable(dirty_voxels_benchmark tests/dirty_voxels_benchmark.cpp)
    target_link_libraries(dirty_voxels_benchmark PRIVATE our_lio_core)
endif()

add_executable(eskf_checked_test tests/eskf_checked_test.cpp)
target_link_libraries(eskf_checked_test PRIVATE our_lio_core)
add_test(NAME eskf_checked_test COMMAND eskf_checked_test)

add_executable(eskf_reset_test tests/eskf_reset_test.cpp)
target_link_libraries(eskf_reset_test PRIVATE our_lio_core)
add_test(NAME eskf_reset_test COMMAND eskf_reset_test)

target_sources(our_lio_core PRIVATE src/map/voxel_checkpoint.cpp src/estimation/lio_checkpoint.cpp)

add_executable(eskf_research_benchmark tests/eskf_research_benchmark.cpp)
target_link_libraries(eskf_research_benchmark PRIVATE our_lio_core)
add_test(NAME lio_checkpoint_test COMMAND eskf_research_benchmark --checkpoint-test)

target_sources(our_lio_core PRIVATE src/estimation/imu_discretization.cpp)

add_executable(imu_midpoint_test tests/imu_midpoint_test.cpp)
target_link_libraries(imu_midpoint_test PRIVATE our_lio_core)
add_test(NAME imu_midpoint_test COMMAND imu_midpoint_test)

add_executable(stationary_init_test tests/stationary_init_test.cpp)
target_link_libraries(stationary_init_test PRIVATE our_lio_core)
add_test(NAME stationary_init_test COMMAND stationary_init_test)
add_test(NAME eskf_gaussian_nis_test COMMAND eskf_research_benchmark --nis-test)

add_executable(pose_consistency_benchmark tests/pose_consistency_benchmark.cpp)
target_link_libraries(pose_consistency_benchmark PRIVATE our_lio_core)
add_test(NAME pose_consistency_math_test COMMAND pose_consistency_benchmark --self-test)

add_executable(plane_eigensupport_test tests/plane_eigensupport_test.cpp)
target_link_libraries(plane_eigensupport_test PRIVATE our_lio_core)
add_test(NAME plane_eigensupport_test COMMAND plane_eigensupport_test)

add_executable(iterated_map_test tests/iterated_map_test.cpp)
target_link_libraries(iterated_map_test PRIVATE our_lio_core)
add_test(NAME iterated_map_test COMMAND iterated_map_test)

add_executable(geometry_covariance_test tests/geometry_covariance_test.cpp)
target_link_libraries(geometry_covariance_test PRIVATE our_lio_core)
add_test(NAME geometry_covariance_test COMMAND geometry_covariance_test)

add_executable(correlated_measurement_test tests/correlated_measurement_test.cpp)
target_link_libraries(correlated_measurement_test PRIVATE our_lio_core)
add_test(NAME correlated_measurement_test COMMAND correlated_measurement_test)

add_executable(scaled_observability_test tests/scaled_observability_test.cpp)
target_link_libraries(scaled_observability_test PRIVATE our_lio_core)
add_test(NAME scaled_observability_test COMMAND scaled_observability_test)

add_executable(association_geometry_test tests/association_geometry_test.cpp)
target_link_libraries(association_geometry_test PRIVATE our_lio_core)
add_test(NAME association_geometry_test COMMAND association_geometry_test)
