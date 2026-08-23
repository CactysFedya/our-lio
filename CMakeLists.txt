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
