#include "our_lio/estimation/tightly_coupled_lio_odometry.hpp"

#include <rclcpp/rclcpp.hpp>

#include <nav_msgs/msg/odometry.hpp>

#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using our_lio::ImuSample;
using our_lio::ImuState;
using our_lio::Mat15;
using our_lio::Mat3;
using our_lio::Point;
using our_lio::PointCloud;
using our_lio::Pose;
using our_lio::Surfel;
using our_lio::TightlyCoupledLioOdometry;
using our_lio::TightlyCoupledLioOptions;
using our_lio::TightlyCoupledLioResult;
using our_lio::Vec3;

constexpr double kGravity = 9.80665;

std::uint64_t stampNs(
    const builtin_interfaces::msg::Time& stamp
) {
    return
        static_cast<std::uint64_t>(stamp.sec) *
            1000000000ULL +
        static_cast<std::uint64_t>(stamp.nanosec);
}

builtin_interfaces::msg::Time rosStamp(
    const std::uint64_t timestamp_ns
) {
    builtin_interfaces::msg::Time stamp;

    stamp.sec =
        static_cast<std::int32_t>(
            timestamp_ns / 1000000000ULL
        );

    stamp.nanosec =
        static_cast<std::uint32_t>(
            timestamp_ns % 1000000000ULL
        );

    return stamp;
}

template<typename T>
T readField(
    const std::uint8_t* point,
    const std::uint32_t offset
) {
    T value {};
    std::memcpy(
        &value,
        point + offset,
        sizeof(T)
    );
    return value;
}

const sensor_msgs::msg::PointField*
findField(
    const sensor_msgs::msg::PointCloud2& msg,
    const std::string& name
) {
    for (const auto& field : msg.fields) {
        if (field.name == name) {
            return &field;
        }
    }

    return nullptr;
}

TightlyCoupledLioOptions makeNOptions() {
    TightlyCoupledLioOptions options;

    /*
     * Frozen baseOptions() from the synthetic benchmark.
     */
    options.voxel_size = 0.40;

    options.initial_covariance =
        Mat15::Identity() * 1e-4;

    options.initial_covariance.block<3, 3>(
        0,
        0
    ) =
        Mat3::Identity() * 1e-3;

    options.initial_covariance.block<3, 3>(
        3,
        3
    ) =
        Mat3::Identity() * 1e-3;

    options.initial_covariance.block<3, 3>(
        9,
        9
    ) =
        Mat3::Identity() * 1e-2;

    options.lidar_measurement.max_plane_distance =
        0.50;

    options.lidar_measurement.huber_delta =
        0.10;

    options.lidar_measurement.measurement_std =
        0.02;

    options.min_correspondences =
        1000;

    /*
     * Temporal posterior.
     */
    options.update_temporal_stability =
        true;

    /*
     * S(k-1) -> measurement information.
     */
    options.lidar_measurement.use_stability_weighting =
        true;

    options.lidar_measurement.stability_warmup_updates =
        3;

    options.lidar_measurement.transient_information_scale =
        0.35;

    options.lidar_measurement.dynamic_information_scale =
        0.02;

    options.lidar_measurement.minimum_stability_weight =
        0.02;

    /*
     * Registration remains the frozen historical
     * matcher. Only temporal identity gets the
     * normalized tangent metric.
     */
    options
        .lidar_measurement
        .temporal_association
        .use_normalized_tangent_metric =
            true;

    options
        .lidar_measurement
        .temporal_association
        .tangent_weight =
            0.25;

    /*
     * Probabilistic map fusion.
     */
    options.stability_map_update.enabled =
        false;

    options.use_stability_map_fusion =
        true;

    options.stability_map_fusion.warmup_updates =
        3;

    options.stability_map_fusion.transient_geometry_scale =
        0.20;

    /*
     * N:
     * confidently dynamic geometry reaches zero.
     */
    options.stability_map_fusion.dynamic_geometry_scale =
        0.0;

    options.stability_map_fusion.minimum_geometry_weight =
        0.0;

    options.stability_map_fusion.unmatched_geometry_weight =
        1.0;

    options.stability_map_fusion.max_match_plane_distance =
        0.50;

    options
        .stability_map_fusion
        .association
        .use_normalized_tangent_metric =
            true;

    options
        .stability_map_fusion
        .association
        .tangent_weight =
            0.25;

    /*
     * H/L/M/N persistence protection.
     */
    options
        .stability_map_fusion
        .cap_with_map_persistence_trust =
            true;

    options
        .stability_map_fusion
        .cap_with_destination_persistence_trust =
            true;

    /*
     * N instantaneous innovation protection.
     */
    options
        .stability_map_fusion
        .use_innovation_weight =
            true;

    options
        .stability_map_fusion
        .innovation_measurement_std =
            options
                .lidar_measurement
                .measurement_std;

    options
        .stability_map_fusion
        .innovation_map_covariance_scale =
            options
                .lidar_measurement
                .map_covariance_scale;

    options
        .stability_map_fusion
        .innovation_min_variance =
            options
                .lidar_measurement
                .min_variance;

    options
        .stability_map_fusion
        .innovation_max_variance =
            options
                .lidar_measurement
                .max_variance;

    options
        .stability_map_fusion
        .innovation_scale_sigma =
            1.5;

    /*
     * Candidate probation intentionally remains OFF
     * for the first real-data profile.
     */

    return options;
}

TightlyCoupledLioOptions makeProfileOptions(
    const std::string& stability_profile
) {
    auto options = makeNOptions();

    /*
     * Real-data ablation profiles.
     *
     * full:
     *   Temporal inference ON
     *   Stability-weighted registration ON
     *   Stability-aware map fusion ON
     *
     * map_only:
     *   Temporal inference ON
     *   Stability-weighted registration OFF
     *   Stability-aware map fusion ON
     *
     * registration_only:
     *   Temporal inference ON
     *   Stability-weighted registration ON
     *   Stability-aware map fusion OFF
     *
     * baseline:
     *   Temporal inference OFF
     *   Stability-weighted registration OFF
     *   Stability-aware map fusion OFF
     */

    if (stability_profile == "baseline") {
        options.update_temporal_stability =
            false;

        options.lidar_measurement.use_stability_weighting =
            false;

        options.stability_map_update.enabled =
            false;

        options.use_stability_map_fusion =
            false;
    } else if (stability_profile == "map_only") {
        options.update_temporal_stability =
            true;

        options.lidar_measurement.use_stability_weighting =
            false;

        options.stability_map_update.enabled =
            false;

        options.use_stability_map_fusion =
            true;
    } else if (stability_profile == "registration_only") {
        options.update_temporal_stability =
            true;

        options.lidar_measurement.use_stability_weighting =
            true;

        options.stability_map_update.enabled =
            false;

        options.use_stability_map_fusion =
            false;
    }

    /*
     * "full" needs no modifications because makeNOptions()
     * already is the frozen complete N profile.
     */

    return options;
}


struct RawImu {
    std::uint64_t timestamp_ns = 0;

    /*
     * MID-360 ROS recording carries acceleration in g.
     */
    Vec3 acceleration_g =
        Vec3::Zero();

    /*
     * Gyroscope already uses rad/s.
     */
    Vec3 angular_velocity_rps =
        Vec3::Zero();
};

struct PendingScan {
    PointCloud cloud;

    std::uint64_t min_timestamp_ns = 0;
    std::uint64_t max_timestamp_ns = 0;

    std::size_t source_points = 0;
    std::size_t filtered_points = 0;

    double preprocess_ms = 0.0;
};

} // namespace

class OurLioRos2Runner final
    : public rclcpp::Node {

public:
    OurLioRos2Runner()
        : Node("our_lio_ros2_runner") {

        diagnostics_path_ =
            declare_parameter<std::string>(
                "diagnostics_csv",
                "/tmp/our_lio_diagnostics.csv"
            );

        trajectory_path_ =
            declare_parameter<std::string>(
                "trajectory_tum",
                "/tmp/our_lio_trajectory.tum"
            );

        final_map_path_ =
            declare_parameter<std::string>(
                "final_map_csv",
                ""
            );

        /*
         * V2-A observer telemetry.
         *
         * Empty path keeps the observer completely
         * silent and adds no per-scan snapshot cost.
         */
        normal_motion_path_ =
            declare_parameter<std::string>(
                "normal_motion_csv",
                ""
            );

        normal_motion_surfels_path_ =
            declare_parameter<std::string>(
                "normal_motion_surfels_csv",
                ""
            );

        const std::int64_t configured_motion_interval =
            declare_parameter<std::int64_t>(
                "normal_motion_surfels_every_n_scans",
                5
            );

        normal_motion_surfels_every_n_scans_ =
            static_cast<std::size_t>(
                std::max<std::int64_t>(
                    1,
                    configured_motion_interval
                )
            );

        normal_motion_tracks_enabled_ =
            declare_parameter<bool>(
                "normal_motion_tracks_enabled",
                false
            );

        normal_motion_tracks_path_ =
            declare_parameter<std::string>(
                "normal_motion_tracks_csv",
                ""
            );

        const std::int64_t configured_track_interval =
            declare_parameter<std::int64_t>(
                "normal_motion_tracks_every_n_scans",
                5
            );

        normal_motion_tracks_every_n_scans_ =
            static_cast<std::size_t>(
                std::max<std::int64_t>(
                    1,
                    configured_track_interval
                )
            );

        imu_init_seconds_ =
            declare_parameter<double>(
                "imu_init_seconds",
                1.0
            );

        blind_distance_m_ =
            declare_parameter<double>(
                "blind_distance_m",
                0.5
            );

        const std::int64_t configured_point_stride =
            declare_parameter<std::int64_t>(
                "point_stride",
                2
            );

        point_stride_ =
            static_cast<int>(
                std::max<std::int64_t>(
                    1,
                    configured_point_stride
                )
            );

        stability_profile_ =
            declare_parameter<std::string>(
                "stability_profile",
                "full"
            );

        if (
            stability_profile_ != "full" &&
            stability_profile_ != "map_only" &&
            stability_profile_ != "registration_only" &&
            stability_profile_ != "baseline"
        ) {
            RCLCPP_WARN(
                get_logger(),
                "unknown stability_profile='%s'; using profile full",
                stability_profile_.c_str()
            );

            stability_profile_ = "full";
        }

        /*
         * The algorithm must be materialized only after the
         * profile parameter has been declared and validated.
         */
        auto lio_options =
            makeProfileOptions(
                stability_profile_
            );

        /*
         * V2-A.2 remains observer-only.
         *
         * This switch only enables the independent
         * motion-track bank. It does not alter
         * registration, HMM or map fusion.
         */
        lio_options.update_normal_motion_tracks =
            normal_motion_tracks_enabled_;

        odometry_ =
            std::make_unique<
                TightlyCoupledLioOdometry
            >(
                lio_options
            );

        reliable_input_ =
            declare_parameter<bool>(
                "reliable_input",
                false
            );


        publish_map_ =
            declare_parameter<bool>(
                "publish_map",
                true
            );

        const std::int64_t configured_map_interval =
            declare_parameter<std::int64_t>(
                "map_publish_every_n_scans",
                10
            );

        map_publish_every_n_scans_ =
            static_cast<std::size_t>(
                std::max<std::int64_t>(
                    1,
                    configured_map_interval
                )
            );

        lidar_to_imu_translation_ =
            Vec3(
                declare_parameter<double>(
                    "extrinsic_tx",
                    -0.011
                ),
                declare_parameter<double>(
                    "extrinsic_ty",
                    -0.02329
                ),
                declare_parameter<double>(
                    "extrinsic_tz",
                    0.04412
                )
            );

        prepareOutputFiles();

        odom_pub_ =
            create_publisher<
                nav_msgs::msg::Odometry
            >(
                "/our_lio/odometry",
                20
            );

        cloud_pub_ =
            create_publisher<
                sensor_msgs::msg::PointCloud2
            >(
                "/our_lio/cloud_registered",
                10
            );


        const auto map_qos =
            rclcpp::QoS(
                1
            )
            .reliable()
            .transient_local();

        map_pub_ =
            create_publisher<
                sensor_msgs::msg::PointCloud2
            >(
                "/our_lio/map",
                map_qos
            );

        map_persistent_pub_ =
            create_publisher<
                sensor_msgs::msg::PointCloud2
            >(
                "/our_lio/map_persistent",
                map_qos
            );

        map_transient_pub_ =
            create_publisher<
                sensor_msgs::msg::PointCloud2
            >(
                "/our_lio/map_transient",
                map_qos
            );

        map_dynamic_pub_ =
            create_publisher<
                sensor_msgs::msg::PointCloud2
            >(
                "/our_lio/map_dynamic",
                map_qos
            );

        auto imu_qos =
            rclcpp::SensorDataQoS();

        auto lidar_qos =
            rclcpp::SensorDataQoS();

        if (reliable_input_) {
            /*
             * Offline rosbag benchmark mode.
             *
             * Large PointCloud2 messages must not be
             * silently lost by BEST_EFFORT transport.
             */
            imu_qos.keep_last(
                4096
            );

            imu_qos.reliable();

            lidar_qos.keep_last(
                256
            );

            lidar_qos.reliable();
        } else {
            /*
             * Live sensor default.
             */
            imu_qos.keep_last(
                2048
            );

            lidar_qos.keep_last(
                64
            );
        }

        imu_sub_ =
            create_subscription<
                sensor_msgs::msg::Imu
            >(
                "/livox/imu",
                imu_qos,
                [this](
                    sensor_msgs::msg::Imu::
                        ConstSharedPtr msg
                ) {
                    onImu(*msg);
                }
            );

        lidar_sub_ =
            create_subscription<
                sensor_msgs::msg::PointCloud2
            >(
                "/livox/lidar",
                lidar_qos,
                [this](
                    sensor_msgs::msg::PointCloud2::
                        ConstSharedPtr msg
                ) {
                    onLidar(*msg);
                }
            );

        RCLCPP_INFO(
            get_logger(),
            "OUR-LIO real-data runner started"
        );

        RCLCPP_INFO(
            get_logger(),
            "stability_profile=%s",
            stability_profile_.c_str()
        );

        RCLCPP_INFO(
            get_logger(),
            "input_qos=%s",
            reliable_input_
                ? "RELIABLE"
                : "BEST_EFFORT"
        );


        RCLCPP_INFO(
            get_logger(),
            "map_visualization=%s every=%zu scans",
            publish_map_
                ? "ON"
                : "OFF",
            map_publish_every_n_scans_
        );

        RCLCPP_INFO(
            get_logger(),
            "point_stride=%d blind=%.3fm "
            "extrinsic_T=[%.5f %.5f %.5f]",
            point_stride_,
            blind_distance_m_,
            lidar_to_imu_translation_.x(),
            lidar_to_imu_translation_.y(),
            lidar_to_imu_translation_.z()
        );
    }

private:
    void prepareOutputFiles() {
        const auto prepare_parent =
            [](const std::string& path) {
                const std::filesystem::path p(
                    path
                );

                if (p.has_parent_path()) {
                    std::filesystem::create_directories(
                        p.parent_path()
                    );
                }
            };

        prepare_parent(
            diagnostics_path_
        );

        prepare_parent(
            trajectory_path_
        );

        if (!normal_motion_path_.empty()) {
            prepare_parent(
                normal_motion_path_
            );
        }

        if (!normal_motion_surfels_path_.empty()) {
            prepare_parent(
                normal_motion_surfels_path_
            );
        }

        if (!normal_motion_tracks_path_.empty()) {
            prepare_parent(
                normal_motion_tracks_path_
            );
        }

        diagnostics_.open(
            diagnostics_path_,
            std::ios::out |
            std::ios::trunc
        );

        trajectory_.open(
            trajectory_path_,
            std::ios::out |
            std::ios::trunc
        );

        if (!normal_motion_path_.empty()) {
            normal_motion_.open(
                normal_motion_path_,
                std::ios::out |
                std::ios::trunc
            );
        }

        if (!normal_motion_surfels_path_.empty()) {
            normal_motion_surfels_.open(
                normal_motion_surfels_path_,
                std::ios::out |
                std::ios::trunc
            );
        }

        if (!normal_motion_tracks_path_.empty()) {
            normal_motion_tracks_.open(
                normal_motion_tracks_path_,
                std::ios::out |
                std::ios::trunc
            );
        }

        if (!diagnostics_) {
            throw std::runtime_error(
                "Cannot open diagnostics CSV: " +
                diagnostics_path_
            );
        }

        if (!trajectory_) {
            throw std::runtime_error(
                "Cannot open trajectory file: " +
                trajectory_path_
            );
        }

        if (
            !normal_motion_path_.empty() &&
            !normal_motion_
        ) {
            throw std::runtime_error(
                "Cannot open normal-motion CSV: " +
                normal_motion_path_
            );
        }

        if (
            !normal_motion_surfels_path_.empty() &&
            !normal_motion_surfels_
        ) {
            throw std::runtime_error(
                "Cannot open per-surfel normal-motion CSV: " +
                normal_motion_surfels_path_
            );
        }

        if (normal_motion_surfels_) {
            normal_motion_surfels_
                << "timestamp_ns,"
                << "scan_index,"
                << "voxel_x,"
                << "voxel_y,"
                << "voxel_z,"
                << "mean_x,"
                << "mean_y,"
                << "mean_z,"
                << "normal_x,"
                << "normal_y,"
                << "normal_z,"
                << "last_signed_residual_m,"
                << "last_velocity_observation_mps,"
                << "normal_velocity_mps,"
                << "normal_velocity_variance,"
                << "residual_updates,"
                << "velocity_updates,"
                << "p_persistent,"
                << "p_transient,"
                << "p_dynamic,"
                << "stability_updates,"
                << "map_persistence_trust"
                << '\n';

            normal_motion_surfels_
                << std::setprecision(17);

            normal_motion_surfels_.flush();
        }

        if (
            !normal_motion_tracks_path_.empty() &&
            !normal_motion_tracks_
        ) {
            throw std::runtime_error(
                "Cannot open normal-motion track CSV: " +
                normal_motion_tracks_path_
            );
        }

        if (normal_motion_tracks_) {
            normal_motion_tracks_
                << "timestamp_ns,"
                << "scan_index,"
                << "track_id,"
                << "voxel_x,"
                << "voxel_y,"
                << "voxel_z,"
                << "position_x,"
                << "position_y,"
                << "position_z,"
                << "normal_x,"
                << "normal_y,"
                << "normal_z,"
                << "velocity_observation_mps,"
                << "normal_position_std_m,"
                << "velocity_observation_std_mps,"
                << "has_velocity_observation_std,"
                << "normal_velocity_mps,"
                << "mean_abs_innovation_mps,"
                << "age_updates,"
                << "velocity_updates,"
                << "missed_updates,"
                << "has_map_surfel,"
                << "p_persistent,"
                << "p_transient,"
                << "p_dynamic,"
                << "stability_updates,"
                << "map_persistence_trust"
                << '\n';

            normal_motion_tracks_
                << std::setprecision(17);

            normal_motion_tracks_.flush();
        }

        if (normal_motion_) {
            normal_motion_
                << "timestamp_ns,"
                << "scan_index,"
                << "motion_surfels,"
                << "velocity_trained_surfels,"
                << "classified_surfels,"
                << "mean_vn_mps,"
                << "mean_abs_vn_mps,"
                << "median_abs_vn_mps,"
                << "p95_abs_vn_mps,"
                << "max_abs_vn_mps,"
                << "mean_velocity_variance,"
                << "median_velocity_variance,"
                << "persistent_count,"
                << "persistent_mean_abs_vn_mps,"
                << "persistent_mean_variance,"
                << "transient_count,"
                << "transient_mean_abs_vn_mps,"
                << "transient_mean_variance,"
                << "dynamic_count,"
                << "dynamic_mean_abs_vn_mps,"
                << "dynamic_mean_variance"
                << '\n';

            normal_motion_
                << std::setprecision(17);

            normal_motion_.flush();
        }

        diagnostics_
            << "timestamp_ns,"
            << "phase,"
            << "success,"
            << "source_points,"
            << "filtered_points,"
            << "corrected_points,"
            << "dropped_points,"
            << "correspondences,"
            << "mean_abs_residual_m,"
            << "mean_effective_std_m,"
            << "mean_stability_weight,"
            << "map_voxels,"
            << "evidence_voxels,"
            << "fusion_weight,"
            << "fusion_matched,"
            << "fusion_unmatched,"
            << "preprocess_ms,"
            << "core_ms,"
            << "total_ms,"
            << "x,y,z,"
            << "qx,qy,qz,qw,"
            << "gyro_bias_x,"
            << "gyro_bias_y,"
            << "gyro_bias_z\n";
    }

    void onImu(
        const sensor_msgs::msg::Imu& msg
    ) {
        RawImu raw;

        raw.timestamp_ns =
            stampNs(
                msg.header.stamp
            );

        raw.acceleration_g =
            Vec3(
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z
            );

        raw.angular_velocity_rps =
            Vec3(
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z
            );

        if (
            !imu_buffer_.empty() &&
            raw.timestamp_ns <=
                imu_buffer_.back().timestamp_ns
        ) {
            return;
        }

        imu_buffer_.push_back(
            raw
        );

        if (!imu_initialized_) {
            updateImuInitialization(
                raw
            );
        }

        processPendingScans();
    }

    void updateImuInitialization(
        const RawImu& raw
    ) {
        if (imu_init_count_ == 0) {
            imu_init_start_ns_ =
                raw.timestamp_ns;
        }

        imu_init_acceleration_sum_ +=
            raw.acceleration_g;

        imu_init_gyro_sum_ +=
            raw.angular_velocity_rps;

        ++imu_init_count_;

        const double elapsed =
            static_cast<double>(
                raw.timestamp_ns -
                imu_init_start_ns_
            ) *
            1e-9;

        if (
            elapsed < imu_init_seconds_ ||
            imu_init_count_ < 100
        ) {
            return;
        }

        const Vec3 mean_acceleration_g =
            imu_init_acceleration_sum_ /
            static_cast<double>(
                imu_init_count_
            );

        const Vec3 mean_gyro =
            imu_init_gyro_sum_ /
            static_cast<double>(
                imu_init_count_
            );

        const double acceleration_norm =
            mean_acceleration_g.norm();

        if (acceleration_norm < 1e-6) {
            RCLCPP_ERROR(
                get_logger(),
                "Invalid IMU acceleration norm"
            );
            return;
        }

        /*
         * Same physical normalization idea used by
         * FAST-LIVO2 initialization:
         *
         * measured g-units -> SI m/s^2.
         */
        acceleration_scale_ =
            kGravity /
            acceleration_norm;

        initial_gravity_ =
            -mean_acceleration_g *
            acceleration_scale_;

        initial_gyro_bias_ =
            mean_gyro;

        imu_initialized_ =
            true;

        RCLCPP_INFO(
            get_logger(),
            "===== IMU INITIALIZED ====="
        );

        RCLCPP_INFO(
            get_logger(),
            "samples=%zu duration=%.3fs",
            imu_init_count_,
            elapsed
        );

        RCLCPP_INFO(
            get_logger(),
            "mean accel[g]=[%.6f %.6f %.6f] "
            "norm=%.6f",
            mean_acceleration_g.x(),
            mean_acceleration_g.y(),
            mean_acceleration_g.z(),
            acceleration_norm
        );

        RCLCPP_INFO(
            get_logger(),
            "acceleration scale=%.9f m/s2 per raw unit",
            acceleration_scale_
        );

        RCLCPP_INFO(
            get_logger(),
            "gravity=[%.6f %.6f %.6f]",
            initial_gravity_.x(),
            initial_gravity_.y(),
            initial_gravity_.z()
        );

        RCLCPP_INFO(
            get_logger(),
            "gyro bias=[%.9f %.9f %.9f]",
            initial_gyro_bias_.x(),
            initial_gyro_bias_.y(),
            initial_gyro_bias_.z()
        );
    }

    void onLidar(
        const sensor_msgs::msg::PointCloud2& msg
    ) {
        const auto begin =
            std::chrono::steady_clock::now();

        auto scan =
            decodePointCloud(
                msg
            );

        const auto end =
            std::chrono::steady_clock::now();

        if (!scan.has_value()) {
            return;
        }

        scan->preprocess_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                end - begin
            ).count();

        if (!first_lidar_reported_) {
            first_lidar_reported_ =
                true;

            RCLCPP_INFO(
                get_logger(),
                "===== FIRST DECODED LIDAR ====="
            );

            RCLCPP_INFO(
                get_logger(),
                "source=%zu filtered=%zu "
                "timestamp span=%.6f s",
                scan->source_points,
                scan->filtered_points,
                static_cast<double>(
                    scan->max_timestamp_ns -
                    scan->min_timestamp_ns
                ) * 1e-9
            );

            RCLCPP_INFO(
                get_logger(),
                "first_point_ns=%llu "
                "last_point_ns=%llu",
                static_cast<unsigned long long>(
                    scan->min_timestamp_ns
                ),
                static_cast<unsigned long long>(
                    scan->max_timestamp_ns
                )
            );
        }

        pending_scans_.push_back(
            std::move(
                *scan
            )
        );

        processPendingScans();
    }

    std::optional<PendingScan>
    decodePointCloud(
        const sensor_msgs::msg::PointCloud2& msg
    ) {
        if (msg.is_bigendian) {
            RCLCPP_ERROR(
                get_logger(),
                "Big-endian PointCloud2 is unsupported"
            );
            return std::nullopt;
        }

        const auto* x_field =
            findField(
                msg,
                "x"
            );

        const auto* y_field =
            findField(
                msg,
                "y"
            );

        const auto* z_field =
            findField(
                msg,
                "z"
            );

        const auto* timestamp_field =
            findField(
                msg,
                "timestamp"
            );

        using PF =
            sensor_msgs::msg::PointField;

        if (
            x_field == nullptr ||
            y_field == nullptr ||
            z_field == nullptr ||
            timestamp_field == nullptr ||
            x_field->datatype != PF::FLOAT32 ||
            y_field->datatype != PF::FLOAT32 ||
            z_field->datatype != PF::FLOAT32 ||
            timestamp_field->datatype != PF::FLOAT64
        ) {
            RCLCPP_ERROR(
                get_logger(),
                "Unexpected Livox PointCloud2 layout"
            );

            return std::nullopt;
        }

        const std::size_t point_count =
            static_cast<std::size_t>(
                msg.width
            ) *
            static_cast<std::size_t>(
                msg.height
            );

        if (
            msg.point_step == 0 ||
            msg.data.size() <
                point_count *
                static_cast<std::size_t>(
                    msg.point_step
                )
        ) {
            RCLCPP_ERROR(
                get_logger(),
                "Invalid PointCloud2 data size"
            );

            return std::nullopt;
        }

        PendingScan scan;

        scan.source_points =
            point_count;

        scan.cloud.reserve(
            point_count /
            static_cast<std::size_t>(
                point_stride_
            ) +
            1
        );

        scan.min_timestamp_ns =
            std::numeric_limits<
                std::uint64_t
            >::max();

        scan.max_timestamp_ns =
            0;

        const double blind_sq =
            blind_distance_m_ *
            blind_distance_m_;

        for (
            std::size_t index = 0;
            index < point_count;
            ++index
        ) {
            if (
                index %
                    static_cast<std::size_t>(
                        point_stride_
                    ) !=
                0
            ) {
                continue;
            }

            const std::uint8_t* raw_point =
                msg.data.data() +
                index *
                    static_cast<std::size_t>(
                        msg.point_step
                    );

            const float x =
                readField<float>(
                    raw_point,
                    x_field->offset
                );

            const float y =
                readField<float>(
                    raw_point,
                    y_field->offset
                );

            const float z =
                readField<float>(
                    raw_point,
                    z_field->offset
                );

            const double raw_timestamp =
                readField<double>(
                    raw_point,
                    timestamp_field->offset
                );

            if (
                !std::isfinite(x) ||
                !std::isfinite(y) ||
                !std::isfinite(z) ||
                !std::isfinite(
                    raw_timestamp
                )
            ) {
                continue;
            }

            /*
             * This bag stores absolute per-point
             * timestamps in nanoseconds as FLOAT64.
             *
             * Reject unexpected semantics rather than
             * silently guessing units.
             */
            if (raw_timestamp < 1e15) {
                RCLCPP_ERROR_ONCE(
                    get_logger(),
                    "Point timestamp does not look like "
                    "absolute nanoseconds: %.9f",
                    raw_timestamp
                );

                return std::nullopt;
            }

            const Vec3 lidar_point(
                static_cast<double>(x),
                static_cast<double>(y),
                static_cast<double>(z)
            );

            if (
                lidar_point.squaredNorm() <
                blind_sq
            ) {
                continue;
            }

            /*
             * FAST-LIVO2 calibration convention:
             *
             * p_IMU = R_LI * p_LIDAR + T_LI
             *
             * R_LI is identity in the current
             * MID-360 configuration.
             */
            Point point;

            point.position =
                lidar_point +
                lidar_to_imu_translation_;

            point.timestamp_ns =
                static_cast<std::uint64_t>(
                    std::llround(
                        raw_timestamp
                    )
                );

            scan.min_timestamp_ns =
                std::min(
                    scan.min_timestamp_ns,
                    point.timestamp_ns
                );

            scan.max_timestamp_ns =
                std::max(
                    scan.max_timestamp_ns,
                    point.timestamp_ns
                );

            scan.cloud.push_back(
                point
            );
        }

        scan.filtered_points =
            scan.cloud.size();

        if (
            scan.cloud.empty() ||
            scan.max_timestamp_ns <=
                scan.min_timestamp_ns
        ) {
            RCLCPP_WARN(
                get_logger(),
                "Empty/invalid decoded LiDAR scan"
            );

            return std::nullopt;
        }

        return scan;
    }

    ImuSample convertImu(
        const RawImu& raw
    ) const {
        ImuSample sample;

        sample.timestamp_ns =
            raw.timestamp_ns;

        sample.acceleration_mps2 =
            raw.acceleration_g *
            acceleration_scale_;

        sample.angular_velocity_rps =
            raw.angular_velocity_rps;

        return sample;
    }

    std::optional<ImuSample>
    interpolateImu(
        const std::uint64_t timestamp_ns
    ) const {
        if (
            imu_buffer_.size() < 2 ||
            timestamp_ns <
                imu_buffer_.front().timestamp_ns ||
            timestamp_ns >
                imu_buffer_.back().timestamp_ns
        ) {
            return std::nullopt;
        }

        const auto upper =
            std::lower_bound(
                imu_buffer_.begin(),
                imu_buffer_.end(),
                timestamp_ns,
                [](
                    const RawImu& sample,
                    const std::uint64_t timestamp
                ) {
                    return
                        sample.timestamp_ns <
                        timestamp;
                }
            );

        if (
            upper != imu_buffer_.end() &&
            upper->timestamp_ns ==
                timestamp_ns
        ) {
            return
                convertImu(
                    *upper
                );
        }

        if (
            upper == imu_buffer_.begin() ||
            upper == imu_buffer_.end()
        ) {
            return std::nullopt;
        }

        const auto lower =
            std::prev(
                upper
            );

        const double denominator =
            static_cast<double>(
                upper->timestamp_ns -
                lower->timestamp_ns
            );

        if (denominator <= 0.0) {
            return std::nullopt;
        }

        const double alpha =
            static_cast<double>(
                timestamp_ns -
                lower->timestamp_ns
            ) /
            denominator;

        RawImu interpolated;

        interpolated.timestamp_ns =
            timestamp_ns;

        interpolated.acceleration_g =
            (1.0 - alpha) *
                lower->acceleration_g +
            alpha *
                upper->acceleration_g;

        interpolated.angular_velocity_rps =
            (1.0 - alpha) *
                lower->angular_velocity_rps +
            alpha *
                upper->angular_velocity_rps;

        return
            convertImu(
                interpolated
            );
    }

    std::optional<std::vector<ImuSample>>
    makeImuWindow(
        const std::uint64_t start_ns,
        const std::uint64_t end_ns
    ) const {
        if (
            end_ns <= start_ns
        ) {
            return std::nullopt;
        }

        const auto first =
            interpolateImu(
                start_ns
            );

        const auto last =
            interpolateImu(
                end_ns
            );

        if (
            !first.has_value() ||
            !last.has_value()
        ) {
            return std::nullopt;
        }

        std::vector<ImuSample> samples;

        samples.reserve(
            64
        );

        samples.push_back(
            *first
        );

        for (const auto& raw : imu_buffer_) {
            if (
                raw.timestamp_ns <=
                    start_ns
            ) {
                continue;
            }

            if (
                raw.timestamp_ns >=
                    end_ns
            ) {
                break;
            }

            samples.push_back(
                convertImu(
                    raw
                )
            );
        }

        if (
            samples.back().timestamp_ns !=
            end_ns
        ) {
            samples.push_back(
                *last
            );
        }

        if (samples.size() < 2) {
            return std::nullopt;
        }

        return samples;
    }

    void processPendingScans() {
        if (
            !imu_initialized_ ||
            imu_buffer_.empty()
        ) {
            return;
        }

        while (!pending_scans_.empty()) {
            PendingScan& scan =
                pending_scans_.front();

            /*
             * Wait until an IMU sample exists beyond
             * the end of the LiDAR scan so endpoint
             * interpolation is possible.
             */
            if (
                imu_buffer_.back().timestamp_ns <
                scan.max_timestamp_ns
            ) {
                return;
            }

            if (!odometry_->initialized()) {
                initializeFromScan(
                    scan
                );

                pending_scans_.pop_front();

                pruneImuBuffer();

                continue;
            }

            processScan(
                scan
            );

            pending_scans_.pop_front();

            pruneImuBuffer();
        }
    }

    void initializeFromScan(
        const PendingScan& scan
    ) {
        ImuState initial_state;

        initial_state.timestamp_ns =
            scan.max_timestamp_ns;

        initial_state.pose =
            Pose {};

        initial_state.velocity =
            Vec3::Zero();

        initial_state.gyro_bias =
            initial_gyro_bias_;

        initial_state.accel_bias =
            Vec3::Zero();

        initial_state.gravity =
            initial_gravity_;

        odometry_->initialize(
            scan.cloud,
            initial_state
        );

        previous_reference_ns_ =
            scan.max_timestamp_ns;

        RCLCPP_INFO(
            get_logger(),
            "===== OUR-LIO INITIAL MAP ====="
        );

        RCLCPP_INFO(
            get_logger(),
            "reference_ns=%llu points=%zu "
            "map_voxels=%zu",
            static_cast<unsigned long long>(
                previous_reference_ns_
            ),
            scan.cloud.size(),
            odometry_->map().voxelCount()
        );

        publishOdometry(
            initial_state.pose,
            initial_state,
            previous_reference_ns_
        );

        publishRegisteredCloud(
            scan.cloud,
            initial_state.pose,
            previous_reference_ns_
        );

        writeTrajectory(
            previous_reference_ns_,
            initial_state.pose
        );

        writeInitializationDiagnostics(
            scan,
            initial_state
        );


        publishMapLayers(
            previous_reference_ns_,
            true
        );
    }

    void processScan(
        PendingScan& scan
    ) {
        /*
         * Any retained point older than the current
         * persistent ESKF state cannot be deskewed
         * causally. Normally this is zero.
         */
        const auto old_end =
            std::remove_if(
                scan.cloud.begin(),
                scan.cloud.end(),
                [this](
                    const Point& point
                ) {
                    return
                        point.timestamp_ns <
                        previous_reference_ns_;
                }
            );

        const std::size_t removed_old_points =
            static_cast<std::size_t>(
                std::distance(
                    old_end,
                    scan.cloud.end()
                )
            );

        scan.cloud.erase(
            old_end,
            scan.cloud.end()
        );

        old_points_removed_total_ +=
            removed_old_points;

        old_points_removed_max_ =
            std::max(
                old_points_removed_max_,
                removed_old_points
            );

        const std::size_t points_before_time_gate =
            scan.cloud.size() +
            removed_old_points;

        /*
         * Small overlap between consecutive Livox
         * packets is expected. Report only unusually
         * large losses (>5% of the decoded scan).
         */
        if (
            points_before_time_gate != 0 &&
            removed_old_points * 20 >
                points_before_time_gate
        ) {
            RCLCPP_WARN(
                get_logger(),
                "Large LiDAR time overlap: "
                "removed=%zu of %zu points",
                removed_old_points,
                points_before_time_gate
            );
        }

        if (scan.cloud.empty()) {
            return;
        }

        scan.min_timestamp_ns =
            scan.cloud.front().timestamp_ns;

        scan.max_timestamp_ns =
            scan.cloud.front().timestamp_ns;

        for (const auto& point : scan.cloud) {
            scan.min_timestamp_ns =
                std::min(
                    scan.min_timestamp_ns,
                    point.timestamp_ns
                );

            scan.max_timestamp_ns =
                std::max(
                    scan.max_timestamp_ns,
                    point.timestamp_ns
                );
        }

        const auto imu_samples =
            makeImuWindow(
                previous_reference_ns_,
                scan.max_timestamp_ns
            );

        if (!imu_samples.has_value()) {
            RCLCPP_WARN(
                get_logger(),
                "IMU window unavailable: "
                "state=%llu lidar_end=%llu",
                static_cast<unsigned long long>(
                    previous_reference_ns_
                ),
                static_cast<unsigned long long>(
                    scan.max_timestamp_ns
                )
            );

            return;
        }

        const auto begin =
            std::chrono::steady_clock::now();

        const TightlyCoupledLioResult result =
            odometry_->process(
                scan.cloud,
                *imu_samples,
                scan.max_timestamp_ns
            );

        const auto end =
            std::chrono::steady_clock::now();

        const double core_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                end - begin
            ).count();

        ++processed_scans_;

        core_time_sum_ms_ +=
            core_ms;

        preprocess_time_sum_ms_ +=
            scan.preprocess_ms;

        if (!result.success) {
            ++failed_scans_;

            writeDiagnostics(
                scan,
                result,
                core_ms,
                false
            );

            if (
                failed_scans_ <= 10 ||
                failed_scans_ % 50 == 0
            ) {
                RCLCPP_WARN(
                    get_logger(),
                    "LIO scan failed: "
                    "corr=%zu dropped=%zu "
                    "points=%zu",
                    result
                        .lidar_linearization
                        .correspondences,
                    result
                        .deskew
                        .dropped_points,
                    scan.cloud.size()
                );
            }

            /*
             * Core state was not persisted on failure.
             * Keep previous_reference_ns_ unchanged.
             */
            return;
        }

        ++successful_scans_;

        previous_reference_ns_ =
            scan.max_timestamp_ns;

        const ImuState state =
            odometry_->state();

        publishOdometry(
            result.corrected_pose,
            state,
            previous_reference_ns_
        );

        publishRegisteredCloud(
            result.deskew.cloud,
            result.corrected_pose,
            previous_reference_ns_
        );

        writeTrajectory(
            previous_reference_ns_,
            result.corrected_pose
        );

        writeDiagnostics(
            scan,
            result,
            core_ms,
            true
        );


        writeNormalMotionTelemetry(
            previous_reference_ns_
        );

        writeNormalMotionSurfelTelemetry(
            previous_reference_ns_
        );

        writeNormalMotionTrackTelemetry(
            previous_reference_ns_
        );

        publishMapLayers(
            previous_reference_ns_
        );

        if (
            successful_scans_ % 50 ==
            0
        ) {
            const double average_core_ms =
                core_time_sum_ms_ /
                static_cast<double>(
                    processed_scans_
                );

            const double average_preprocess_ms =
                preprocess_time_sum_ms_ /
                static_cast<double>(
                    processed_scans_
                );

            RCLCPP_INFO(
                get_logger(),
                "[OUR-LIO PERF] "
                "processed=%zu success=%zu failed=%zu "
                "time_gate_total=%zu time_gate_max=%zu "
                "preprocess_avg=%.3fms "
                "core_avg=%.3fms "
                "last=%.3fms "
                "corr=%zu map=%zu "
                "stability=%.4f fusion=%.4f",
                processed_scans_,
                successful_scans_,
                failed_scans_,
                old_points_removed_total_,
                old_points_removed_max_,
                average_preprocess_ms,
                average_core_ms,
                core_ms,
                result
                    .lidar_linearization
                    .correspondences,
                result.map_voxels,
                result
                    .lidar_linearization
                    .mean_stability_weight,
                result.mean_map_fusion_weight
            );
        }
    }

    enum class StabilityLayer {
        All,
        Persistent,
        Transient,
        Dynamic
    };

    [[nodiscard]]
    static bool surfelBelongsToLayer(
        const Surfel& surfel,
        const StabilityLayer layer
    ) {
        if (layer == StabilityLayer::All) {
            return true;
        }

        /*
         * Do not assign a semantic temporal class
         * before the configured N-profile warmup.
         */
        if (surfel.stability_updates < 3) {
            return false;
        }

        const auto& probability =
            surfel.stability;

        switch (layer) {
        case StabilityLayer::Persistent:
            return
                probability.persistent >=
                    probability.transient &&
                probability.persistent >=
                    probability.dynamic;

        case StabilityLayer::Transient:
            return
                probability.transient >
                    probability.persistent &&
                probability.transient >=
                    probability.dynamic;

        case StabilityLayer::Dynamic:
            return
                probability.dynamic >
                    probability.persistent &&
                probability.dynamic >
                    probability.transient;

        case StabilityLayer::All:
            return true;
        }

        return false;
    }

    [[nodiscard]]
    static float surfelLayerConfidence(
        const Surfel& surfel,
        const StabilityLayer layer
    ) {
        switch (layer) {
        case StabilityLayer::Persistent:
            return static_cast<float>(
                surfel.stability.persistent
            );

        case StabilityLayer::Transient:
            return static_cast<float>(
                surfel.stability.transient
            );

        case StabilityLayer::Dynamic:
            return static_cast<float>(
                surfel.stability.dynamic
            );

        case StabilityLayer::All:
            /*
             * For the complete authoritative map,
             * intensity visualizes slow persistence
             * confidence when it exists.
             */
            return static_cast<float>(
                surfel.map_persistence_updates != 0
                    ? surfel.map_persistence_trust
                    : 1.0
            );
        }

        return 0.0F;
    }

    std::size_t publishSurfelLayer(
        const std::vector<Surfel>& snapshot,
        const std::uint64_t timestamp_ns,
        const StabilityLayer layer,
        const rclcpp::Publisher<
            sensor_msgs::msg::PointCloud2
        >::SharedPtr& publisher
    ) {
        sensor_msgs::msg::PointCloud2 msg;

        msg.header.stamp =
            rosStamp(
                timestamp_ns
            );

        msg.header.frame_id =
            "our_lio_init";

        std::size_t point_count = 0;

        for (const auto& surfel : snapshot) {
            if (
                surfelBelongsToLayer(
                    surfel,
                    layer
                )
            ) {
                ++point_count;
            }
        }

        sensor_msgs::PointCloud2Modifier modifier(
            msg
        );

        modifier.setPointCloud2Fields(
            4,
            "x",
            1,
            sensor_msgs::msg::PointField::FLOAT32,
            "y",
            1,
            sensor_msgs::msg::PointField::FLOAT32,
            "z",
            1,
            sensor_msgs::msg::PointField::FLOAT32,
            "intensity",
            1,
            sensor_msgs::msg::PointField::FLOAT32
        );

        modifier.resize(
            point_count
        );

        sensor_msgs::PointCloud2Iterator<float>
            iter_x(
                msg,
                "x"
            );

        sensor_msgs::PointCloud2Iterator<float>
            iter_y(
                msg,
                "y"
            );

        sensor_msgs::PointCloud2Iterator<float>
            iter_z(
                msg,
                "z"
            );

        sensor_msgs::PointCloud2Iterator<float>
            iter_intensity(
                msg,
                "intensity"
            );

        for (const auto& surfel : snapshot) {
            if (
                !surfelBelongsToLayer(
                    surfel,
                    layer
                )
            ) {
                continue;
            }

            *iter_x =
                static_cast<float>(
                    surfel.mean.x()
                );

            *iter_y =
                static_cast<float>(
                    surfel.mean.y()
                );

            *iter_z =
                static_cast<float>(
                    surfel.mean.z()
                );

            *iter_intensity =
                surfelLayerConfidence(
                    surfel,
                    layer
                );

            ++iter_x;
            ++iter_y;
            ++iter_z;
            ++iter_intensity;
        }

        publisher->publish(
            msg
        );

        return point_count;
    }

    void publishMapLayers(
        const std::uint64_t timestamp_ns,
        const bool force = false
    ) {
        if (!publish_map_) {
            return;
        }

        if (
            !force &&
            successful_scans_ %
                map_publish_every_n_scans_ !=
                0
        ) {
            return;
        }

        /*
         * One immutable snapshot is shared by all
         * visualization layers.
         */
        const auto snapshot =
            odometry_
                ->map()
                .surfelSnapshot();

        const std::size_t all =
            publishSurfelLayer(
                snapshot,
                timestamp_ns,
                StabilityLayer::All,
                map_pub_
            );

        const std::size_t persistent =
            publishSurfelLayer(
                snapshot,
                timestamp_ns,
                StabilityLayer::Persistent,
                map_persistent_pub_
            );

        const std::size_t transient =
            publishSurfelLayer(
                snapshot,
                timestamp_ns,
                StabilityLayer::Transient,
                map_transient_pub_
            );

        const std::size_t dynamic =
            publishSurfelLayer(
                snapshot,
                timestamp_ns,
                StabilityLayer::Dynamic,
                map_dynamic_pub_
            );

        if (
            force ||
            successful_scans_ % 50 == 0
        ) {
            RCLCPP_INFO(
                get_logger(),
                "[MAP VIZ] all=%zu "
                "persistent=%zu transient=%zu "
                "dynamic=%zu unclassified=%zu",
                all,
                persistent,
                transient,
                dynamic,
                all >=
                    persistent +
                    transient +
                    dynamic
                    ? all -
                        persistent -
                        transient -
                        dynamic
                    : 0
            );
        }
    }

    void publishOdometry(
        const Pose& pose,
        const ImuState& state,
        const std::uint64_t timestamp_ns
    ) {
        nav_msgs::msg::Odometry msg;

        msg.header.stamp =
            rosStamp(
                timestamp_ns
            );

        msg.header.frame_id =
            "our_lio_init";

        msg.child_frame_id =
            "our_lio_imu";

        msg.pose.pose.position.x =
            pose.translation.x();

        msg.pose.pose.position.y =
            pose.translation.y();

        msg.pose.pose.position.z =
            pose.translation.z();

        Eigen::Quaterniond quaternion(
            pose.rotation
        );

        quaternion.normalize();

        msg.pose.pose.orientation.x =
            quaternion.x();

        msg.pose.pose.orientation.y =
            quaternion.y();

        msg.pose.pose.orientation.z =
            quaternion.z();

        msg.pose.pose.orientation.w =
            quaternion.w();

        msg.twist.twist.linear.x =
            state.velocity.x();

        msg.twist.twist.linear.y =
            state.velocity.y();

        msg.twist.twist.linear.z =
            state.velocity.z();

        odom_pub_->publish(
            msg
        );
    }

    void publishRegisteredCloud(
        const PointCloud& cloud,
        const Pose& pose,
        const std::uint64_t timestamp_ns
    ) {
        sensor_msgs::msg::PointCloud2 msg;

        msg.header.stamp =
            rosStamp(
                timestamp_ns
            );

        msg.header.frame_id =
            "our_lio_init";

        sensor_msgs::PointCloud2Modifier modifier(
            msg
        );

        modifier.setPointCloud2FieldsByString(
            1,
            "xyz"
        );

        modifier.resize(
            cloud.size()
        );

        sensor_msgs::PointCloud2Iterator<float>
            iter_x(
                msg,
                "x"
            );

        sensor_msgs::PointCloud2Iterator<float>
            iter_y(
                msg,
                "y"
            );

        sensor_msgs::PointCloud2Iterator<float>
            iter_z(
                msg,
                "z"
            );

        for (const auto& point : cloud) {
            const Vec3 world =
                pose.transform(
                    point.position
                );

            *iter_x =
                static_cast<float>(
                    world.x()
                );

            *iter_y =
                static_cast<float>(
                    world.y()
                );

            *iter_z =
                static_cast<float>(
                    world.z()
                );

            ++iter_x;
            ++iter_y;
            ++iter_z;
        }

        cloud_pub_->publish(
            msg
        );
    }

    void writeTrajectory(
        const std::uint64_t timestamp_ns,
        const Pose& pose
    ) {
        Eigen::Quaterniond quaternion(
            pose.rotation
        );

        quaternion.normalize();

        const std::uint64_t sec =
            timestamp_ns /
            1000000000ULL;

        const std::uint64_t nsec =
            timestamp_ns %
            1000000000ULL;

        trajectory_
            << sec
            << '.'
            << std::setw(9)
            << std::setfill('0')
            << nsec
            << std::setfill(' ')
            << ' '
            << std::setprecision(12)
            << pose.translation.x()
            << ' '
            << pose.translation.y()
            << ' '
            << pose.translation.z()
            << ' '
            << quaternion.x()
            << ' '
            << quaternion.y()
            << ' '
            << quaternion.z()
            << ' '
            << quaternion.w()
            << '\n';

        trajectory_.flush();
    }

    void writeInitializationDiagnostics(
        const PendingScan& scan,
        const ImuState& state
    ) {
        Eigen::Quaterniond quaternion(
            state.pose.rotation
        );

        diagnostics_
            << scan.max_timestamp_ns
            << ",initialize,1,"
            << scan.source_points
            << ','
            << scan.filtered_points
            << ",0,0,0,0,0,1,"
            << odometry_->map().voxelCount()
            << ",0,1,0,0,"
            << scan.preprocess_ms
            << ",0,"
            << scan.preprocess_ms
            << ','
            << state.pose.translation.x()
            << ','
            << state.pose.translation.y()
            << ','
            << state.pose.translation.z()
            << ','
            << quaternion.x()
            << ','
            << quaternion.y()
            << ','
            << quaternion.z()
            << ','
            << quaternion.w()
            << ','
            << state.gyro_bias.x()
            << ','
            << state.gyro_bias.y()
            << ','
            << state.gyro_bias.z()
            << '\n';

        diagnostics_.flush();
    }

    void writeDiagnostics(
        const PendingScan& scan,
        const TightlyCoupledLioResult& result,
        const double core_ms,
        const bool success
    ) {
        Pose pose =
            success
                ? result.corrected_pose
                : odometry_->state().pose;

        Eigen::Quaterniond quaternion(
            pose.rotation
        );

        quaternion.normalize();

        const Vec3 gyro_bias =
            success
                ? result.estimated_gyro_bias
                : odometry_->state().gyro_bias;

        diagnostics_
            << scan.max_timestamp_ns
            << ",process,"
            << (success ? 1 : 0)
            << ','
            << scan.source_points
            << ','
            << scan.cloud.size()
            << ','
            << result.deskew.corrected_points
            << ','
            << result.deskew.dropped_points
            << ','
            << result
                .lidar_linearization
                .correspondences
            << ','
            << result
                .lidar_linearization
                .mean_absolute_residual
            << ','
            << result
                .lidar_linearization
                .mean_effective_std
            << ','
            << result
                .lidar_linearization
                .mean_stability_weight
            << ','
            << result.map_voxels
            << ','
            << result.stability_evidence_voxels
            << ','
            << result.mean_map_fusion_weight
            << ','
            << result.map_fusion_matched_points
            << ','
            << result.map_fusion_unmatched_points
            << ','
            << scan.preprocess_ms
            << ','
            << core_ms
            << ','
            << scan.preprocess_ms + core_ms
            << ','
            << pose.translation.x()
            << ','
            << pose.translation.y()
            << ','
            << pose.translation.z()
            << ','
            << quaternion.x()
            << ','
            << quaternion.y()
            << ','
            << quaternion.z()
            << ','
            << quaternion.w()
            << ','
            << gyro_bias.x()
            << ','
            << gyro_bias.y()
            << ','
            << gyro_bias.z()
            << '\n';

        diagnostics_.flush();
    }

    void writeNormalMotionTrackTelemetry(
        const std::uint64_t timestamp_ns
    ) {
        if (!normal_motion_tracks_) {
            return;
        }

        if (
            successful_scans_ %
                normal_motion_tracks_every_n_scans_ !=
            0
        ) {
            return;
        }

        const auto& tracks =
            odometry_
                ->normalMotionTracks()
                .tracks();

        for (const auto& track : tracks) {
            /*
             * A one-sample track has no motion
             * observation yet.
             */
            if (!track.velocity_initialized) {
                continue;
            }

            if (
                !std::isfinite(
                    track.normal_velocity_mps
                ) ||
                !std::isfinite(
                    track
                        .mean_abs_velocity_innovation_mps
                )
            ) {
                continue;
            }

            const auto surfel =
                odometry_
                    ->map()
                    .findSurfel(
                        track.key
                    );

            const bool has_map_surfel =
                surfel.has_value() &&
                surfel->valid;

            double p_persistent = 0.0;
            double p_transient = 0.0;
            double p_dynamic = 0.0;
            std::size_t stability_updates = 0;
            double map_persistence_trust = 0.0;

            if (has_map_surfel) {
                p_persistent =
                    surfel->stability.persistent;

                p_transient =
                    surfel->stability.transient;

                p_dynamic =
                    surfel->stability.dynamic;

                stability_updates =
                    surfel->stability_updates;

                map_persistence_trust =
                    surfel->map_persistence_trust;
            }

            normal_motion_tracks_
                << timestamp_ns
                << ','
                << successful_scans_
                << ','
                << track.id
                << ','
                << track.key.x
                << ','
                << track.key.y
                << ','
                << track.key.z
                << ','
                << track.position.x()
                << ','
                << track.position.y()
                << ','
                << track.position.z()
                << ','
                << track.normal.x()
                << ','
                << track.normal.y()
                << ','
                << track.normal.z()
                << ','
                << track.last_velocity_observation_mps
                << ','
                << track.last_normal_position_std_m
                << ','
                << track.last_velocity_observation_std_mps
                << ','
                << (
                    track.has_velocity_observation_std
                    ? 1
                    : 0
                )
                << ','
                << track.normal_velocity_mps
                << ','
                << track.mean_abs_velocity_innovation_mps
                << ','
                << track.age_updates
                << ','
                << track.velocity_updates
                << ','
                << track.missed_updates
                << ','
                << (has_map_surfel ? 1 : 0)
                << ','
                << p_persistent
                << ','
                << p_transient
                << ','
                << p_dynamic
                << ','
                << stability_updates
                << ','
                << map_persistence_trust
                << '\n';
        }

        normal_motion_tracks_.flush();
    }

    void writeNormalMotionSurfelTelemetry(
        const std::uint64_t timestamp_ns
    ) {
        if (!normal_motion_surfels_) {
            return;
        }

        if (
            successful_scans_ %
                normal_motion_surfels_every_n_scans_ !=
            0
        ) {
            return;
        }

        const auto snapshot =
            odometry_
                ->map()
                .surfelEntriesSnapshot();

        for (const auto& entry : snapshot) {
            const auto& surfel =
                entry.surfel;

            const auto& motion =
                surfel.normal_motion;

            /*
             * Need at least two temporal residual
             * observations before a velocity exists.
             */
            if (motion.velocity_updates == 0) {
                continue;
            }

            if (
                !std::isfinite(
                    motion.normal_velocity_mps
                ) ||
                !std::isfinite(
                    motion.normal_velocity_variance
                )
            ) {
                continue;
            }

            normal_motion_surfels_
                << timestamp_ns
                << ','
                << successful_scans_
                << ','
                << entry.key.x
                << ','
                << entry.key.y
                << ','
                << entry.key.z
                << ','
                << surfel.mean.x()
                << ','
                << surfel.mean.y()
                << ','
                << surfel.mean.z()
                << ','
                << surfel.normal.x()
                << ','
                << surfel.normal.y()
                << ','
                << surfel.normal.z()
                << ','
                << motion.last_signed_residual_m
                << ','
                << motion.last_velocity_observation_mps
                << ','
                << motion.normal_velocity_mps
                << ','
                << motion.normal_velocity_variance
                << ','
                << motion.residual_updates
                << ','
                << motion.velocity_updates
                << ','
                << surfel.stability.persistent
                << ','
                << surfel.stability.transient
                << ','
                << surfel.stability.dynamic
                << ','
                << surfel.stability_updates
                << ','
                << surfel.map_persistence_trust
                << '\n';
        }

        normal_motion_surfels_.flush();
    }

    void writeNormalMotionTelemetry(
        const std::uint64_t timestamp_ns
    ) {
        /*
         * V2-A is observer-only.
         *
         * This function executes only AFTER the core
         * process() call completed successfully.
         *
         * It therefore cannot affect the current
         * ESKF correction or map update.
         */
        if (!normal_motion_) {
            return;
        }

        const auto snapshot =
            odometry_
                ->map()
                .surfelSnapshot();

        struct ClassStats {
            std::size_t count = 0;

            double abs_velocity_sum = 0.0;

            double variance_sum = 0.0;

            void add(
                const double abs_velocity,
                const double variance
            ) {
                ++count;

                abs_velocity_sum +=
                    abs_velocity;

                variance_sum +=
                    variance;
            }

            [[nodiscard]]
            double meanAbsVelocity() const {
                return
                    count > 0
                        ? abs_velocity_sum /
                            static_cast<double>(
                                count
                            )
                        : 0.0;
            }

            [[nodiscard]]
            double meanVariance() const {
                return
                    count > 0
                        ? variance_sum /
                            static_cast<double>(
                                count
                            )
                        : 0.0;
            }
        };

        std::size_t motion_surfels = 0;

        std::size_t velocity_trained_surfels = 0;

        std::size_t classified_surfels = 0;

        double velocity_sum = 0.0;

        double abs_velocity_sum = 0.0;

        double variance_sum = 0.0;

        double max_abs_velocity = 0.0;

        std::vector<double> abs_velocities;

        std::vector<double> variances;

        abs_velocities.reserve(
            snapshot.size()
        );

        variances.reserve(
            snapshot.size()
        );

        ClassStats persistent;

        ClassStats transient;

        ClassStats dynamic;

        for (const auto& surfel : snapshot) {
            const auto& motion =
                surfel.normal_motion;

            if (!motion.initialized) {
                continue;
            }

            ++motion_surfels;

            /*
             * The first residual observation has no
             * temporal derivative yet.
             */
            if (motion.velocity_updates == 0) {
                continue;
            }

            const double velocity =
                motion.normal_velocity_mps;

            const double variance =
                motion.normal_velocity_variance;

            if (
                !std::isfinite(velocity) ||
                !std::isfinite(variance)
            ) {
                continue;
            }

            ++velocity_trained_surfels;

            const double abs_velocity =
                std::abs(
                    velocity
                );

            velocity_sum +=
                velocity;

            abs_velocity_sum +=
                abs_velocity;

            variance_sum +=
                variance;

            max_abs_velocity =
                std::max(
                    max_abs_velocity,
                    abs_velocity
                );

            abs_velocities.push_back(
                abs_velocity
            );

            variances.push_back(
                variance
            );

            /*
             * Classification is diagnostic only.
             *
             * Avoid classifying fresh surfels whose
             * P/P/T/D posterior has not received the
             * normal three temporal updates yet.
             */
            if (surfel.stability_updates < 3) {
                continue;
            }

            ++classified_surfels;

            const auto& stability =
                surfel.stability;

            if (
                stability.persistent >=
                    stability.transient &&
                stability.persistent >=
                    stability.dynamic
            ) {
                persistent.add(
                    abs_velocity,
                    variance
                );
            } else if (
                stability.transient >=
                    stability.dynamic
            ) {
                transient.add(
                    abs_velocity,
                    variance
                );
            } else {
                dynamic.add(
                    abs_velocity,
                    variance
                );
            }
        }

        const auto percentile =
            [](
                std::vector<double> values,
                const double q
            ) -> double {
                if (values.empty()) {
                    return 0.0;
                }

                std::sort(
                    values.begin(),
                    values.end()
                );

                const double position =
                    std::clamp(
                        q,
                        0.0,
                        1.0
                    ) *
                    static_cast<double>(
                        values.size() - 1
                    );

                const std::size_t lower =
                    static_cast<std::size_t>(
                        std::floor(
                            position
                        )
                    );

                const std::size_t upper =
                    static_cast<std::size_t>(
                        std::ceil(
                            position
                        )
                    );

                if (lower == upper) {
                    return values[lower];
                }

                const double alpha =
                    position -
                    static_cast<double>(
                        lower
                    );

                return
                    values[lower] *
                        (1.0 - alpha) +
                    values[upper] *
                        alpha;
            };

        const double denominator =
            velocity_trained_surfels > 0
                ? static_cast<double>(
                    velocity_trained_surfels
                )
                : 1.0;

        const double mean_velocity =
            velocity_trained_surfels > 0
                ? velocity_sum /
                    denominator
                : 0.0;

        const double mean_abs_velocity =
            velocity_trained_surfels > 0
                ? abs_velocity_sum /
                    denominator
                : 0.0;

        const double mean_variance =
            velocity_trained_surfels > 0
                ? variance_sum /
                    denominator
                : 0.0;

        const double median_abs_velocity =
            percentile(
                abs_velocities,
                0.50
            );

        const double p95_abs_velocity =
            percentile(
                abs_velocities,
                0.95
            );

        const double median_variance =
            percentile(
                variances,
                0.50
            );

        normal_motion_
            << timestamp_ns
            << ','
            << successful_scans_
            << ','
            << motion_surfels
            << ','
            << velocity_trained_surfels
            << ','
            << classified_surfels
            << ','
            << mean_velocity
            << ','
            << mean_abs_velocity
            << ','
            << median_abs_velocity
            << ','
            << p95_abs_velocity
            << ','
            << max_abs_velocity
            << ','
            << mean_variance
            << ','
            << median_variance
            << ','
            << persistent.count
            << ','
            << persistent.meanAbsVelocity()
            << ','
            << persistent.meanVariance()
            << ','
            << transient.count
            << ','
            << transient.meanAbsVelocity()
            << ','
            << transient.meanVariance()
            << ','
            << dynamic.count
            << ','
            << dynamic.meanAbsVelocity()
            << ','
            << dynamic.meanVariance()
            << '\n';

        normal_motion_.flush();
    }

    void pruneImuBuffer() {
        if (
            !odometry_->initialized() ||
            imu_buffer_.size() < 3
        ) {
            return;
        }

        /*
         * Retain one sample before the persistent state
         * timestamp so endpoint interpolation remains
         * possible.
         */
        while (
            imu_buffer_.size() >= 3 &&
            imu_buffer_[1].timestamp_ns <
                previous_reference_ns_
        ) {
            imu_buffer_.pop_front();
        }
    }

public:
    void exportFinalMap() {
        if (final_map_path_.empty()) {
            return;
        }

        if (!odometry_) {
            RCLCPP_WARN(
                get_logger(),
                "final map export skipped: odometry is not initialized"
            );
            return;
        }

        const std::filesystem::path output_path(
            final_map_path_
        );

        if (
            output_path.has_parent_path() &&
            !output_path.parent_path().empty()
        ) {
            std::filesystem::create_directories(
                output_path.parent_path()
            );
        }

        std::ofstream out(
            final_map_path_,
            std::ios::out |
            std::ios::trunc
        );

        if (!out) {
            RCLCPP_ERROR(
                get_logger(),
                "cannot open final map CSV: %s",
                final_map_path_.c_str()
            );
            return;
        }

        out
            << "x,y,z,"
            << "nx,ny,nz,"
            << "cov_xx,cov_xy,cov_xz,"
            << "cov_yx,cov_yy,cov_yz,"
            << "cov_zx,cov_zy,cov_zz,"
            << "observations,"
            << "effective_observations,"
            << "planarity,"
            << "valid,"
            << "p_persistent,"
            << "p_transient,"
            << "p_dynamic,"
            << "stability_updates,"
            << "map_persistence_trust,"
            << "map_persistence_updates"
            << '\n';

        out << std::setprecision(17);

        const auto snapshot =
            odometry_
                ->map()
                .surfelSnapshot();

        std::size_t written = 0;

        for (const auto& surfel : snapshot) {
            out
                << surfel.mean.x() << ','
                << surfel.mean.y() << ','
                << surfel.mean.z() << ','

                << surfel.normal.x() << ','
                << surfel.normal.y() << ','
                << surfel.normal.z() << ','

                << surfel.covariance(0, 0) << ','
                << surfel.covariance(0, 1) << ','
                << surfel.covariance(0, 2) << ','
                << surfel.covariance(1, 0) << ','
                << surfel.covariance(1, 1) << ','
                << surfel.covariance(1, 2) << ','
                << surfel.covariance(2, 0) << ','
                << surfel.covariance(2, 1) << ','
                << surfel.covariance(2, 2) << ','

                << surfel.observations << ','
                << surfel.effective_observations << ','
                << surfel.planarity << ','
                << (surfel.valid ? 1 : 0) << ','

                << surfel.stability.persistent << ','
                << surfel.stability.transient << ','
                << surfel.stability.dynamic << ','

                << surfel.stability_updates << ','
                << surfel.map_persistence_trust << ','
                << surfel.map_persistence_updates
                << '\n';

            ++written;
        }

        out.flush();

        RCLCPP_INFO(
            get_logger(),
            "final_map_csv=%s surfels=%zu",
            final_map_path_.c_str(),
            written
        );
    }

private:
    std::unique_ptr<
        TightlyCoupledLioOdometry
    > odometry_;

    rclcpp::Publisher<
        nav_msgs::msg::Odometry
    >::SharedPtr odom_pub_;

    rclcpp::Publisher<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr cloud_pub_;

    rclcpp::Publisher<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr map_pub_;

    rclcpp::Publisher<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr map_persistent_pub_;

    rclcpp::Publisher<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr map_transient_pub_;

    rclcpp::Publisher<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr map_dynamic_pub_;

    rclcpp::Subscription<
        sensor_msgs::msg::Imu
    >::SharedPtr imu_sub_;

    rclcpp::Subscription<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr lidar_sub_;

    std::deque<RawImu>
        imu_buffer_;

    std::deque<PendingScan>
        pending_scans_;

    bool imu_initialized_ =
        false;

    bool first_lidar_reported_ =
        false;

    std::uint64_t imu_init_start_ns_ =
        0;

    std::size_t imu_init_count_ =
        0;

    Vec3 imu_init_acceleration_sum_ =
        Vec3::Zero();

    Vec3 imu_init_gyro_sum_ =
        Vec3::Zero();

    double acceleration_scale_ =
        kGravity;

    Vec3 initial_gravity_ =
        Vec3(
            0.0,
            0.0,
            -kGravity
        );

    Vec3 initial_gyro_bias_ =
        Vec3::Zero();

    std::uint64_t previous_reference_ns_ =
        0;

    Vec3 lidar_to_imu_translation_ =
        Vec3::Zero();

    double imu_init_seconds_ =
        1.0;

    double blind_distance_m_ =
        0.5;

    int point_stride_ =
        2;

    std::string stability_profile_ =
        "full";

    bool reliable_input_ =
        false;

    bool publish_map_ =
        true;

    std::size_t map_publish_every_n_scans_ =
        10;

    std::string diagnostics_path_;
    std::string trajectory_path_;
    std::string final_map_path_;
    std::string normal_motion_path_;
    std::string normal_motion_surfels_path_;
    std::string normal_motion_tracks_path_;

    std::ofstream diagnostics_;
    std::ofstream trajectory_;
    std::ofstream normal_motion_;
    std::ofstream normal_motion_surfels_;
    std::ofstream normal_motion_tracks_;

    std::size_t normal_motion_surfels_every_n_scans_ = 5;

    bool normal_motion_tracks_enabled_ = false;

    std::size_t normal_motion_tracks_every_n_scans_ = 5;

    std::size_t processed_scans_ =
        0;

    std::size_t successful_scans_ =
        0;

    std::size_t failed_scans_ =
        0;

    std::size_t old_points_removed_total_ =
        0;

    std::size_t old_points_removed_max_ =
        0;

    double core_time_sum_ms_ =
        0.0;

    double preprocess_time_sum_ms_ =
        0.0;
};

int main(
    int argc,
    char** argv
) {
    rclcpp::init(
        argc,
        argv
    );

    auto node =
        std::make_shared<
            OurLioRos2Runner
        >();

    rclcpp::spin(
        node
    );

    node->exportFinalMap();

    rclcpp::shutdown();

    return 0;
}
