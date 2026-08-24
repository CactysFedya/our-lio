#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace {

std::uint64_t stampNs(
    const builtin_interfaces::msg::Time& stamp
) {
    return
        static_cast<std::uint64_t>(stamp.sec) *
            1000000000ULL +
        static_cast<std::uint64_t>(stamp.nanosec);
}

std::string datatypeName(std::uint8_t type) {
    using PF = sensor_msgs::msg::PointField;

    switch (type) {
    case PF::INT8:
        return "INT8";
    case PF::UINT8:
        return "UINT8";
    case PF::INT16:
        return "INT16";
    case PF::UINT16:
        return "UINT16";
    case PF::INT32:
        return "INT32";
    case PF::UINT32:
        return "UINT32";
    case PF::FLOAT32:
        return "FLOAT32";
    case PF::FLOAT64:
        return "FLOAT64";
    default:
        return "UNKNOWN";
    }
}

bool looksLikeTimeField(
    const std::string& name
) {
    return
        name == "time" ||
        name == "t" ||
        name == "timestamp" ||
        name == "offset_time" ||
        name == "relative_time" ||
        name == "curvature";
}

double messageRate(
    std::size_t count,
    std::uint64_t first_ns,
    std::uint64_t last_ns
) {
    if (
        count < 2 ||
        last_ns <= first_ns
    ) {
        return 0.0;
    }

    return
        static_cast<double>(count - 1) *
        1e9 /
        static_cast<double>(
            last_ns - first_ns
        );
}

} // namespace

class OurLioInputProbe final
    : public rclcpp::Node {

public:
    OurLioInputProbe()
        : Node("our_lio_input_probe") {

        lidar_sub_ =
            create_subscription<
                sensor_msgs::msg::PointCloud2
            >(
                "/livox/lidar",
                rclcpp::SensorDataQoS(),
                [this](
                    sensor_msgs::msg::PointCloud2::
                        ConstSharedPtr msg
                ) {
                    onLidar(*msg);
                }
            );

        imu_sub_ =
            create_subscription<
                sensor_msgs::msg::Imu
            >(
                "/livox/imu",
                rclcpp::SensorDataQoS(),
                [this](
                    sensor_msgs::msg::Imu::
                        ConstSharedPtr msg
                ) {
                    onImu(*msg);
                }
            );

        RCLCPP_INFO(
            get_logger(),
            "Waiting for /livox/lidar and /livox/imu"
        );
    }

private:
    void onLidar(
        const sensor_msgs::msg::PointCloud2& msg
    ) {
        const auto timestamp_ns =
            stampNs(msg.header.stamp);

        if (lidar_count_ == 0) {
            first_lidar_ns_ = timestamp_ns;

            RCLCPP_INFO(
                get_logger(),
                "===== FIRST LIDAR MESSAGE ====="
            );

            RCLCPP_INFO(
                get_logger(),
                "frame_id=%s",
                msg.header.frame_id.c_str()
            );

            RCLCPP_INFO(
                get_logger(),
                "stamp_ns=%llu",
                static_cast<unsigned long long>(
                    timestamp_ns
                )
            );

            RCLCPP_INFO(
                get_logger(),
                "width=%u height=%u points=%llu",
                msg.width,
                msg.height,
                static_cast<unsigned long long>(
                    static_cast<std::uint64_t>(
                        msg.width
                    ) *
                    static_cast<std::uint64_t>(
                        msg.height
                    )
                )
            );

            RCLCPP_INFO(
                get_logger(),
                "point_step=%u row_step=%u "
                "bigendian=%s dense=%s",
                msg.point_step,
                msg.row_step,
                msg.is_bigendian ? "true" : "false",
                msg.is_dense ? "true" : "false"
            );

            bool found_time = false;

            for (
                std::size_t i = 0;
                i < msg.fields.size();
                ++i
            ) {
                const auto& field =
                    msg.fields[i];

                const bool time_like =
                    looksLikeTimeField(
                        field.name
                    );

                found_time =
                    found_time ||
                    time_like;

                RCLCPP_INFO(
                    get_logger(),
                    "field[%zu]: "
                    "name=%s offset=%u "
                    "type=%s count=%u%s",
                    i,
                    field.name.c_str(),
                    field.offset,
                    datatypeName(
                        field.datatype
                    ).c_str(),
                    field.count,
                    time_like
                        ? "  <== TIME CANDIDATE"
                        : ""
                );
            }

            if (!found_time) {
                RCLCPP_WARN(
                    get_logger(),
                    "No obvious per-point "
                    "time field found"
                );
            }
        }

        last_lidar_ns_ = timestamp_ns;
        ++lidar_count_;

        if (lidar_count_ == 30) {
            printSummary();

            rclcpp::shutdown();
        }
    }

    void onImu(
        const sensor_msgs::msg::Imu& msg
    ) {
        const auto timestamp_ns =
            stampNs(msg.header.stamp);

        if (imu_count_ == 0) {
            first_imu_ns_ = timestamp_ns;

            RCLCPP_INFO(
                get_logger(),
                "===== FIRST IMU MESSAGE ====="
            );

            RCLCPP_INFO(
                get_logger(),
                "frame_id=%s stamp_ns=%llu",
                msg.header.frame_id.c_str(),
                static_cast<unsigned long long>(
                    timestamp_ns
                )
            );

            RCLCPP_INFO(
                get_logger(),
                "accel=[%.9f %.9f %.9f]",
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z
            );

            RCLCPP_INFO(
                get_logger(),
                "gyro=[%.9f %.9f %.9f]",
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z
            );
        }

        last_imu_ns_ = timestamp_ns;
        ++imu_count_;
    }

    void printSummary() const {
        RCLCPP_INFO(
            get_logger(),
            "===== INPUT SUMMARY ====="
        );

        RCLCPP_INFO(
            get_logger(),
            "LiDAR messages=%zu rate=%.3f Hz",
            lidar_count_,
            messageRate(
                lidar_count_,
                first_lidar_ns_,
                last_lidar_ns_
            )
        );

        RCLCPP_INFO(
            get_logger(),
            "IMU messages=%zu rate=%.3f Hz",
            imu_count_,
            messageRate(
                imu_count_,
                first_imu_ns_,
                last_imu_ns_
            )
        );

        const auto lidar_imu_delta_ns =
            static_cast<std::int64_t>(
                last_lidar_ns_
            ) -
            static_cast<std::int64_t>(
                last_imu_ns_
            );

        RCLCPP_INFO(
            get_logger(),
            "last lidar-imu stamp delta=%.6f s",
            static_cast<double>(
                lidar_imu_delta_ns
            ) * 1e-9
        );
    }

    rclcpp::Subscription<
        sensor_msgs::msg::PointCloud2
    >::SharedPtr lidar_sub_;

    rclcpp::Subscription<
        sensor_msgs::msg::Imu
    >::SharedPtr imu_sub_;

    std::size_t lidar_count_ = 0;
    std::size_t imu_count_ = 0;

    std::uint64_t first_lidar_ns_ = 0;
    std::uint64_t last_lidar_ns_ = 0;

    std::uint64_t first_imu_ns_ = 0;
    std::uint64_t last_imu_ns_ = 0;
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
            OurLioInputProbe
        >();

    rclcpp::spin(
        node
    );

    return 0;
}
