#include <cstdint>
#include <memory>
#include <string>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include <rclcpp/rclcpp.hpp>

#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>


class OurLioOdometryTfBridge final
    : public rclcpp::Node {

public:

    OurLioOdometryTfBridge()
        : rclcpp::Node(
            "our_lio_odometry_tf_bridge"
        ) {

        world_frame_ =
            declare_parameter<std::string>(
                "world_frame",
                "our_lio_init"
            );

        imu_frame_ =
            declare_parameter<std::string>(
                "imu_frame",
                "our_lio_imu"
            );

        lidar_frame_ =
            declare_parameter<std::string>(
                "lidar_frame",
                "livox_frame"
            );

        extrinsic_tx_ =
            declare_parameter<double>(
                "extrinsic_tx",
                -0.011
            );

        extrinsic_ty_ =
            declare_parameter<double>(
                "extrinsic_ty",
                -0.02329
            );

        extrinsic_tz_ =
            declare_parameter<double>(
                "extrinsic_tz",
                0.04412
            );

        tf_broadcaster_ =
            std::make_unique<
                tf2_ros::TransformBroadcaster
            >(
                *this
            );

        static_tf_broadcaster_ =
            std::make_unique<
                tf2_ros::StaticTransformBroadcaster
            >(
                *this
            );

        publishLidarExtrinsic();

        auto qos =
            rclcpp::QoS(
                50
            );

        qos.reliable();

        odom_sub_ =
            create_subscription<
                nav_msgs::msg::Odometry
            >(
                "/our_lio/odometry",
                qos,
                std::bind(
                    &OurLioOdometryTfBridge::onOdometry,
                    this,
                    std::placeholders::_1
                )
            );

        RCLCPP_INFO(
            get_logger(),
            "OUR-LIO TF bridge started"
        );

        RCLCPP_INFO(
            get_logger(),
            "TF: %s -> %s -> %s",
            world_frame_.c_str(),
            imu_frame_.c_str(),
            lidar_frame_.c_str()
        );

        RCLCPP_INFO(
            get_logger(),
            "LiDAR extrinsic T=[%.5f %.5f %.5f]",
            extrinsic_tx_,
            extrinsic_ty_,
            extrinsic_tz_
        );
    }

private:

    void publishLidarExtrinsic() {

        geometry_msgs::msg::TransformStamped tf;

        tf.header.stamp =
            now();

        tf.header.frame_id =
            imu_frame_;

        tf.child_frame_id =
            lidar_frame_;

        /*
         * FAST-LIVO2 convention:
         *
         * p_IMU =
         *     R_LI * p_LIDAR +
         *     T_LI
         *
         * Current MID-360 configuration uses
         * identity R_LI.
         */
        tf.transform.translation.x =
            extrinsic_tx_;

        tf.transform.translation.y =
            extrinsic_ty_;

        tf.transform.translation.z =
            extrinsic_tz_;

        tf.transform.rotation.x =
            0.0;

        tf.transform.rotation.y =
            0.0;

        tf.transform.rotation.z =
            0.0;

        tf.transform.rotation.w =
            1.0;

        static_tf_broadcaster_
            ->sendTransform(
                tf
            );
    }


    void onOdometry(
        const nav_msgs::msg::Odometry::SharedPtr msg
    ) {

        geometry_msgs::msg::TransformStamped tf;

        tf.header.stamp =
            msg->header.stamp;

        /*
         * Use canonical OUR-LIO frame names,
         * independent of incomplete child_frame_id
         * in historical messages.
         */
        tf.header.frame_id =
            world_frame_;

        tf.child_frame_id =
            imu_frame_;

        tf.transform.translation.x =
            msg->pose.pose.position.x;

        tf.transform.translation.y =
            msg->pose.pose.position.y;

        tf.transform.translation.z =
            msg->pose.pose.position.z;

        tf.transform.rotation =
            msg->pose.pose.orientation;

        tf_broadcaster_
            ->sendTransform(
                tf
            );
    }


    std::string world_frame_;
    std::string imu_frame_;
    std::string lidar_frame_;

    double extrinsic_tx_ = -0.011;
    double extrinsic_ty_ = -0.02329;
    double extrinsic_tz_ = 0.04412;

    rclcpp::Subscription<
        nav_msgs::msg::Odometry
    >::SharedPtr odom_sub_;

    std::unique_ptr<
        tf2_ros::TransformBroadcaster
    > tf_broadcaster_;

    std::unique_ptr<
        tf2_ros::StaticTransformBroadcaster
    > static_tf_broadcaster_;
};


int main(
    int argc,
    char** argv
) {

    rclcpp::init(
        argc,
        argv
    );

    rclcpp::spin(
        std::make_shared<
            OurLioOdometryTfBridge
        >()
    );

    rclcpp::shutdown();

    return 0;
}
