#!/usr/bin/env python3

import argparse
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy


class TumRecorder(Node):
    def __init__(self, topic: str, output: Path):
        super().__init__("odom_to_tum_recorder")

        self.output = output.open("w", buffering=1)

        qos = QoSProfile(depth=100)
        qos.reliability = ReliabilityPolicy.RELIABLE

        self.count = 0

        self.sub = self.create_subscription(
            Odometry,
            topic,
            self.callback,
            qos,
        )

        self.get_logger().info(
            f"recording {topic} -> {output}"
        )

    def callback(self, msg: Odometry):
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        self.output.write(
            f"{t:.9f} "
            f"{p.x:.12g} {p.y:.12g} {p.z:.12g} "
            f"{q.x:.12g} {q.y:.12g} "
            f"{q.z:.12g} {q.w:.12g}\n"
        )

        self.count += 1

        if self.count % 100 == 0:
            self.get_logger().info(
                f"written={self.count}"
            )

    def destroy_node(self):
        self.get_logger().info(
            f"final samples={self.count}"
        )
        self.output.close()
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--topic",
        default="/aft_mapped_to_init",
    )
    parser.add_argument(
        "--output",
        required=True,
    )
    args = parser.parse_args()

    rclpy.init()

    node = TumRecorder(
        args.topic,
        Path(args.output),
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
