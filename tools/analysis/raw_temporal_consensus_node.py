#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    HistoryPolicy,
)

from sensor_msgs.msg import PointCloud2


class RawTemporalConsensusNode(Node):
    def __init__(
        self,
        output_csv: Path,
        voxel_size: float,
        stride: int,
        scans_per_bin: int,
    ):
        super().__init__("raw_temporal_consensus")

        self.output_csv = output_csv
        self.voxel_size = voxel_size
        self.stride = stride
        self.scans_per_bin = scans_per_bin

        self.translation = np.array(
            [-0.011, -0.02329, 0.04412],
            dtype=np.float64,
        )

        self.scan_count = 0
        self.raw_point_count = 0
        self.accepted_point_count = 0

        # key -> [scan_count, point_count, temporal_bin_mask]
        self.voxels = {}

        self.first_header_ns = None
        self.last_header_ns = None

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=256,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.subscription = self.create_subscription(
            PointCloud2,
            "/livox/lidar",
            self.on_cloud,
            qos,
        )

        self.get_logger().info(
            "raw temporal consensus collector started"
        )
        self.get_logger().info(
            f"voxel_size={self.voxel_size:.3f} "
            f"stride={self.stride} "
            f"scans_per_bin={self.scans_per_bin}"
        )

    @staticmethod
    def stamp_ns(msg):
        return (
            int(msg.header.stamp.sec) * 1_000_000_000
            + int(msg.header.stamp.nanosec)
        )

    @staticmethod
    def xyz_offsets(msg):
        fields = {f.name: f for f in msg.fields}

        for name in ("x", "y", "z"):
            if name not in fields:
                raise RuntimeError(
                    f"PointCloud2 field '{name}' missing"
                )

        return (
            fields["x"].offset,
            fields["y"].offset,
            fields["z"].offset,
        )

    def on_cloud(self, msg):
        if msg.is_bigendian:
            raise RuntimeError(
                "big-endian PointCloud2 unsupported"
            )

        stamp = self.stamp_ns(msg)

        if self.first_header_ns is None:
            self.first_header_ns = stamp

        self.last_header_ns = stamp

        xoff, yoff, zoff = self.xyz_offsets(msg)

        dtype = np.dtype({
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [xoff, yoff, zoff],
            "itemsize": msg.point_step,
        })

        count = int(msg.width) * int(msg.height)

        points = np.frombuffer(
            msg.data,
            dtype=dtype,
            count=count,
        )[::self.stride]

        xyz = np.column_stack(
            (points["x"], points["y"], points["z"])
        ).astype(
            np.float64,
            copy=False,
        )

        self.raw_point_count += len(xyz)

        xyz = xyz[
            np.isfinite(xyz).all(axis=1)
        ]

        radius2 = np.einsum(
            "ij,ij->i",
            xyz,
            xyz,
        )

        xyz = xyz[
            radius2 >= 0.5 * 0.5
        ]

        # Platform is physically stationary.
        xyz = xyz + self.translation

        self.accepted_point_count += len(xyz)

        keys = np.floor(
            xyz / self.voxel_size
        ).astype(np.int64)

        temporal_bin = (
            self.scan_count // self.scans_per_bin
        )

        bit = 1 << temporal_bin

        if len(keys):
            unique_keys, counts = np.unique(
                keys,
                axis=0,
                return_counts=True,
            )

            for key, point_count in zip(
                unique_keys,
                counts,
            ):
                k = (
                    int(key[0]),
                    int(key[1]),
                    int(key[2]),
                )

                value = self.voxels.get(k)

                if value is None:
                    self.voxels[k] = [
                        1,
                        int(point_count),
                        bit,
                    ]
                else:
                    value[0] += 1
                    value[1] += int(point_count)
                    value[2] |= bit

        self.scan_count += 1

        if self.scan_count % 100 == 0:
            self.get_logger().info(
                f"scans={self.scan_count} "
                f"voxels={len(self.voxels)}"
            )

    def export(self):
        self.output_csv.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_bins = (
            (self.scan_count + self.scans_per_bin - 1)
            // self.scans_per_bin
        )

        counts = []

        with self.output_csv.open(
            "w",
            newline="",
        ) as f:
            writer = csv.writer(f)

            writer.writerow([
                "ix",
                "iy",
                "iz",
                "scan_count",
                "point_count",
                "bin_mask",
                "bin_count",
                "bin_fraction",
            ])

            for key in sorted(self.voxels):
                scans, points, mask = self.voxels[key]

                bin_count = int(mask.bit_count())
                bin_fraction = (
                    bin_count / max(total_bins, 1)
                )

                counts.append(bin_count)

                writer.writerow([
                    key[0],
                    key[1],
                    key[2],
                    scans,
                    points,
                    mask,
                    bin_count,
                    bin_fraction,
                ])

        counts = np.asarray(
            counts,
            dtype=np.int64,
        )

        print()
        print("=" * 58)
        print(" RAW TEMPORAL CONSENSUS SUMMARY")
        print("=" * 58)
        print(f"scans                   : {self.scan_count}")
        print(f"temporal bins           : {total_bins}")
        print(f"first header ns         : {self.first_header_ns}")
        print(f"last header ns          : {self.last_header_ns}")
        print(f"raw sampled points      : {self.raw_point_count}")
        print(f"accepted points         : {self.accepted_point_count}")
        print(f"occupied voxels         : {len(self.voxels)}")

        if len(counts):
            for n in range(1, total_bins + 1):
                k = int(
                    np.count_nonzero(
                        counts >= n
                    )
                )

                print(
                    f"present in >= {n:2d} bins   : "
                    f"{k} ({k / len(counts):.2%})"
                )

        print(f"output                  : {self.output_csv}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--scans-per-bin",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    rclpy.init()

    node = RawTemporalConsensusNode(
        args.output,
        args.voxel_size,
        args.stride,
        args.scans_per_bin,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.export()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
