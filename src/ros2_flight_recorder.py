#!/usr/bin/env python3
"""
Step 1A: Live ROS 2 + Gazebo Harmonic Flight Telemetry Recorder for Project AETHER.
Attach this script while running ~/start_sim.sh and ~/fly_formation.sh to record
real PX4 physics flight trajectories (/world/default/dynamic_pose/info) into CSV
so they can be directly inspected or fed into the ML pipeline.
"""

import os
import csv
import time
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
    from tf2_msgs.msg import TFMessage
except ImportError as exc:
    raise SystemExit(
        f"ROS 2 Python environment not sourced ({exc}). "
        "Run 'source /opt/ros/jazzy/setup.bash' before running live flight recording."
    )

from aether_geometry import ANCHORS_ENU


class GazeboFlightRecorder(Node):
    def __init__(self, out_csv: str):
        super().__init__("aether_flight_recorder")
        self.out_csv = out_csv
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)

        self.file = open(out_csv, "w", newline="")
        self.writer = csv.writer(self.file)
        header = [
            "timestamp_s",
            "d1_gt_x", "d1_gt_y", "d1_gt_z",
            "d2_gt_x", "d2_gt_y", "d2_gt_z",
        ] + [f"d1_true_r_a{i+1}" for i in range(8)] + [f"d2_true_r_a{i+1}" for i in range(8)] + ["true_d12"]
        self.writer.writerow(header)

        self.d1_ref = np.array([0.0, 0.0, 0.2], dtype=np.float64)
        self.d2_ref = np.array([2.0, 0.0, 0.2], dtype=np.float64)
        self.start_t = None
        self.frame_count = 0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(TFMessage, "/world/default/dynamic_pose/info", self.pose_cb, qos)
        self.get_logger().info(f"Recording live Gazebo drone trajectories to {out_csv}...")

    def pose_cb(self, msg: TFMessage):
        if len(msg.transforms) < 2:
            return

        p0 = np.array([
            msg.transforms[0].transform.translation.x,
            msg.transforms[0].transform.translation.y,
            msg.transforms[0].transform.translation.z,
        ], dtype=np.float64)
        p1 = np.array([
            msg.transforms[1].transform.translation.x,
            msg.transforms[1].transform.translation.y,
            msg.transforms[1].transform.translation.z,
        ], dtype=np.float64)

        cost_01 = np.linalg.norm(p0 - self.d1_ref) ** 2 + np.linalg.norm(p1 - self.d2_ref) ** 2
        cost_10 = np.linalg.norm(p1 - self.d1_ref) ** 2 + np.linalg.norm(p0 - self.d2_ref) ** 2
        pos1, pos2 = (p0, p1) if cost_01 <= cost_10 else (p1, p0)
        self.d1_ref, self.d2_ref = pos1, pos2

        now_s = self.get_clock().now().nanoseconds * 1e-9
        if self.start_t is None:
            self.start_t = now_s
        rel_t = now_s - self.start_t

        r1 = np.linalg.norm(ANCHORS_ENU - pos1, axis=1)
        r2 = np.linalg.norm(ANCHORS_ENU - pos2, axis=1)
        d12 = float(np.linalg.norm(pos1 - pos2))

        row = [f"{rel_t:.4f}"] + [f"{v:.5f}" for v in pos1] + [f"{v:.5f}" for v in pos2]
        row += [f"{v:.5f}" for v in r1] + [f"{v:.5f}" for v in r2] + [f"{d12:.5f}"]
        self.writer.writerow(row)
        self.frame_count += 1

        if self.frame_count % 100 == 0:
            self.file.flush()
            self.get_logger().info(f"Logged {self.frame_count} Gazebo physics frames (t={rel_t:.1f}s)")

    def close(self):
        self.file.flush()
        self.file.close()


def main():
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "gazebo_flight_log.csv")
    rclpy.init()
    node = GazeboFlightRecorder(os.path.abspath(out_path))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
