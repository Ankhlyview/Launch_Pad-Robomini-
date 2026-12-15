#!/usr/bin/env python3
"""ROS 2 node: consume pending-target 2D detections and solve world pose/aim.

Pipeline:
    /rune/detections + /camera/camera_info + /gimbal_to_vision
        -> target world pose (/rune/target_pose)
        -> current barrel yaw/pitch delta (/rune/aim_delta)
        -> absolute aim angles (/rune/aim_angles)
        -> target orbit angle (/rune/target_theta)

This package does not publish to /vision_to_gimbal; it only computes the pose
and rotation error.  A controller can consume /rune/aim_delta.
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float64
from vision_msgs.msg import Detection2DArray

from robomini_interfaces.msg import GimbalToVision

from .pose_solver_core import solve_aim


class RunePoseSolverNode(Node):
    def __init__(self) -> None:
        super().__init__("rune_pose_solver")
        self.declare_parameter("side", "blue")
        self.declare_parameter("ball_speed", 12.0)
        self.declare_parameter("use_gimbal_speed", True)
        self.declare_parameter("pending_class", "pending")

        self.declare_parameter("detection_topic", "/rune/detections")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        self.declare_parameter("gimbal_topic", "/gimbal_to_vision")

        self.declare_parameter("target_pose_topic", "/rune/target_pose")
        self.declare_parameter("aim_delta_topic", "/rune/aim_delta")
        self.declare_parameter("aim_angles_topic", "/rune/aim_angles")
        self.declare_parameter("target_theta_topic", "/rune/target_theta")

        self.side = str(self.get_parameter("side").value)
        self.ball_speed = float(self.get_parameter("ball_speed").value)
        self.use_gimbal_speed = bool(
            self.get_parameter("use_gimbal_speed").value)
        self.pending_class = str(self.get_parameter("pending_class").value)

        self.k = None
        self.have_gimbal = False
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        self.gimbal_speed = 0.0

        self.pub_pose = self.create_publisher(
            PoseStamped, str(self.get_parameter("target_pose_topic").value), 10)
        self.pub_delta = self.create_publisher(
            Vector3Stamped, str(self.get_parameter("aim_delta_topic").value), 10)
        self.pub_angles = self.create_publisher(
            Vector3Stamped, str(self.get_parameter("aim_angles_topic").value), 10)
        self.pub_theta = self.create_publisher(
            Float64, str(self.get_parameter("target_theta_topic").value), 10)

        self.create_subscription(
            Detection2DArray,
            str(self.get_parameter("detection_topic").value),
            self._on_detections, 10)
        self.create_subscription(
            CameraInfo,
            str(self.get_parameter("camera_info_topic").value),
            self._on_camera_info, qos_profile_sensor_data)
        self.create_subscription(
            GimbalToVision,
            str(self.get_parameter("gimbal_topic").value),
            self._on_gimbal, 10)

        self.get_logger().info(
            f"pose solver ready: side={self.side} ball_speed={self.ball_speed} "
            f"detections={self.get_parameter('detection_topic').value}")

    def _on_camera_info(self, msg: CameraInfo):
        self.k = list(msg.k)

    def _on_gimbal(self, msg: GimbalToVision):
        self.current_yaw = float(msg.yaw)
        self.current_pitch = float(msg.pitch)
        self.gimbal_speed = float(msg.bullet_speed)
        self.have_gimbal = True

    def _on_detections(self, msg: Detection2DArray):
        if self.k is None or not self.have_gimbal:
            self.get_logger().warn(
                "waiting for camera_info and gimbal_to_vision",
                throttle_duration_sec=2.0)
            return

        target_det = None
        for det in msg.detections:
            classes = [str(r.hypothesis.class_id) for r in det.results]
            if self.pending_class in classes:
                target_det = det
                break
        if target_det is None:
            return

        speed = self.ball_speed
        if self.use_gimbal_speed and self.gimbal_speed > 0.0:
            speed = self.gimbal_speed

        sol = solve_aim(
            pixel_u=target_det.bbox.center.position.x,
            pixel_v=target_det.bbox.center.position.y,
            k=self.k,
            side=self.side,
            current_yaw=self.current_yaw,
            current_pitch=self.current_pitch,
            ball_speed=speed,
        )
        if sol is None:
            self.get_logger().warn(
                "pixel ray did not hit the target plane",
                throttle_duration_sec=2.0)
            return

        header = msg.header

        pose = PoseStamped()
        pose.header = header
        pose.header.frame_id = "world"
        pose.pose.position.x = float(sol.target[0])
        pose.pose.position.y = float(sol.target[1])
        pose.pose.position.z = float(sol.target[2])
        qw, qx, qy, qz = sol.quaternion
        pose.pose.orientation.w = qw
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        self.pub_pose.publish(pose)

        delta = Vector3Stamped()
        delta.header = header
        delta.vector.x = sol.delta_yaw
        delta.vector.y = sol.delta_pitch
        delta.vector.z = sol.distance
        self.pub_delta.publish(delta)

        angles = Vector3Stamped()
        angles.header = header
        angles.vector.x = sol.aim_yaw
        angles.vector.y = sol.aim_pitch
        angles.vector.z = sol.theta
        self.pub_angles.publish(angles)

        self.pub_theta.publish(Float64(data=float(sol.theta)))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RunePoseSolverNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
