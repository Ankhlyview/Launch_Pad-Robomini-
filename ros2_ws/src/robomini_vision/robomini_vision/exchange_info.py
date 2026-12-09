#!/usr/bin/env python3
"""ROS 2 communication layer for the launch-pad rune tracker.

This file deliberately contains **no** detection / EKF / least-squares /
ballistics code.  It only:

* subscribes  /camera/image_raw, /camera/camera_info, /gimbal_to_vision
* feeds the frames to ``processing.RuneProcessor``
* publishes  /vision_to_gimbal, /vision/target_pose, /vision/debug_image,
             /vision/fire

All algorithm/state-machine work is in ``processing.py``; the reference
detector/geometry/EKF/fitting files stay in their own modules.
"""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool

from robomini_interfaces.msg import GimbalToVision, VisionToGimbal, RuneState

from .processing import RuneProcessor
from .angle_recorder import AngleRecorder

TOPIC_IMAGE = "/camera/image_raw"
TOPIC_CAMERA_INFO = "/camera/camera_info"
TOPIC_GIMBAL = "/gimbal_to_vision"
TOPIC_CMD = "/vision_to_gimbal"
TOPIC_POSE = "/vision/target_pose"
TOPIC_DEBUG = "/vision/debug_image"
TOPIC_FIRE = "/vision/fire"


class VisionRosBridge:
    """ROS I/O only: latest inputs in, latest ``VisionUpdate`` out."""

    def __init__(self, node: Node, processor: RuneProcessor,
                 debug_rate: float = 10.0):
        self.node = node
        self.processor = processor
        self.debug_period = 1.0 / max(1.0, float(debug_rate))
        self.last_debug_t = 0.0

        self.k = None
        self.yaw = 0.0
        self.pitch = 0.0
        self.have_gimbal = False
        self.image = None
        self.header = None
        self.image_seq = 0
        self._served_seq = 0

        self.pub_cmd = node.create_publisher(VisionToGimbal, TOPIC_CMD, 10)
        self.pub_pose = node.create_publisher(PoseStamped, TOPIC_POSE, 10)
        self.pub_debug = node.create_publisher(Image, TOPIC_DEBUG, 5)
        self.pub_fire = node.create_publisher(Bool, TOPIC_FIRE, 10)

        node.create_subscription(Image, TOPIC_IMAGE, self._on_image,
                                 qos_profile_sensor_data)
        node.create_subscription(CameraInfo, TOPIC_CAMERA_INFO,
                                 self._on_camera_info, qos_profile_sensor_data)
        node.create_subscription(GimbalToVision, TOPIC_GIMBAL,
                                 self._on_gimbal, 10)

    # ------------------------------------------------------------ callbacks
    def _on_image(self, msg: Image):
        try:
            from cv_bridge import CvBridge
            if not hasattr(self, "_bridge"):
                self._bridge = CvBridge()
            self.image = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.header = msg.header
            self.image_seq += 1
        except Exception as exc:  # noqa: BLE001
            self.node.get_logger().warn(f"image decode failed: {exc}",
                                        throttle_duration_sec=2.0)

    def _on_camera_info(self, msg: CameraInfo):
        self.k = list(msg.k)

    def _on_gimbal(self, msg: GimbalToVision):
        self.yaw = float(msg.yaw)
        self.pitch = float(msg.pitch)
        self.have_gimbal = True

    # ------------------------------------------------------------ data
    def take_image(self):
        if self.image is None or self.image_seq == self._served_seq:
            return None
        self._served_seq = self.image_seq
        return self.image, self.header

    def ready(self) -> bool:
        return self.k is not None and self.have_gimbal

    # ------------------------------------------------------------ publish
    def publish(self, update, header, now: float):
        cmd = VisionToGimbal()
        cmd.mode = int(update.mode)
        cmd.yaw = float(update.yaw)
        cmd.pitch = float(update.pitch)
        cmd.yaw_vel = 0.0
        cmd.pitch_vel = 0.0
        cmd.yaw_acc = 0.0
        cmd.pitch_acc = 0.0
        self.pub_cmd.publish(cmd)

        self.pub_fire.publish(Bool(data=bool(update.fire)))

        if update.target is not None:
            msg = PoseStamped()
            msg.header = header
            msg.header.frame_id = "world"
            msg.pose.position.x = float(update.target[0])
            msg.pose.position.y = float(update.target[1])
            msg.pose.position.z = float(update.target[2])
            if update.quat is not None:
                qw, qx, qy, qz = update.quat
                msg.pose.orientation.w = float(qw)
                msg.pose.orientation.x = float(qx)
                msg.pose.orientation.y = float(qy)
                msg.pose.orientation.z = float(qz)
            self.pub_pose.publish(msg)

        if update.event:
            self.node.get_logger().info(update.event)

        if update.debug is not None and now - self.last_debug_t >= self.debug_period:
            self.last_debug_t = now
            try:
                from cv_bridge import CvBridge
                if not hasattr(self, "_bridge"):
                    self._bridge = CvBridge()
                out = self._bridge.cv2_to_imgmsg(update.debug, encoding="bgr8")
                out.header = header
                self.pub_debug.publish(out)
            except Exception as exc:  # noqa: BLE001
                self.node.get_logger().warn(f"debug image publish failed: {exc}",
                                            throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = Node("robomini_vision")

    node.declare_parameter("side", "blue")
    node.declare_parameter("mode", 0)                 # 0 = LS, 1 = EKF
    node.declare_parameter("ball_speed", 12.0)
    node.declare_parameter("lead_time", 0.06)         # LS prediction horizon
    node.declare_parameter("ekf_lead_time", 0.20)     # EKF prediction horizon
    node.declare_parameter("ekf_init_seconds", 2.5)   # accurate initial state
    node.declare_parameter("rune_mode", "big")        # fixed/random_fixed/small/big
    node.declare_parameter("ekf_settle_seconds", 1.5) # converge before firing
    node.declare_parameter("stable_seconds", 0.6)     # keep aligned this long
    node.declare_parameter("lost_grace_seconds", 0.2) # brief dropouts keep the last command
    node.declare_parameter("track_tolerance", 0.04)   # alignment used by the stable timer
    node.declare_parameter("fire", True)
    node.declare_parameter("fire_tolerance", 0.022)
    node.declare_parameter("window", 60)
    node.declare_parameter("min_length", 20)
    node.declare_parameter("ekf_r", 0.01)
    node.declare_parameter("ekf_a0", 0.0)             # >0: known big-rune amplitude
    node.declare_parameter("ekf_w0", 0.0)             # >0: known big-rune omega
    node.declare_parameter("ekf_q_theta", 1e-6)
    node.declare_parameter("ekf_q_a", 1e-8)
    node.declare_parameter("ekf_q_w", 1e-10)
    node.declare_parameter("ekf_q_lambda", 1e-8)
    node.declare_parameter("fixed_pred_time", 0.1)    # extra lock lead (s)
    node.declare_parameter("transpose_time", 0.05)    # fallback latency when stamp is absent
    node.declare_parameter("target_timeout_seconds", 2.8)  # no FIRE in this window -> wait next target
    node.declare_parameter("debug_image", True)
    node.declare_parameter("debug_rate", 10.0)
    node.declare_parameter("debug_compare", False)
    node.declare_parameter("record_csv", False)       # write angle diagnostics CSV
    node.declare_parameter("record_path", "/tmp/rune_angles.csv")

    side = str(node.get_parameter("side").value)
    mode = int(node.get_parameter("mode").value)
    if mode not in (0, 1):
        raise SystemExit(f"mode must be 0 (least squares) or 1 (EKF), got {mode}")

    processor = RuneProcessor(
        side=side,
        mode=mode,
        ball_speed=float(node.get_parameter("ball_speed").value),
        lead_ls=float(node.get_parameter("lead_time").value),
        lead_ekf=float(node.get_parameter("ekf_lead_time").value),
        ekf_init_seconds=float(node.get_parameter("ekf_init_seconds").value),
        ekf_settle_seconds=float(node.get_parameter("ekf_settle_seconds").value),
        stable_seconds=float(node.get_parameter("stable_seconds").value),
        lost_grace_seconds=float(node.get_parameter("lost_grace_seconds").value),
        track_tolerance=float(node.get_parameter("track_tolerance").value),
        fire=bool(node.get_parameter("fire").value),
        fire_tolerance=float(node.get_parameter("fire_tolerance").value),
        window=int(node.get_parameter("window").value),
        min_length=int(node.get_parameter("min_length").value),
        ekf_r=float(node.get_parameter("ekf_r").value),
        ekf_a0=float(node.get_parameter("ekf_a0").value),
        ekf_w0=float(node.get_parameter("ekf_w0").value),
        rune_mode=str(node.get_parameter("rune_mode").value),
        ekf_q_theta=float(node.get_parameter("ekf_q_theta").value),
        ekf_q_a=float(node.get_parameter("ekf_q_a").value),
        ekf_q_w=float(node.get_parameter("ekf_q_w").value),
        ekf_q_lambda=float(node.get_parameter("ekf_q_lambda").value),
        fixed_pred_time=float(node.get_parameter("fixed_pred_time").value),
        transpose_time=float(node.get_parameter("transpose_time").value),
        target_timeout_seconds=float(node.get_parameter("target_timeout_seconds").value),
        debug=bool(node.get_parameter("debug_image").value),
    )
    bridge = VisionRosBridge(node, processor,
                             debug_rate=float(node.get_parameter("debug_rate").value))

    record_enabled = bool(node.get_parameter("record_csv").value)
    recorder = None
    if record_enabled:
        record_path = str(node.get_parameter("record_path").value).strip()
        if not record_path:
            record_path = "/tmp/rune_angles.csv"
        recorder = AngleRecorder(record_path)
        node.get_logger().info(f"angle CSV: {recorder.path}")

    gt = {}

    def on_rune(msg):
        states = list(msg.target_states)
        if 1 in states:
            idx = states.index(1)
            gt["theta"] = float(msg.target_angles[idx])
        else:
            gt["theta"] = None
        gt["stamp_sec"] = int(msg.stamp.sec)
        gt["stamp_nsec"] = int(msg.stamp.nanosec)
        gt["mode"] = str(msg.mode)
        gt["wall"] = time.time()

    if bool(node.get_parameter("debug_compare").value) or record_enabled:
        node.create_subscription(RuneState, "/rune/state", on_rune, 10)

    node.get_logger().info(
        f"communication layer ready: side={side} mode={'EKF' if mode else 'LS'} "
        f"rune_mode={processor.rune_mode} stable={processor.stable_seconds:.2f}s "
        f"fire={processor.fire_enabled}")

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.002)
            item = bridge.take_image()
            if item is None or not bridge.ready():
                continue
            image, header = item
            # 使用图像时间戳（仿真时间）而不是处理时刻；0 表示没有有效 stamp
            stamp = float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9
            if stamp <= 0.0:
                stamp = None
            update = processor.update(image, bridge.k, bridge.yaw, bridge.pitch,
                                      stamp=stamp)
            if update is None:
                continue
            if bool(node.get_parameter("debug_compare").value) and gt.get("theta") is not None and update.theta is not None:
                node.get_logger().info(
                    f"pred={update.theta:+.3f} gt={gt['theta']:+.3f} "
                    f"err={update.theta - gt['theta']:+.3f} state={update.state} "
                    f"fire={update.fire}",
                    throttle_duration_sec=0.2)

            if recorder is not None:
                def _err(a, b):
                    if a is None or b is None:
                        return None
                    return (float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi

                gt_theta = gt.get("theta")
                obs = update.obs_theta
                pred_now = update.pred_now
                pred = update.theta
                X = processor.fit.X
                recorder.write(
                    wall_time=time.time(),
                    image_stamp_sec=int(header.stamp.sec),
                    image_stamp_nsec=int(header.stamp.nanosec),
                    gt_stamp_sec=gt.get("stamp_sec"),
                    gt_stamp_nsec=gt.get("stamp_nsec"),
                    gt_age=(time.time() - gt["wall"]) if "wall" in gt else None,
                    control_mode="EKF" if processor.mode == 1 else "LS",
                    rune_mode=processor.rune_mode,
                    state=update.state,
                    gt_rune_mode=gt.get("mode"),
                    gt_theta=gt_theta,
                    obs_theta=obs,
                    pred_now=pred_now,
                    pred_theta=pred,
                    err_obs=_err(obs, gt_theta),
                    err_pred_now=_err(pred_now, gt_theta),
                    err_pred_theta=_err(pred, gt_theta),
                    horizon=update.horizon,
                    fire=update.fire,
                    visible=1 if obs is not None else 0,
                    ekf_a=None if X is None else float(X[1]),
                    ekf_w=None if X is None else float(X[2]),
                    ekf_lambda=None if X is None else float(X[3]),
                )
            bridge.publish(update, header, time.monotonic())
    except KeyboardInterrupt:
        pass
    finally:
        if recorder is not None:
            recorder.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
