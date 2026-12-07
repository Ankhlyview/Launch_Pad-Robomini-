#!/usr/bin/env python3
"""Standalone rune-target detector.

Two input modes:

* ROS topic: subscribe ``/camera/image_raw`` and publish detections plus an
  annotated debug image.
* Local file: read a single image or every image in a directory, run the same
  detector, display/save the annotated result.  ROS publishing still works.

The detection core (``detector_core.py``) has no ROS dependency.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from vision_msgs.msg import (Detection2D, Detection2DArray,
                             ObjectHypothesisWithPose)

from .detector_core import Detect, draw_blades

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class RuneDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("rune_detector")
        self.declare_parameter("input_mode", "auto")       # auto / ros / file
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("image_path", "")           # file or directory
        self.declare_parameter("color", "blue")
        self.declare_parameter("min_bar_area", 45.0)
        self.declare_parameter("max_bar_area", 1000.0)
        self.declare_parameter("cluster_dist", 85.0)
        self.declare_parameter("file_period", 0.5)
        self.declare_parameter("loop_files", True)
        self.declare_parameter("show_window", True)
        self.declare_parameter("save_dir", "")
        self.declare_parameter("publish_debug", True)

        color = str(self.get_parameter("color").value)
        self.detector = Detect(
            team_color=color,
            min_bar_area=float(self.get_parameter("min_bar_area").value),
            max_bar_area=float(self.get_parameter("max_bar_area").value),
            cluster_dist=float(self.get_parameter("cluster_dist").value),
        )
        self.bridge = CvBridge()
        self.show_window = bool(self.get_parameter("show_window").value)
        self.publish_debug = bool(self.get_parameter("publish_debug").value)
        self.save_dir = str(self.get_parameter("save_dir").value).strip()
        if self.save_dir:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)

        self.pub_det = self.create_publisher(
            Detection2DArray, "/rune/detections", 10)
        self.pub_debug = self.create_publisher(
            Image, "/rune/detection/debug_image", 5)

        self.files = []
        self.file_index = 0
        self.file_timer = None
        self.finished = False

        mode = str(self.get_parameter("input_mode").value).lower()
        path = str(self.get_parameter("image_path").value).strip()
        if mode == "auto":
            mode = "file" if path else "ros"
        if mode == "file":
            self._setup_file_mode(path)
        elif mode == "ros":
            topic = str(self.get_parameter("image_topic").value)
            self.create_subscription(Image, topic, self._on_image,
                                     qos_profile_sensor_data)
            self.get_logger().info(
                f"ROS image mode: topic={topic}, color={color}")
        else:
            raise ValueError(f"input_mode must be auto/ros/file, got {mode!r}")

    # ------------------------------------------------------------------
    # file mode
    # ------------------------------------------------------------------
    def _collect_files(self, path: str):
        p = Path(path).expanduser()
        if p.is_file():
            return [p]
        if p.is_dir():
            files = [q for q in sorted(p.iterdir())
                     if q.is_file() and q.suffix.lower() in IMAGE_EXTENSIONS]
            return files
        return []

    def _setup_file_mode(self, path: str):
        if not path:
            raise ValueError("input_mode=file requires image_path")
        self.files = self._collect_files(path)
        if not self.files:
            raise FileNotFoundError(
                f"no image files found at {path!r} "
                f"(supported: {sorted(IMAGE_EXTENSIONS)})")
        self.get_logger().info(
            f"file mode: {len(self.files)} image(s) from {path}")
        period = max(0.01, float(self.get_parameter("file_period").value))
        self.file_timer = self.create_timer(period, self._next_file)
        # 第一张不要等一个周期
        self._next_file()

    def _next_file(self):
        if self.finished:
            return
        if self.file_index >= len(self.files):
            if bool(self.get_parameter("loop_files").value):
                self.file_index = 0
            else:
                self.finished = True
                if self.file_timer is not None:
                    self.file_timer.cancel()
                self.get_logger().info("file mode: all images processed")
                return
        path = self.files[self.file_index]
        self.file_index += 1
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self.get_logger().warn(f"cannot read image: {path}")
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "camera"
        self.get_logger().info(f"detect: {path}")
        self._process(image, header, source_name=path.stem)

    # ------------------------------------------------------------------
    # ROS image mode
    # ------------------------------------------------------------------
    def _on_image(self, msg: Image):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"image decode failed: {exc}",
                                   throttle_duration_sec=2.0)
            return
        self._process(image, msg.header, source_name=None)

    # ------------------------------------------------------------------
    # common processing / output
    # ------------------------------------------------------------------
    def _process(self, image, header, source_name=None):
        blades = self.detector.detect_process(image)
        detections = self._make_detections(blades, header)
        self.pub_det.publish(detections)

        annotated = draw_blades(image, blades)
        text = f"{'pending' if any(b.state == 1 for b in blades) else 'no pending'}"
        cv2.putText(annotated, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(annotated, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)

        if self.publish_debug:
            try:
                out = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
                out.header = header
                self.pub_debug.publish(out)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"debug publish failed: {exc}",
                                       throttle_duration_sec=2.0)

        if self.save_dir:
            name = source_name if source_name else f"frame_{header.stamp.sec}_{header.stamp.nanosec}"
            path = Path(self.save_dir) / f"{name}_detected.jpg"
            if not cv2.imwrite(str(path), annotated):
                self.get_logger().warn(f"failed to save {path}")

        if self.show_window:
            self._show(annotated)

    def _make_detections(self, blades, header) -> Detection2DArray:
        out = Detection2DArray()
        out.header = header
        for b in blades:
            det = Detection2D()
            det.header = header
            det.id = f"{b.num_bars}bars"
            det.bbox.center.position.x = float(b.center_x)
            det.bbox.center.position.y = float(b.center_y)
            xs = [float(bar.center_x) for bar in b.Bars]
            ys = [float(bar.center_y) for bar in b.Bars]
            det.bbox.size_x = max(1.0, max(xs) - min(xs))
            det.bbox.size_y = max(1.0, max(ys) - min(ys))
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = "pending" if b.state == 1 else "active"
            hyp.hypothesis.score = 1.0
            det.results.append(hyp)
            out.detections.append(det)
        return out

    def _show(self, image):
        try:
            cv2.imshow("rune_detector", image)
            cv2.waitKey(1)
        except cv2.error as exc:
            self.get_logger().warn(
                f"cannot open display; disable show_window: {exc}")
            self.show_window = False


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RuneDetectorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
