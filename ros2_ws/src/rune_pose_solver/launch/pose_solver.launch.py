"""Launch the rune target pose / aim-angle solver.

It consumes detections from rune_detector (default /rune/detections), camera
intrinsics and gimbal state, and publishes the target pose plus the yaw/pitch
delta needed to aim the barrel at it.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = os.path.join(get_package_share_directory("rune_pose_solver"),
                          "config", "pose_solver.yaml")
    side = LaunchConfiguration("side")
    ball_speed = LaunchConfiguration("ball_speed")
    detection_topic = LaunchConfiguration("detection_topic")
    use_gimbal_speed = LaunchConfiguration("use_gimbal_speed")

    return LaunchDescription([
        DeclareLaunchArgument("side", default_value="blue"),
        DeclareLaunchArgument("ball_speed", default_value="12.0"),
        DeclareLaunchArgument("detection_topic", default_value="/rune/detections"),
        DeclareLaunchArgument("use_gimbal_speed", default_value="true"),
        Node(
            package="rune_pose_solver",
            executable="pose_solver_node",
            name="rune_pose_solver",
            output="screen",
            parameters=[
                params,
                {
                    "side": side,
                    "ball_speed": ParameterValue(ball_speed, value_type=float),
                    "detection_topic": detection_topic,
                    "use_gimbal_speed": ParameterValue(use_gimbal_speed,
                                                       value_type=bool),
                },
            ],
        ),
    ])
