"""Launch the standalone rune detector.

ROS topic:
    ros2 launch rune_detector detector.launch.py

Local image:
    ros2 launch rune_detector detector.launch.py \
        input_mode:=file image_path:=/path/to/image.png

Local directory:
    ros2 launch rune_detector detector.launch.py \
        input_mode:=file image_path:=/path/to/images
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = os.path.join(get_package_share_directory("rune_detector"),
                          "config", "detector.yaml")
    input_mode = LaunchConfiguration("input_mode")
    image_topic = LaunchConfiguration("image_topic")
    image_path = LaunchConfiguration("image_path")
    color = LaunchConfiguration("color")
    show_window = LaunchConfiguration("show_window")
    save_dir = LaunchConfiguration("save_dir")

    return LaunchDescription([
        DeclareLaunchArgument("input_mode", default_value="auto",
                              description="auto / ros / file"),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("image_path", default_value="",
                              description="local image file or directory"),
        DeclareLaunchArgument("color", default_value="blue"),
        DeclareLaunchArgument("show_window", default_value="true"),
        DeclareLaunchArgument("save_dir", default_value=""),
        Node(
            package="rune_detector",
            executable="detector_node",
            name="rune_detector",
            output="screen",
            parameters=[
                params,
                {
                    "input_mode": input_mode,
                    "image_topic": image_topic,
                    "image_path": image_path,
                    "color": color,
                    "show_window": ParameterValue(show_window, value_type=bool),
                    "save_dir": save_dir,
                },
            ],
        ),
    ])
