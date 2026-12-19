import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    params = os.path.join(get_package_share_directory("rune_detector_cpp"), "config", "detector_cpp.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("input_mode", default_value="auto"),
        DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("image_path", default_value=""),
        DeclareLaunchArgument("color", default_value="blue"),
        DeclareLaunchArgument("show_window", default_value="true"),
        DeclareLaunchArgument("save_dir", default_value=""),
        Node(package="rune_detector_cpp", executable="detector_node",
             name="rune_detector_cpp", output="screen",
             parameters=[params, {
                 "input_mode": LaunchConfiguration("input_mode"),
                 "image_topic": LaunchConfiguration("image_topic"),
                 "image_path": LaunchConfiguration("image_path"),
                 "color": LaunchConfiguration("color"),
                 "show_window": ParameterValue(LaunchConfiguration("show_window"), value_type=bool),
                 "save_dir": LaunchConfiguration("save_dir"),
             }])
    ])
