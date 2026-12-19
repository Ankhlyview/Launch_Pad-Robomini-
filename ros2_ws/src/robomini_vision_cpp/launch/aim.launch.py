import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    params = os.path.join(get_package_share_directory("robomini_vision_cpp"), "config", "params.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("side", default_value="blue"),
        DeclareLaunchArgument("mode", default_value="0"),
        DeclareLaunchArgument("fire", default_value="true"),
        DeclareLaunchArgument("rune_mode", default_value="big"),
        DeclareLaunchArgument("record_csv", default_value="false"),
        DeclareLaunchArgument("record_path", default_value="/tmp/rune_angles_cpp.csv"),
        Node(package="robomini_vision_cpp", executable="vision_node",
             name="robomini_vision_cpp", output="screen",
             parameters=[params, {
                 "side": LaunchConfiguration("side"),
                 "mode": ParameterValue(LaunchConfiguration("mode"), value_type=int),
                 "fire": ParameterValue(LaunchConfiguration("fire"), value_type=bool),
                 "rune_mode": LaunchConfiguration("rune_mode"),
                 "record_csv": ParameterValue(LaunchConfiguration("record_csv"), value_type=bool),
                 "record_path": LaunchConfiguration("record_path"),
             }])
    ])
