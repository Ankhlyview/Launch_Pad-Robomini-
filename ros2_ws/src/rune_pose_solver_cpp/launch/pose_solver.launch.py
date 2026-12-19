import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    params = os.path.join(get_package_share_directory("rune_pose_solver_cpp"),
                          "config", "pose_solver_cpp.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("side", default_value="blue"),
        DeclareLaunchArgument("ball_speed", default_value="12.0"),
        Node(package="rune_pose_solver_cpp", executable="pose_solver_node",
             name="rune_pose_solver_cpp", output="screen",
             parameters=[params, {
                 "side": LaunchConfiguration("side"),
                 "ball_speed": ParameterValue(LaunchConfiguration("ball_speed"), value_type=float),
             }])
    ])
