"""Launch the launch-pad vision node.

    ros2 launch robomini_vision aim.launch.py mode:=0   # least squares
    ros2 launch robomini_vision aim.launch.py mode:=1   # EKF
    ros2 launch robomini_vision aim.launch.py side:=red
    ros2 launch robomini_vision aim.launch.py fire:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = os.path.join(get_package_share_directory("robomini_vision"),
                          "config", "params.yaml")
    side = LaunchConfiguration("side")
    mode = LaunchConfiguration("mode")
    fire = LaunchConfiguration("fire")
    lead = LaunchConfiguration("lead_time")
    ekf_lead = LaunchConfiguration("ekf_lead_time")
    init_s = LaunchConfiguration("ekf_init_seconds")
    settle = LaunchConfiguration("ekf_settle_seconds")
    stable = LaunchConfiguration("stable_seconds")
    debug = LaunchConfiguration("debug_image")
    ekf_a0 = LaunchConfiguration("ekf_a0")
    ekf_w0 = LaunchConfiguration("ekf_w0")
    lost_grace = LaunchConfiguration("lost_grace_seconds")
    track_tol = LaunchConfiguration("track_tolerance")
    fixed_pred = LaunchConfiguration("fixed_pred_time")
    transpose_time = LaunchConfiguration("transpose_time")
    target_timeout = LaunchConfiguration("target_timeout_seconds")
    rune_mode = LaunchConfiguration("rune_mode")
    q_theta = LaunchConfiguration("ekf_q_theta")
    q_a = LaunchConfiguration("ekf_q_a")
    q_w = LaunchConfiguration("ekf_q_w")
    q_lambda = LaunchConfiguration("ekf_q_lambda")
    debug_compare = LaunchConfiguration("debug_compare")
    record_csv = LaunchConfiguration("record_csv")
    record_path = LaunchConfiguration("record_path")

    return LaunchDescription([
        DeclareLaunchArgument("side", default_value="blue"),
        DeclareLaunchArgument("mode", default_value="0",
                              description="0 least squares, 1 EKF"),
        DeclareLaunchArgument("fire", default_value="true"),
        DeclareLaunchArgument("lead_time", default_value="0.06",
                              description="LS prediction horizon (s)"),
        DeclareLaunchArgument("ekf_lead_time", default_value="0.20",
                              description="EKF prediction horizon (s)"),
        DeclareLaunchArgument("ekf_init_seconds", default_value="2.5"),
        DeclareLaunchArgument("ekf_settle_seconds", default_value="1.5"),
        DeclareLaunchArgument("stable_seconds", default_value="0.6"),
        DeclareLaunchArgument("debug_image", default_value="true"),
        DeclareLaunchArgument("lost_grace_seconds", default_value="0.2"),
        DeclareLaunchArgument("track_tolerance", default_value="0.04"),
        DeclareLaunchArgument("fixed_pred_time", default_value="0.1"),
        DeclareLaunchArgument("transpose_time", default_value="0.05"),
        DeclareLaunchArgument("target_timeout_seconds", default_value="2.8"),
        DeclareLaunchArgument("debug_compare", default_value="false"),
        DeclareLaunchArgument("record_csv", default_value="false"),
        DeclareLaunchArgument("record_path", default_value="/tmp/rune_angles.csv"),
        DeclareLaunchArgument("ekf_a0", default_value="0.0",
                              description="known EKF amplitude (0 = estimate)"),
        DeclareLaunchArgument("rune_mode", default_value="big"),
        DeclareLaunchArgument("ekf_q_theta", default_value="0.000001"),
        DeclareLaunchArgument("ekf_q_a", default_value="0.00000001"),
        DeclareLaunchArgument("ekf_q_w", default_value="0.0000000001"),
        DeclareLaunchArgument("ekf_q_lambda", default_value="0.00000001"),
        DeclareLaunchArgument("ekf_w0", default_value="0.0",
                              description="known EKF omega (0 = estimate)"),
        Node(
            package="robomini_vision",
            executable="aim_node",
            name="robomini_vision",
            output="screen",
            parameters=[
                params,
                {
                    "side": side,
                    "mode": ParameterValue(mode, value_type=int),
                    "fire": ParameterValue(fire, value_type=bool),
                    "lead_time": ParameterValue(lead, value_type=float),
                    "ekf_lead_time": ParameterValue(ekf_lead, value_type=float),
                    "ekf_init_seconds": ParameterValue(init_s, value_type=float),
                    "ekf_settle_seconds": ParameterValue(settle, value_type=float),
                    "stable_seconds": ParameterValue(stable, value_type=float),
                    "debug_image": ParameterValue(debug, value_type=bool),
                    "ekf_a0": ParameterValue(ekf_a0, value_type=float),
                    "ekf_w0": ParameterValue(ekf_w0, value_type=float),
                    "rune_mode": rune_mode,
                    "ekf_q_theta": ParameterValue(q_theta, value_type=float),
                    "ekf_q_a": ParameterValue(q_a, value_type=float),
                    "ekf_q_w": ParameterValue(q_w, value_type=float),
                    "ekf_q_lambda": ParameterValue(q_lambda, value_type=float),
                    "lost_grace_seconds": ParameterValue(lost_grace, value_type=float),
                    "track_tolerance": ParameterValue(track_tol, value_type=float),
                    "fixed_pred_time": ParameterValue(fixed_pred, value_type=float),
                    "transpose_time": ParameterValue(transpose_time, value_type=float),
                    "target_timeout_seconds": ParameterValue(target_timeout, value_type=float),
                    "debug_compare": ParameterValue(debug_compare, value_type=bool),
                    "record_csv": ParameterValue(record_csv, value_type=bool),
                    "record_path": record_path,
                },
            ],
        ),
    ])
