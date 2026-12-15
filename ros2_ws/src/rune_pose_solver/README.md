# rune_pose_solver

独立解算包：同一个节点 `pose_solver_node` 消费 `rune_detector` 的待激活靶检测，结合相机内参和云台当前 yaw/pitch，只发布一条 `RuneAimSolution` 消息，包含：

- 待激活靶的世界位姿；
- 枪管当前朝向目标需要的 yaw/pitch 偏转角。

消息里没有 `stamp` 和 `frame_id`。

不订阅相机图像、不发布云台控制指令，也不修改其他功能包。

## 输入

| 话题 | 类型 | 说明 |
|---|---|---|
| `/rune/detections` | `vision_msgs/Detection2DArray` | `rune_detector` 的检测输出 |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | 相机内参 |
| `/gimbal_to_vision` | `robomini_interfaces/GimbalToVision` | 当前云台 yaw/pitch，可选弹速 |

## 输出

| 话题 | 类型 | 说明 |
|---|---|---|
| `/rune/aim_solution` | `rune_pose_solver_interfaces/RuneAimSolution` | 位姿 + 偏转角，一条消息 |

消息结构：

```text
geometry_msgs/Pose pose      # 靶中心世界位姿
float64 delta_yaw            # Δyaw, rad
float64 delta_pitch          # Δpitch, rad
```

偏转角：

```text
delta_yaw   = wrap(aim_yaw - current_yaw)  rad
delta_pitch = aim_pitch - current_pitch    rad
```

只发布这一条消息，不再发布 `target_pose`、`aim_delta`、`aim_angles`、`target_theta`。

## 构建

消息定义在同工作区的新接口包 `rune_pose_solver_interfaces` 中，两个包一起编译：

```bash
cd ~/Gitclone/Launch_Pad
./build.sh --packages-select rune_pose_solver_interfaces rune_pose_solver
```

查看消息定义：

```bash
source ~/Gitclone/Launch_Pad/ros2_ws/install/setup.bash
ros2 interface show rune_pose_solver_interfaces/msg/RuneAimSolution
```

## 运行

先启动识别包：

```bash
./detect.sh
```

再启动解算包：

```bash
source ~/Gitclone/Launch_Pad/ros2_ws/install/setup.bash
ros2 launch rune_pose_solver pose_solver.launch.py side:=blue
```

或者：

```bash
ros2 run rune_pose_solver pose_solver_node --ros-args \
  -p side:=blue -p ball_speed:=12.0
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `side` | blue | blue / red |
| `ball_speed` | 12.0 | 弹速，单位 m/s |
| `use_gimbal_speed` | true | 优先使用 `/gimbal_to_vision.bullet_speed` |
| `pending_class` | pending | 检测结果中的待激活类名 |
| `detection_topic` | `/rune/detections` | 检测输入话题 |
| `camera_info_topic` | `/camera/camera_info` | 相机内参话题 |
| `gimbal_topic` | `/gimbal_to_vision` | 云台状态话题 |
| `solution_topic` | `/rune/aim_solution` | 单条位姿+偏转角输出 |

## 查看输出

```bash
ros2 topic echo /rune/aim_solution --once
```

## 测试

```bash
cd ros2_ws/src/rune_pose_solver
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m pytest -q -p no:cacheprovider
```
