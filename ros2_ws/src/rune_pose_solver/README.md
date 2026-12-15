# rune_pose_solver

独立解算包：消费 `rune_detector` 输出的待激活靶像素检测，结合相机内参和云台当前 yaw/pitch，输出：

- 待激活靶的世界位姿；
- 枪管当前朝向目标需要的 yaw/pitch 转角；
- 目标在机关圆周上的角度 θ；
- 绝对瞄准角 yaw/pitch。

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
| `/rune/target_pose` | `geometry_msgs/PoseStamped` | 靶中心世界位姿 |
| `/rune/aim_delta` | `geometry_msgs/Vector3Stamped` | x=Δyaw(rad), y=Δpitch(rad), z=距离(m) |
| `/rune/aim_angles` | `geometry_msgs/Vector3Stamped` | x=绝对 yaw, y=绝对 pitch, z=θ |
| `/rune/target_theta` | `std_msgs/Float64` | 靶在 X-Z 圆周上的角度 |

`/rune/aim_delta` 是“从当前云台朝目标瞄准需要转的角度”：

```text
Δyaw   = wrap(aim_yaw - current_yaw)
Δpitch = aim_pitch - current_pitch
```

## 构建

```bash
cd ~/Gitclone/Launch_Pad
./build.sh --packages-select rune_pose_solver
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

## 查看输出

```bash
ros2 topic echo /rune/target_pose --once
ros2 topic echo /rune/aim_delta --once
ros2 topic echo /rune/aim_angles --once
ros2 topic echo /rune/target_theta --once
```

## 测试

```bash
cd ros2_ws/src/rune_pose_solver
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m pytest -q -p no:cacheprovider
```
