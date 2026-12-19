# C++ versions of the Launch_Pad tasks

原 Python 功能包保留不变，下面是新增的 C++ 功能包：

| C++ 包 | 对应任务 | 说明 |
|---|---|---|
| `rune_geometry_cpp` | 公共几何库 | 相机/靶面/枪口/弹道，无 ROS 依赖 |
| `rune_detection_cpp` | 靶识别核心 | HSV + 连通域 + 聚类，无 ROS 依赖 |
| `rune_detector_cpp` | 靶的识别 | 支持 ROS 图像/本地图片/目录，发布 `Detection2DArray` 和调试图 |
| `open_cam_cpp` | 调用相机 | 独立 OpenCV 相机预览，不依赖 ROS |
| `rune_pose_solver_cpp` | 位姿解算 | 解算待激活靶位姿和枪管 yaw/pitch 偏转角，发布 `RuneAimSolution` |
| `robomini_vision_cpp` | 仿真闭环 | C++ 版检测 + LS/EKF + 运动预瞄 + `/vision_to_gimbal` 输出 |

`rune_pose_solver_interfaces` 是语言无关的 ROS 消息包，Python 和 C++ 解算节点共用，不需要重复创建。

## Build

```bash
cd ~/Gitclone/Launch_Pad
./build.sh
```

只编译新增 C++ 包：

```bash
./build.sh --packages-select \
  rune_geometry_cpp rune_detection_cpp rune_detector_cpp \
  open_cam_cpp rune_pose_solver_interfaces rune_pose_solver_cpp \
  robomini_vision_cpp
```

## Run

```bash
source /opt/ros/jazzy/setup.bash
source ~/Gitclone/Launch_Pad/ros2_ws/install/setup.bash
```

### C++ 识别

```bash
ros2 launch rune_detector_cpp detector.launch.py color:=blue show_window:=true
```

### C++ 相机预览

```bash
ros2 run open_cam_cpp open_camera_cpp --device 0
```

### C++ 位姿解算

```bash
ros2 launch rune_pose_solver_cpp pose_solver.launch.py side:=blue
```

### C++ 闭环视觉

```bash
ros2 launch robomini_vision_cpp aim.launch.py mode:=0 rune_mode:=big
# 或
ros2 run robomini_vision_cpp vision_node --ros-args -p mode:=0 -p rune_mode:=big
```
