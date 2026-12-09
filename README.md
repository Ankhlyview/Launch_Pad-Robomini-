# Launch_Pad · DoubleDecouple 风格 EKF / 最小二乘自瞄

位置：`/home/adh-a-a/Gitclone/Launch_Pad`

基于 `Decouple_of_roboVirtual/DoubleDecouple` 的检测/几何/EKF/拟合代码，重新组织的 ROS 2 包。
**通信层与处理层完全分开**：

```
ros2_ws/src/robomini_vision/robomini_vision/
├── detect_of_buff.py       HSV 识别：4 根灯条=pending，2 根=active
├── geometry_of_world.py    相机/靶面/机关圆/弹道
├── myEKF.py                EKFofBuff：[theta, a, w, lambda]，K0=2.09
├── fitting_of_buff.py      最小二乘 / EKF、2.5 s 初始化、换靶/静止处理
├── calculate_of_air.py     参考工程的空气阻力弹道（保留）
├── processing.py           纯处理层：预测、稳定判定、开火/回中状态机
└── exchange_info.py        只做 ROS 通信：订阅/发布/转发
```

`exchange_info.py` 里没有检测、EKF、拟合、弹道代码；它只把相机/云台/内参交给
`processing.RuneProcessor`，再把结果发到 ROS。

---


---

## 独立靶识别包 `rune_detector`

`ros2_ws/src/rune_detector` 是新增的独立识别包，支持两种输入：

### ROS 图像话题

```bash
./detect.sh
# 或
ros2 launch rune_detector detector.launch.py input_mode:=ros image_topic:=/camera/image_raw
```

### 本地图片 / 目录

```bash
./detect.sh input_mode:=file image_path:=/path/to/image.png
./detect.sh input_mode:=file image_path:=/path/to/images
```

显示识别结果：

```bash
# 默认 show_window:=true 会弹 OpenCV 窗口；无显示器时关闭
./detect.sh input_mode:=file image_path:=/path/to/images \
  show_window:=false save_dir:=/tmp/rune_out

# ROS 话题查看
ros2 run rqt_image_view rqt_image_view /rune/detection/debug_image
```

输出：

| 话题 | 类型 |
|---|---|
| `/rune/detections` | `vision_msgs/Detection2DArray` |
| `/rune/detection/debug_image` | `sensor_msgs/Image` |

包内说明见 [rune_detector/README.md](/home/adh-a-a/Gitclone/Launch_Pad/ros2_ws/src/rune_detector/README.md)。


## 1. 状态机

```
        ┌──────────────┐
        │ WAIT / CENTER│◄────────────────────────┐
        └──────┬───────┘                         │
               │ 第一次检测到 pending              │
               ▼                                 │
      ┌─────────────────┐                        │
      │ LS_WARMUP /     │                        │
      │ EKF_INIT /      │                        │
      │ EKF_SETTLE      │                        │
      └────────┬────────┘                        │
               │ 窗口/初始化/收敛完成              │
               ▼                                 │
          ┌─────────┐  连续对准 stable_seconds  ┌──────┐
          │  TRACK  │──────────────────────────►│ STACK│  运动预瞄准
          └────┬────┘                           └──┬───┘
               │ 失去目标                          │ 每帧重算未来命中点
               │                                  ▼
               │                              ┌──────┐
               │                              │ FIRE │
               │                              └──┬───┘
               │                                 │ 换靶后 2.8s 内未 FIRE
               │                                 ▼
               │                         ┌────────────────┐
               └────────────────────────►│ WAIT_NEXT_TARGET│
                                          └────────────────┘
```

运动预瞄准逻辑：

- 稳定后进入 `STACK`，不再锁定一个固定 `target_time`；
- 每帧重新计算“当前预测 + 飞行时间”的未来命中点；
- 云台连续对准未来命中点 `stable_seconds` → `FIRE`；
- 偏离后清零预瞄稳定计时，必须重新连续对准；
- `fire=false` 时只输出 `STACK`，不发 `mode=2`；
- **每个换靶周期从检测到换靶开始计时**：
  - 2.8 s 内成功 FIRE → 本目标周期正常结束；
  - 2.8 s 内没有 FIRE → 进入 `WAIT_NEXT_TARGET`，云台回中心；
  - 等待期间 EKF 继续更新/预测，不停止；
  - 下一次换靶检测到后，重新开始计时和预瞄；
- 目标丢失/换靶 → 清空预瞄状态，回中心等待。

> 注意：第一次 EKF 目标包含 2.5 s 初始化 + 1.5 s 收敛，2.8 s 超时可能先触发；这是按“换靶开始计时”的严格实现。若希望第一个目标也来得及，可临时把 `target_timeout_seconds` 调大，或先让 EKF 完成初始化再开始计时。

### 最小二乘（mode=0）

- 用窗口内 `(t, theta)` 直线拟合；
- **直接预测 `lead_time` 秒后的位姿**（`Omega(lead_time)` → `target_point`）；
- 云台跟踪该预测点；
- 连续 `stable_seconds` 满足对准阈值后，输出预测击打位置 + 开火信号（`mode=2`）；
- 目标丢失：短时丢帧 `lost_grace_seconds` 保持上一指令，超过后回机关中心等待。

### EKF（mode=1）

- **最开始识别到靶时**先收集 `ekf_init_seconds`（默认 2.5 s）角度样本；
- 用参考 `init_ekf()` 的 a/w/lambda 网格 + 细化得到初值；
- 已知大机关参数时可用 `ekf_a0`、`ekf_w0` 固定 a/w（例如 `1.0 / 1.95`）；
- 初始化后再 `ekf_settle_seconds`（默认 1.5 s）收敛；
- 之后和 LS 一样：预测 `ekf_lead_time` 后的位置 → 跟踪 → 稳定 `stable_seconds` → 开火；
- **失去目标时 EKF 不停止**：每帧调用 `run_ekf(0.0)` 只做时间更新，云台回中心等待；
- 重新捕获后继续用原 EKF 状态更新；换靶（72° 跳变）只重锚角度，不重置模型；
- **初始化期间换靶会清空采样并重新计 2.5 s**，避免混入两块靶；
- `rune_mode=small/big` 时禁用 `static_mode`，低速段 EKF 仍然正常更新；
- P 由本次积分模型拟合的 Jacobian/残差计算，Q 按 `theta/a/w/lambda` 分开设置；
- `a/w` 被裁剪到边界时同步修正 P，不会“状态被裁、协方差仍以为很确定”。

---

## 2. 构建 / 运行

```bash
cd ~/Gitclone/Launch_Pad
./build.sh
```

终端 1（仿真）：

```bash
conda deactivate
source /opt/ros/jazzy/setup.bash
source ~/Gitclone/Vision_robomini/robomini_sim/ros2_ws/install/setup.bash
ros2 launch robomini_sim sim.launch.py
```

终端 2（自瞄）：

```bash
conda deactivate
source /opt/ros/jazzy/setup.bash
source ~/Gitclone/Vision_robomini/robomini_sim/ros2_ws/install/setup.bash
cd ~/Gitclone/Launch_Pad

# 最小二乘（默认，fixed/random_fixed 推荐）
./run.sh mode:=0

# EKF：先切 big，再启动
ros2 service call /rune/set_mode robomini_interfaces/srv/SetRuneMode "{mode: big, a: 1.0, omega: 1.95}"
./run.sh mode:=1 ekf_a0:=1.0 ekf_w0:=1.95

# 不确定 a/w 时让 EKF 自己估计
./run.sh mode:=1

# 只看预测不开火
./run.sh mode:=0 fire:=false
```

---

## 3. 参数

`config/params.yaml`（节点名 `robomini_vision`）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `side` | blue | blue / red |
| `mode` | 0 | 0 最小二乘，1 EKF |
| `ball_speed` | 12.0 | 弹速 |
| `lead_time` | 0.06 | LS 预测到多少秒后的位姿 |
| `ekf_lead_time` | 0.20 | EKF 预测到多少秒后 |
| `ekf_init_seconds` | 2.5 | 首次识别到靶后的 EKF 初始化时长；中途换靶会重新计时 |
| `ekf_settle_seconds` | 1.5 | EKF 初始化后的收敛时间 |
| `stable_seconds` | 0.6 | 连续对准未来命中点多久才输出开火 |
| `lost_grace_seconds` | 0.2 | 短时丢帧保持上一指令 |
| `track_tolerance` | 0.04 | 稳定计时使用的对准阈值 rad |
| `fire_tolerance` | 0.022 | 开火对准阈值 rad |
| `window` | 60 | 采样窗口帧数 |
| `min_length` | 20 | LS 最少样本数 |
| `ekf_r` | 0.01 | EKF 测角噪声方差 |
| `ekf_a0` | 0.0 | >0 时固定 a（大机关 1.0） |
| `ekf_w0` | 0.0 | >0 时固定 w（大机关 1.95） |
| `rune_mode` | big | fixed/random_fixed/small/big；big/small 禁用 static_mode |
| `ekf_q_theta` | 1e-6 | theta 每秒过程噪声方差 |
| `ekf_q_a` | 1e-8 | a 每秒过程噪声方差 |
| `ekf_q_w` | 1e-10 | w 每秒过程噪声方差 |
| `ekf_q_lambda` | 1e-8 | lambda 每秒过程噪声方差 |
| `fixed_pred_time` | 0.1 | 运动预瞄准额外提前量 s |
| `target_timeout_seconds` | 2.8 | 换靶后多久内没有 FIRE 就等待下一次换靶 |
| `transpose_time` | 0.05 | 无图像时间戳时的固定延迟补偿；ROS 运行优先使用图像 header.stamp |
| `debug_compare` | false | 与 `/rune/state` 对比（仅诊断） |
| `record_csv` | false | 逐帧记录角度到 CSV |
| `record_path` | `/tmp/rune_angles.csv` | CSV 输出路径 |

launch 覆盖：

```bash
./run.sh mode:=1 side:=blue fire:=true \
  ekf_init_seconds:=2.5 ekf_settle_seconds:=1.5 \
  stable_seconds:=0.6 ekf_a0:=1.0 ekf_w0:=1.95 \
  target_timeout_seconds:=2.8
```

---

## 3.1 角度记录 / 画图

运行节点时打开 CSV 记录（运动预瞄准同样适用）：

```bash
./run.sh mode:=1 record_csv:=true record_path:=/tmp/rune_angles.csv
```

默认逐帧写入并 flush，运行过程中可以直接查看：

```bash
tail -f /tmp/rune_angles.csv
```

CSV 列包含：

- `gt_theta`：`/rune/state` 当前 pending 靶真值角
- `obs_theta`：摄像头检测得到的观测角
- `pred_now`：当前时刻模型预测角
- `pred_theta`：处理器输出的运动预瞄预测角
- `err_obs` / `err_pred_now` / `err_pred_theta`：相对真值的 wrapped 误差
- `state`、`horizon`、`fire`、`visible`
- EKF 的 `ekf_a`、`ekf_w`、`ekf_lambda`
- `gt_age`：真值相对当前帧的延迟

画图：

```bash
# 保存 PNG
python3 -m robomini_vision.plot_angles /tmp/rune_angles.csv --save /tmp/rune_angles.png

# 弹窗显示
python3 -m robomini_vision.plot_angles /tmp/rune_angles.csv --show
```

也可以在 ROS 环境里直接使用安装后的入口：

```bash
ros2 run robomini_vision plot_angles /tmp/rune_angles.csv --save /tmp/rune_angles.png
```

注意：

- `gt_theta` 来自仿真 `/rune/state`，实车没有这个真值；
- 记录的是最新一帧 `/rune/state`，需要更严格的时间对齐时，用 `gt_age` 和 `image_stamp_*` 筛选；
- `pred_theta` 是处理器输出角，可能在 `STACK/FIRE` 阶段代表未来命中时刻，不能直接等同于当前观测角；`pred_now` 才是当前时刻模型角。

---

## 4. 接口

订阅：

| 话题 | 类型 |
|---|---|
| `/camera/image_raw` | `sensor_msgs/Image`（SensorDataQoS） |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` |
| `/gimbal_to_vision` | `robomini_interfaces/GimbalToVision` |

发布：

| 话题 | 类型 | 说明 |
|---|---|---|
| `/vision_to_gimbal` | `VisionToGimbal` | `mode=1` 跟踪 / `mode=2` 开火 |
| `/vision/target_pose` | `PoseStamped` | 预测击打位置（稳定/跟踪时） |
| `/vision/fire` | `std_msgs/Bool` | 显式开火信号 |
| `/vision/debug_image` | `Image` | 识别框 + 状态 + EKF 参数 |

调试：

```bash
ros2 run rqt_image_view rqt_image_view /vision/debug_image
ros2 topic echo /vision/fire
ros2 topic echo /vision/target_pose --once
ros2 topic echo /score --once
```

---

## 5. 测试

```bash
cd ros2_ws/src/robomini_vision
/usr/bin/python3 -m pytest -q
# 29 passed
```

覆盖：检测 4/2 根、几何投影/弹道、LS 预测、EKF 2.5 s 初始化门限、空窗口保护、
无目标回中心、俯仰轴枪口位置、big/small 禁用 static、裁剪 P 同步。

---

## 6. 实测

- **LS（mode=0，fixed 起始）**：8 s 内 5 fixed + 1 random_fixed，6 发，`/vision/fire` 正常翻转；
- **EKF（mode=1，big，a=1.0，ω=1.95，ekf_a0=1.0，ekf_w0=1.95）**：
  - 2.5 s 初始化日志正常；
  - 1.5 s 收敛 + 0.6 s 稳定后输出 FIRE；
  - 测试中可命中大机关（受检测抖动/换靶影响，建议用 `ekf_a0/w0` 固定已知参数）。
- 如果 EKF 命中率不理想，优先：
  1. 确认启动时已经是 big/small；
  2. 用 `ekf_a0/w0` 给定已知 a/w；
  3. 调 `ekf_r`、`ekf_settle_seconds`、`track_tolerance`；
  4. fixed/random_fixed 直接用 `mode=0`。

---

## 7. 注意

- 所有角度 rad、长度 m；`/vision/target_pose` 为世界系，无 TF。
- `lost_grace_seconds` 内只保持上一指令、不开火；超过后回机关中心。
- EKF 的 a/w/lambda 在短窗口内不一定完全可辨；已知大机关参数时用 `ekf_a0/w0` 更稳。
- 检测是 HSV，实车需重新标定阈值。
