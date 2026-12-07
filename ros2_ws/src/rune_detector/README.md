# rune_detector

独立靶识别包：输入可以是 ROS 图像话题，也可以是本地图片/目录；输出检测结果和识别后的调试图。

## 构建

```bash
cd ~/Gitclone/Launch_Pad
./build.sh --packages-select rune_detector
```

## 输入模式

### 1. ROS 图像话题

```bash
./detect.sh
# 或
ros2 launch rune_detector detector.launch.py \
  input_mode:=ros image_topic:=/camera/image_raw
```

### 2. 本地单张图片

```bash
./detect.sh input_mode:=file image_path:=/path/to/test.png
```

### 3. 本地目录

```bash
./detect.sh input_mode:=file image_path:=/path/to/images
```

目录按文件名排序处理；`file_period` 控制每张之间的间隔，`loop_files` 控制是否循环。

### 4. 无显示器 / 只保存

```bash
./detect.sh input_mode:=file image_path:=/path/to/images \
  show_window:=false save_dir:=/tmp/rune_out
```

## 输出

| 话题 | 类型 | 说明 |
|---|---|---|
| `/rune/detections` | `vision_msgs/Detection2DArray` | pending/active 检测结果 |
| `/rune/detection/debug_image` | `sensor_msgs/Image` | 画框后的图像 |

本地模式也会在 `show_window=true` 时弹窗；`save_dir` 非空时保存 `*_detected.jpg`。

## 调参

`config/detector.yaml`：

- `color`: blue / red
- `min_bar_area`, `max_bar_area`
- `cluster_dist`
- `file_period`, `loop_files`
- `show_window`, `save_dir`, `publish_debug`

## 测试

```bash
cd ros2_ws/src/rune_detector
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m pytest -q -p no:cacheprovider
```
