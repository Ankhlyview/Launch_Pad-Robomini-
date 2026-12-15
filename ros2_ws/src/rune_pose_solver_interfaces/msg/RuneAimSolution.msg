# 待激活靶位姿 + 枪管当前朝向的偏转角（无 stamp / frame_id）

# 靶中心世界位姿：position 单位 m，orientation 为四元数
geometry_msgs/Pose pose

# 当前云台 yaw 到目标瞄准 yaw 的最短偏转，单位 rad
float64 delta_yaw

# 当前云台 pitch 到目标瞄准 pitch 的偏转，单位 rad
float64 delta_pitch
