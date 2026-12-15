"""Pure pose / aim-angle solver for a pending rune target.

No ROS imports.  Input is a pixel detection center plus camera intrinsics and
current gimbal yaw/pitch.  Output is the target world pose and the yaw/pitch
delta the barrel must rotate through to aim at it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from . import geometry_of_world as gw


@dataclass
class AimSolution:
    theta: float                 # target angle on the X-Z orbit (rad)
    target: np.ndarray           # target center in world frame (m)
    quaternion: Tuple[float, float, float, float]  # (w, x, y, z)
    aim_yaw: float               # absolute gimbal yaw to hit target (rad)
    aim_pitch: float             # absolute gimbal pitch to hit target (rad)
    delta_yaw: float             # shortest yaw rotation from current yaw (rad)
    delta_pitch: float           # pitch change from current pitch (rad)
    distance: float              # muzzle -> target distance (m)


def solve_aim(pixel_u: float,
              pixel_v: float,
              k,
              side: str,
              current_yaw: float,
              current_pitch: float,
              ball_speed: float) -> Optional[AimSolution]:
    """Pixel -> plane -> orbit theta -> world pose -> barrel yaw/pitch delta."""
    if k is None:
        return None
    point = gw.pixel_to_plane(float(pixel_u), float(pixel_v),
                              np.asarray(k, dtype=float), side,
                              float(current_yaw), float(current_pitch))
    if point is None:
        return None

    theta = gw.point_to_theta(side, point)
    # 吸附到机关圆周，得到靶中心的稳定世界坐标
    target = gw.target_point(side, theta)
    quat = gw.target_quaternion(side, theta)

    aim_yaw, aim_pitch = gw.aim_at(
        side, target, float(ball_speed),
        float(current_yaw), float(current_pitch), 3)

    delta_yaw = gw.wrap_pi(float(aim_yaw) - float(current_yaw))
    delta_pitch = float(aim_pitch) - float(current_pitch)
    muzzle = gw.muzzle_position(side, float(current_yaw), float(current_pitch))
    distance = float(np.linalg.norm(target - muzzle))

    return AimSolution(
        theta=float(theta),
        target=target,
        quaternion=tuple(float(v) for v in quat),
        aim_yaw=float(aim_yaw),
        aim_pitch=float(aim_pitch),
        delta_yaw=float(delta_yaw),
        delta_pitch=float(delta_pitch),
        distance=distance,
    )
