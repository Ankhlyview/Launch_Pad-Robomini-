import math

import numpy as np

from rune_pose_solver import geometry_of_world as gw
from rune_pose_solver.pose_solver_core import solve_aim

K = [1108.5, 0.0, 640.0, 0.0, 1108.5, 360.0, 0.0, 0.0, 1.0]


def test_pixel_to_target_pose_and_aim_delta():
    theta_true = 0.35
    target_true = gw.target_point("blue", theta_true)
    u, v, depth = gw.world_to_pixel(target_true, K, "blue", 0.0, 0.0)
    assert depth > 0.0

    sol = solve_aim(u, v, K, "blue", 0.0, 0.0, 12.0)
    assert sol is not None
    assert abs(gw.wrap_pi(sol.theta - theta_true)) < 2e-4
    assert np.allclose(sol.target, target_true, atol=1e-3)
    assert math.isfinite(sol.aim_yaw)
    assert math.isfinite(sol.aim_pitch)
    assert math.isfinite(sol.delta_yaw)
    assert math.isfinite(sol.delta_pitch)
    assert sol.distance > 0.0


def test_returns_none_without_intrinsics():
    assert solve_aim(640, 360, None, "blue", 0.0, 0.0, 12.0) is None
