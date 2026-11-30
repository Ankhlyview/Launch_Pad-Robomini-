"""Geometry / ballistics tests for the DoubleDecouple-style implementation."""

import math

import numpy as np
import pytest

from robomini_vision import geometry_of_world as g

K = [1108.5118865966797, 0.0, 640.0,
     0.0, 1108.5120105743408, 360.0,
     0.0, 0.0, 1.0]


@pytest.mark.parametrize("side", ["blue", "red"])
def test_target_on_orbit(side):
    theta = 0.4
    point = g.target_point(side, theta)
    axis = g.geometry_init(side)["axis"]
    radius = math.hypot(point[0] - axis[0], point[2] - axis[2])
    assert radius == pytest.approx(g.orbital_r, abs=1e-9)
    assert point[1] == pytest.approx(g.geometry_init(side)["plane_y"])
    assert g.point_to_theta(side, point) == pytest.approx(theta, abs=1e-9)


@pytest.mark.parametrize("side", ["blue", "red"])
@pytest.mark.parametrize("yaw,pitch", [(0.0, 0.0), (0.2, 0.3), (-0.4, 0.1)])
def test_pixel_plane_round_trip(side, yaw, pitch):
    point = g.target_point(side, 0.4)
    uv = g.world_to_pixel(point, K, side, yaw, pitch)
    assert uv is not None
    u, v, depth = uv
    assert depth > 0.0
    recovered = g.pixel_to_plane(u, v, K, side, yaw, pitch)
    assert recovered is not None
    np.testing.assert_allclose(recovered, point, atol=1e-9)


@pytest.mark.parametrize("side", ["blue", "red"])
def test_aim_solution_hits_target(side):
    speed = 12.0
    target = g.target_point(side, 0.5)
    yaw, pitch = g.aim_at(side, target, speed, 0.0, 0.0, 3)

    assert -g.yaw_limit <= yaw <= g.yaw_limit
    assert g.pitch_min <= pitch <= g.pitch_max

    muzzle = g.muzzle_position(side, yaw, pitch)
    direction = g.rot_z(g.geometry_init(side)["base_yaw"] + yaw) @ g.rot_x(pitch) @ np.array([0.0, 1.0, 0.0])
    horizontal = math.hypot(target[0] - muzzle[0], target[1] - muzzle[1])
    flight = horizontal / (speed * math.cos(pitch))
    hit = muzzle + direction * speed * flight
    hit[2] -= 0.5 * g.gravity * flight * flight
    np.testing.assert_allclose(hit, target, atol=5e-3)


def test_pitch_pivot_muzzle_matches_simulation():
    # Measured with gz model / launcher state at pitch=0.298272.
    muzzle = g.muzzle_position("blue", 0.0, 0.298272)
    np.testing.assert_allclose(muzzle, [0.0, -1.936584, 0.529320], atol=2e-3)


def test_target_quaternion_is_rotation():
    q = g.target_quaternion("blue", 0.7)
    rotation = g.quat_to_matrix(q)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)
