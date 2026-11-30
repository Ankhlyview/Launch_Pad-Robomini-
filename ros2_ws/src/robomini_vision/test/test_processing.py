"""Tests for the pure processing/state-machine layer."""

import numpy as np

from robomini_vision import geometry_of_world as gw
from robomini_vision.processing import RuneProcessor, VisionUpdate


def test_update_without_intrinsics_returns_none():
    proc = RuneProcessor(mode=0)
    assert proc.update(np.zeros((10, 10, 3), np.uint8), None, 0.0, 0.0) is None


def test_lost_target_commands_center():
    proc = RuneProcessor(mode=0, debug=False)
    proc._last_image = np.zeros((10, 10, 3), np.uint8)
    udp = proc._center_update(0.0, 0.0, [], "LOST->CENTER")
    assert isinstance(udp, VisionUpdate)
    assert udp.mode == 1
    assert udp.fire is False
    assert udp.target is None
    assert udp.state == "LOST->CENTER"


def test_center_target_is_hub():
    proc = RuneProcessor(mode=0, side="blue")
    center = proc._center_target()
    assert abs(center[0]) < 1e-12
    assert center[1] == gw.geometry_init("blue")["plane_y"]
    assert center[2] == gw.hub_height


def test_black_image_returns_to_center():
    proc = RuneProcessor(mode=0, debug=False)
    k = [1108.5, 0, 640, 0, 1108.5, 360, 0, 0, 1]
    img = np.zeros((480, 640, 3), np.uint8)
    udp = proc.update(img, k, 0.0, 0.0)
    assert udp is not None
    assert udp.mode == 1
    assert udp.fire is False
    assert udp.target is None
    assert np.isfinite(udp.yaw) and np.isfinite(udp.pitch)
