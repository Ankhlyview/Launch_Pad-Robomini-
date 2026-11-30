"""Detection tests for detect_of_buff (traditional HSV light-bar detector)."""

import cv2
import numpy as np
import pytest

from robomini_vision.detect_of_buff import Detect

BLUE = (255, 159, 0)      # BGR of the simulated blue light bars


def _blank(width=640, height=480):
    return np.zeros((height, width, 3), dtype=np.uint8)


def _bar(img, cx, cy, w, h, color):
    cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)),
                  (int(cx + w / 2), int(cy + h / 2)), color, -1)


def _pending_cross(img, cx, cy, color):
    _bar(img, cx, cy - 37, 12, 24, color)
    _bar(img, cx, cy + 37, 12, 24, color)
    _bar(img, cx - 37, cy, 24, 12, color)
    _bar(img, cx + 37, cy, 24, 12, color)


def _active_pair(img, cx, cy, color):
    _bar(img, cx - 37, cy, 24, 12, color)
    _bar(img, cx + 37, cy, 24, 12, color)


def test_pending_blue_cross():
    img = _blank()
    _pending_cross(img, 320, 240, BLUE)
    blades = Detect("blue").detect_process(img)
    assert len(blades) == 1
    assert blades[0].state == 1
    assert blades[0].num_bars == 4
    assert blades[0].center_x == pytest.approx(320, abs=3)
    assert blades[0].center_y == pytest.approx(240, abs=3)


def test_active_blue_pair():
    img = _blank()
    _active_pair(img, 320, 240, BLUE)
    blades = Detect("blue").detect_process(img)
    assert len(blades) == 1
    assert blades[0].state == 0
    assert blades[0].num_bars == 2
