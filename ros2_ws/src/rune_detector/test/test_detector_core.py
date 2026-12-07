import cv2
import numpy as np

from rune_detector.detector_core import Detect


def make_image(bars):
    img = np.zeros((480, 640, 3), np.uint8)
    for cx, cy, w, h in bars:
        cv2.rectangle(img, (cx - w // 2, cy - h // 2),
                      (cx + w // 2, cy + h // 2), (255, 159, 0), -1)
    return img


def test_four_bars_is_pending_target():
    img = make_image([
        (320, 195, 12, 24), (320, 285, 12, 24),
        (285, 240, 24, 12), (355, 240, 24, 12),
    ])
    blades = Detect("blue").detect_process(img)
    assert len(blades) == 1
    assert blades[0].state == 1
    assert blades[0].num_bars == 4


def test_two_bars_is_active():
    img = make_image([
        (320, 210, 12, 24), (320, 270, 12, 24),
    ])
    blades = Detect("blue").detect_process(img)
    assert len(blades) == 1
    assert blades[0].state == 0
    assert blades[0].num_bars == 2


def test_blank_image_has_no_detection():
    img = np.zeros((480, 640, 3), np.uint8)
    assert Detect("blue").detect_process(img) == []
