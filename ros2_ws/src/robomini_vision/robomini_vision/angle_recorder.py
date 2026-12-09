"""CSV recorder for camera angle / EKF prediction diagnostics.

The recorder is deliberately ROS-free.  ``exchange_info.py`` fills one row per
processed camera frame:

* ``gt_theta``       : /rune/state pending target angle (simulation truth)
* ``obs_theta``      : angle from the camera detection
* ``pred_now``       : model prediction at the current frame time
* ``pred_theta``     : processor output angle (lead / locked impact angle)
* ``err_*``          : wrapped differences against gt_theta
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any


FIELDS = [
    "wall_time",
    "image_stamp_sec",
    "image_stamp_nsec",
    "gt_stamp_sec",
    "gt_stamp_nsec",
    "gt_age",
    "control_mode",
    "rune_mode",
    "state",
    "gt_rune_mode",
    "gt_theta",
    "obs_theta",
    "pred_now",
    "pred_theta",
    "err_obs",
    "err_pred_now",
    "err_pred_theta",
    "horizon",
    "fire",
    "visible",
    "ekf_a",
    "ekf_w",
    "ekf_lambda",
]


class AngleRecorder:
    def __init__(self, path: str):
        p = Path(path).expanduser()
        if p.parent and str(p.parent) != ".":
            p.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(p)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS,
                                      extrasaction="ignore")
        self._writer.writeheader()
        self._file.flush()

    @staticmethod
    def _clean(value: Any):
        if value is None:
            return ""
        if isinstance(value, bool):
            return int(value)
        return value

    def write(self, **values) -> None:
        row = {field: self._clean(values.get(field)) for field in FIELDS}
        self._writer.writerow(row)
        # 每帧刷新，运行过程中可以直接 tail / matplotlib 读取
        self._file.flush()

    def close(self) -> None:
        try:
            self._file.flush()
            os.fsync(self._file.fileno())
        except OSError:
            pass
        self._file.close()
