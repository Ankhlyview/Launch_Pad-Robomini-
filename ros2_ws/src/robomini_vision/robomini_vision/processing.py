"""Pure processing layer for the launch-pad vision package.

No ROS imports here: the ROS communication layer is ``exchange_info.py``.
The state machine is:

    WAIT / CENTER  ->  (first target)  ->  TRACK  ->  STABLE  ->  FIRE
         ^                                                    |
         +------------------- target lost --------------------+

* Least squares (mode=0): predict the pose ``lead_ls`` seconds ahead from the
  linear fit; once tracking is stable for ``stable_seconds``, output the
  predicted impact point and a fire request.
* EKF (mode=1): first collect ``ekf_init_seconds`` of samples to get a good
  initial state, then track/predict like LS.  The EKF itself is never stopped
  when the target is lost: ``run_ekf(0.0)`` keeps propagating the model while
  the gimbal returns to the hub centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from . import detect_of_buff as db
from . import geometry_of_world as gw
from .fitting_of_buff import Fitting


@dataclass
class VisionUpdate:
    yaw: float
    pitch: float
    mode: int                    # 1 = track, 2 = fire
    fire: bool
    target: Optional[np.ndarray]
    theta: Optional[float]       # real target angle (not the internal -theta)
    quat: Optional[tuple]
    state: str
    debug: Optional[np.ndarray]
    event: Optional[str] = None


class RuneProcessor:
    """Detect -> fit/EKF -> ballistic aim -> stable/fire state machine."""

    def __init__(
        self,
        side: str = "blue",
        mode: int = 0,
        ball_speed: float = 12.0,
        lead_ls: float = 0.06,
        lead_ekf: float = 0.20,
        ekf_init_seconds: float = 1.0,
        ekf_settle_seconds: float = 1.5,
        stable_seconds: float = 0.6,
        lost_grace_seconds: float = 0.2,
        track_tolerance: float = 0.04,
        fire: bool = True,
        fire_tolerance: float = 0.022,
        window: int = 60,
        min_length: int = 20,
        ekf_r: float = 1e-2,
        ekf_a0: float = 0.0,
        ekf_w0: float = 0.0,
        debug: bool = True,
    ) -> None:
        self.side = side
        self.mode = int(mode)
        self.ball_speed = float(ball_speed)
        self.lead_ls = float(lead_ls)
        self.lead_ekf = float(lead_ekf)
        self.ekf_init_seconds = float(ekf_init_seconds)
        self.ekf_settle_seconds = float(ekf_settle_seconds)
        self.stable_seconds = float(stable_seconds)
        self.lost_grace_seconds = float(lost_grace_seconds)
        self.track_tolerance = max(float(track_tolerance), float(fire_tolerance))
        self.fire_enabled = bool(fire)
        self.fire_tolerance = float(fire_tolerance)
        self.debug_enabled = bool(debug)

        self.fit = Fitting(
            None,
            mode=self.mode,
            color=side,
            length=int(window),
            min_length=int(min_length),
            init_seconds=self.ekf_init_seconds,
            ekf_r=float(ekf_r),
            ekf_a0=float(ekf_a0) if float(ekf_a0) > 0 else None,
            ekf_w0=float(ekf_w0) if float(ekf_w0) > 0 else None,
        )

        self.stable_since = None
        self.ekf_ready_at = None
        self.last_theta = None
        self.last_state = None
        self.last_seen = None
        self.last_update = None

        self.target_yaw = None
        self.target_pitch = None
        self.target_time = None
        self.have_target = False
        self.alpha = 0.6  # 这个是我们对于后面的相信的值
        self.fixed_pred_time = 0.1

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _center_target(self):
        g = gw.geometry_init(self.side)
        return np.array([0.0, g["plane_y"], gw.hub_height], dtype=float)

    def _draw(self, image, blades, state):
        vis = db.draw_blades(image, blades) if image is not None else None
        if vis is None:
            return None
        text = state
        cv2.putText(vis, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if self.mode == 1 and self.fit.X is not None:
            a, w = self.fit.X[1], self.fit.X[2]
            cv2.putText(vis, f"EKF a={a:.3f} w={w:.3f}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"EKF a={a:.3f} w={w:.3f}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        elif self.mode == 0:
            n = len(self.fit.window_theta)
            cv2.putText(vis, f"LS n={n}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"LS n={n}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def _center_update(self, yaw, pitch, blades, state):
        yaw_c, pitch_c = gw.aim_at(
            self.side, self._center_target(), self.ball_speed, yaw, pitch, 3)
        event = None
        if state != self.last_state:
            event = state
            self.last_state = state
        return VisionUpdate(
            yaw=yaw_c, pitch=pitch_c, mode=1, fire=False,
            target=None, theta=None, quat=None, state=state,
            debug=self._draw(self._last_image, blades, state) if self.debug_enabled else None,
            event=event)

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------
    def update(self, image, k, yaw, pitch):
        """Process one camera frame.

        ``image`` BGR, ``k`` CameraInfo.k, ``yaw``/``pitch`` measured gimbal
        angles.  Returns a :class:`VisionUpdate` or ``None`` if there is not
        enough information yet.
        """
        if image is None or k is None:
            return None
        self._last_image = image
        self.fit.k = np.asarray(k, dtype=float)
        self.fit.get_value(image, yaw, pitch)
        now = self.fit.now
        blades = self.fit.window_blade[-1] if self.fit.window_blade else []

        has_target = (self.fit.have_z == 1) and bool(self.fit.window_theta)
        if not has_target:
            # EKF 不停止：没有量测时只做时间更新，继续维护模型。
            if self.mode == 1 and self.fit.ekf_ready and self.fit.X is not None:
                try:
                    self.fit.run_ekf(0.0)
                except Exception:  # noqa: BLE001 - never let a prediction kill the node
                    pass
            # 短时丢帧（< lost_grace）保持上一次指令，避免 FIRE 后立刻回中。
            if (self.last_seen is not None
                    and now - self.last_seen <= self.lost_grace_seconds
                    and self.last_update is not None):
                upd = VisionUpdate(
                    yaw=self.last_update.yaw, pitch=self.last_update.pitch,
                    mode=1, fire=False, target=None, theta=None, quat=None,
                    state="HOLD", debug=self._draw(image, blades, "HOLD")
                    if self.debug_enabled else None)
                self.last_update = upd
                return upd
            self.stable_since = None
            self.last_theta = None
            self.last_seen = None
            upd = self._center_update(yaw, pitch, blades, "LOST->CENTER")
            self.last_update = upd
            return upd

        self.last_seen = now

        # ---------------- EKF: first 1 s initialisation ----------------
        if self.mode == 1 and not self.fit.ekf_ready:
            event = None
            if self.fit.try_init_ekf():
                self.ekf_ready_at = now
                event = (f"EKF init done: a={self.fit.X[1]:.4f} "
                         f"w={self.fit.X[2]:.4f} lambda={self.fit.X[3]:.3f}")
            else:
                state = "EKF_INIT"
                upd = self._center_update(yaw, pitch, blades, state)
                upd.event = event
                self.last_update = upd
                return upd
            upd = self._center_update(yaw, pitch, blades, "EKF_INIT_DONE")
            upd.event = event
            self.last_update = upd
            return upd

        """

        # ---------------- prediction ----------------
        track_ready = True
        theta_model = None
        if self.mode == 0:
            if len(self.fit.window_theta) < self.fit.min_length:
                track_ready = False
                theta_model = float(self.fit.window_theta[-1])
            else:
                theta_model = self.fit.Omega(self.lead_ls)
        else:
            settled = (self.ekf_ready_at is not None
                       and now - self.ekf_ready_at >= self.ekf_settle_seconds)
            track_ready = bool(settled)
            theta_model = self.fit.predict(self.lead_ekf)

        if theta_model is None:
            self.stable_since = None
            return self._center_update(yaw, pitch, blades, "WAIT_PREDICTION")

        real_theta = self.fit.theta_sign * float(theta_model)
        target = gw.target_point(self.side, real_theta)
        yaw_c, pitch_c = gw.aim_at(self.side, target, self.ball_speed,
                                   yaw, pitch, 3)

        # 换靶时重置稳定计时（72° 跳变）
        if self.last_theta is not None:
            jump = abs(gw.wrap_pi(real_theta - self.last_theta))
            if jump > 0.5 * (2.0 * math.pi / 5.0):
                self.stable_since = None
        self.last_theta = real_theta

        err_yaw = gw.wrap_pi(yaw_c - yaw)
        err_pitch = pitch_c - pitch
        aligned_fire = (abs(err_yaw) < self.fire_tolerance
                        and abs(err_pitch) < self.fire_tolerance)
        aligned_track = (abs(err_yaw) < self.track_tolerance
                         and abs(err_pitch) < self.track_tolerance)

        if track_ready and aligned_track:
            if self.stable_since is None:
                self.stable_since = now
            stable = (now - self.stable_since) >= self.stable_seconds
        else:
            self.stable_since = None
            stable = False

        fire = bool(self.fire_enabled and stable and aligned_track)
        if fire:
            state = "FIRE"
        elif track_ready:
            state = "TRACK"
        else:
            state = "EKF_SETTLE" if self.mode == 1 else "LS_WARMUP"

        event = None
        if state != self.last_state:
            event = state
            self.last_state = state

        quat = gw.target_quaternion(self.side, real_theta)
        upd = VisionUpdate(
            yaw=yaw_c, pitch=pitch_c, mode=2 if fire else 1, fire=fire,
            target=target, theta=real_theta, quat=tuple(quat),
            state=state,
            debug=self._draw(image, blades, state) if self.debug_enabled else None,
            event=event)
        self.last_update = upd
        return upd

        """
        if self.have_target is True and self.target_yaw is not None and self.target_pitch is not None :
            theta_model = None
            theta_target = None
            if self.mode == 0:
                if len(self.fit.window_time) < self.fit.min_length:
                    raise ValueError("常理来讲没有这种情况1")
                theta_model = self.fit.Omega(self.lead_ls)
                theta_target = self.fit.Omega(self.target_time - now)
            else:
                if not self.fit.ekf_ready:
                    raise ValueError("常理来讲没有这种情况2")
                theta_model = self.fit.predict(self.lead_ekf)
                theta_target = self.fit.predict(self.target_time-now,True)
                # 这个是不做正常更新的，单纯是为了给一个更合理的估计

            if theta_model is None and theta_target is None:
                raise ValueError("常理来讲没有这个情况3")
            
            real_theta = self.fit.theta_sign * float(theta_model)
            real_theta_target = self.fit.theta_sign * float(theta_target)

            target = gw.target_point(self.side,real_theta_target)
            yaw_n,pitch_n = gw.aim_at(self.side,target,self.ball_speed,yaw,pitch,3)

            if self.last_theta is not None:
                jump = abs(gw.wrap_pi(real_theta - self.last_theta))
                if jump > 0.5 * (2.0 * math.pi/5.0):
                    upd = self._center_update(yaw,pitch,blades,"准备打靶的期间出现跳变")
            self.last_theta = real_theta
            err_yaw = abs(yaw_n - self.target_yaw)
            err_pitch = abs(pitch_n-self.target_pitch)
            if err_yaw <= self.fire_tolerance and err_pitch <= self.fire_tolerance:
                upd = VisionUpdate(yaw = yaw_n,pitch=pitch_n,mode=2,target=target,state = "FIRE",debug = None,event = "fire")
            else:
                self.target_yaw = self.alpha * yaw_n + (1-self.alpha)*self.target_yaw
                self.target_pitch = self.alpha * pitch_n + (1-self.alpha)*self.target_pitch
                upd = VisionUpdate(yaw = self.target_yaw,pitch = self.target_pitch,mode = 1,target = target,state = "STACK",debug = None,event = "stack")
            self.last_update = upd
            return upd
        else:
            track_ready = True
            theta_model = None
            if self.mode == 0:
                if len(self.fit.window_theta) < self.fit.min_length:
                    track_ready = False
                    theta_model = float(self.fit.window_theta[-1])
                else:
                    theta_model = self.fit.Omega(self.lead_ls)
            else:
                settled = (self.ekf_ready_at is not None
                        and now - self.ekf_ready_at >= self.ekf_settle_seconds)
                track_ready = bool(settled)
                theta_model = self.fit.predict(self.lead_ekf)

            if theta_model is None:
                self.stable_since = None
                return self._center_update(yaw, pitch, blades, "WAIT_PREDICTION")

            real_theta = self.fit.theta_sign * float(theta_model)
            target = gw.target_point(self.side, real_theta)
            yaw_c, pitch_c = gw.aim_at(self.side, target, self.ball_speed,
                                    yaw, pitch, 3)

            # 换靶时重置稳定计时（72° 跳变）
            if self.last_theta is not None:
                jump = abs(gw.wrap_pi(real_theta - self.last_theta))
                if jump > 0.5 * (2.0 * math.pi / 5.0):
                    self.stable_since = None
            self.last_theta = real_theta

            err_yaw = gw.wrap_pi(yaw_c - yaw)
            err_pitch = pitch_c - pitch
            aligned_fire = (abs(err_yaw) < self.fire_tolerance
                            and abs(err_pitch) < self.fire_tolerance)
            aligned_track = (abs(err_yaw) < self.track_tolerance
                            and abs(err_pitch) < self.track_tolerance)

            if track_ready and aligned_track:
                if self.stable_since is None:
                    self.stable_since = now
                stable = (now - self.stable_since) >= self.stable_seconds
            else:
                self.stable_since = None
                stable = False

            if stable :
                pred_time = gw.flight_time_noair(self.side,_,self.ball_speed)
                self.target_time = now + pred_time + self.fixed_pred_time
                if self.mode == 0:
                    target_theta = self.fit.Omega(pred_time+self.fixed_pred_time)
                else:
                    target_theta = self.fit.predict(pred_time+self.fixed_pred_time,True)
                real_theta = self.fit.theta_sign * target_theta
                target = gw.target_point(self.side,real_theta)
                yaw_n,pitch_n = gw.aim_at(self.side,target,self.ball_speed,yaw,pitch,3)
                self.target_yaw,self.target_pitch = yaw_n,pitch_n
                self.have_target = True
                upd = VisionUpdate(yaw= yaw_n,pitch=pitch_n,mode = 1,target = target,state = "stack",debug=None,event = "stack")
            else:
                upd = VisionUpdate(yaw= yaw_c,pitch=pitch_c,mode=1,target=target,state="STACK",debug=None,event="stack")
            self.last_update = upd
            return upd
        # 这样写的话会有一点点的小问题，在last_upd上





            
