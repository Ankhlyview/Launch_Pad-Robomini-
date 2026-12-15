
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
    theta: Optional[float]
    quat: Optional[tuple]
    state: str
    debug: Optional[np.ndarray]
    event: Optional[str] = None
    # 诊断记录用：当前量测角、当前时刻模型预测角、预测提前量
    obs_theta: Optional[float] = None
    pred_now: Optional[float] = None
    horizon: Optional[float] = None


class RuneProcessor:
    def __init__(
        self,
        side: str = "blue",
        mode: int = 0,
        ball_speed: float = 12.0,
        lead_ls: float = 0.06,
        lead_ekf: float = 0.20,
        ekf_init_seconds: float = 2.5,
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
        rune_mode: str = "big",
        ekf_q_theta: float = 1e-6,
        ekf_q_a: float = 1e-8,
        ekf_q_w: float = 1e-10,
        ekf_q_lambda: float = 1e-8,
        fixed_pred_time: float = 0.1,
        transpose_time: float = 0.05,
        target_timeout_seconds: float = 2.8,
        debug: bool = True,
    ) -> None:
        self.side = side
        self.mode = int(mode)
        self.ball_speed = float(ball_speed)
        self.lead_ls = float(lead_ls)          # 最小二乘法的追踪的提前的时间
        self.lead_ekf = float(lead_ekf)        # EKF的追踪的提前的时间
        self.ekf_init_seconds = float(ekf_init_seconds)
        self.rune_mode = str(rune_mode).lower()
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
            rune_mode=self.rune_mode,
            ekf_q=(float(ekf_q_theta), float(ekf_q_a),
                   float(ekf_q_w), float(ekf_q_lambda)),
            transpose_time=float(transpose_time),
        )

        self.stable_since = None
        self.ekf_ready_at = None
        self.last_theta = None
        self.last_state = None
        self.last_seen = None
        self.last_update = None

        # 运动预瞄准：稳定后持续跟踪“当前预测 + 飞行时间”的未来命中点
        self.have_target = False
        self.fixed_pred_time = float(fixed_pred_time)
        self.flight_time = None
        self.pred_stable_since = None

        # 每个换靶周期的超时：2.8 s 内没有 FIRE，就等下一次换靶再尝试
        self.target_timeout_seconds = float(target_timeout_seconds)
        self.target_start_time = None
        self.target_has_fired = False
        self.waiting_next_target = False
        self.last_obs_theta = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _center_target(self):
        """返回旋转中心的世界坐标"""
        g = gw.geometry_init(self.side)
        return np.array([0.0, g["plane_y"], gw.hub_height], dtype=float)

    def _event(self, state):
        """返回事件,主要是进行改变的"""
        if state != self.last_state:
            self.last_state = state
            return state
        return None

    def _draw(self, image, blades, state):
        """在图像上进行绘图和书写一些标志"""
        vis = db.draw_blades(image, blades) if image is not None else None
        if vis is None:
            return None
        cv2.putText(vis, state, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, state, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if self.mode == 1 and self.fit.X is not None:
            a, w = self.fit.X[1], self.fit.X[2]
            cv2.putText(vis, f"EKF a={a:.3f} w={w:.3f}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"EKF a={a:.3f} w={w:.3f}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        elif self.mode == 0:
            cv2.putText(vis, f"LS n={len(self.fit.window_theta)}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"LS n={len(self.fit.window_theta)}", (12, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def _reset_lock(self):
        """在稳定之后进行的预瞄的参数的reset"""
        self.have_target = False
        self.flight_time = None
        self.pred_stable_since = None

    def _reset_attempt(self):
        """初始化所有的识别的量"""
        self._reset_lock()
        self.stable_since = None
        self.last_theta = None
        self.target_start_time = None
        self.target_has_fired = False
        self.waiting_next_target = False
        self.last_obs_theta = None

    def _start_target_attempt(self, now):
        """开始一个目标的初始化"""
        self._reset_lock()
        self.stable_since = None
        self.last_theta = None
        self.target_start_time = now
        self.target_has_fired = False
        self.waiting_next_target = False

    def _target_switched(self, obs_theta):
        """用当前观测角检测 72° 换靶（而不是用预测角）。"""
        # 这里这个72可以用更小一点的值
        if obs_theta is None:
            return False
        if self.last_obs_theta is None:
            self.last_obs_theta = float(obs_theta)
            return False
        jump = abs(gw.wrap_pi(float(obs_theta) - self.last_obs_theta))
        self.last_obs_theta = float(obs_theta)
        return jump > 0.5 * (2.0 * math.pi / 5.0)

    def _target_timed_out(self, now):
        """是否超时,这个超时是为了防止在球飞行的过程中换靶"""
        if not self.fire_enabled or self.target_has_fired:
            return False
        if self.target_start_time is None:
            return False
        return (now - self.target_start_time) >= self.target_timeout_seconds

    def _waiting_update(self, image, blades, yaw, pitch, now):
        """超时等待换靶：云台回中心，但 EKF 仍正常更新/预测。"""
        if self.mode == 1:
            if self.fit.ekf_ready:
                self.fit.predict(self.lead_ekf)
            else:
                self.fit.try_init_ekf()
        return self._center_update(image, blades, yaw, pitch,
                                   "WAIT_NEXT_TARGET")

    def _obs_theta(self):
        if self.fit.have_z == 1 and self.fit.Z is not None:
            return float(self.fit.theta_sign * self.fit.Z)
        return None

    def _pred_now(self):
        """当前时刻的模型预测角（不推进 EKF 状态）。"""
        if not self.fit.window_theta:
            return None
        if self.mode == 0:
            val = self.fit.Omega(0.0)
            return None if val is None else float(self.fit.theta_sign * val)
        if not self.fit.ekf_ready:
            return None
        val = self.fit.predict(0.0, True)
        return None if val is None else float(self.fit.theta_sign * val)

    def _annotate(self, upd, horizon=None):
        upd.obs_theta = self._obs_theta()
        upd.pred_now = self._pred_now()
        upd.horizon = None if horizon is None else float(horizon)
        return upd

    def _center_update(self, image, blades, yaw, pitch, state):
        """这个是给云台在没有目标/超时返回等情况下的返回旋转中心的指令"""
        yaw_c, pitch_c = gw.aim_at(
            self.side, self._center_target(), self.ball_speed, yaw, pitch, 3)
        upd = VisionUpdate(
            yaw=yaw_c, pitch=pitch_c, mode=1, fire=False,
            target=None, theta=None, quat=None, state=state,
            debug=self._draw(image, blades, state) if self.debug_enabled else None,
            event=self._event(state))
        self.last_update = self._annotate(upd)
        return self.last_update

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------
    def update(self, image, k, yaw, pitch, stamp=None):
        if image is None or k is None:
            return None
        self.fit.k = np.asarray(k, dtype=float)
        self.fit.get_value(image, yaw, pitch, stamp=stamp)
        now = self.fit.now
        blades = self.fit.window_blade[-1] if self.fit.window_blade else []

        has_target = (self.fit.have_z == 1) and bool(self.fit.window_theta)
        # 这个是是否有目标()
        if not has_target:
            # EKF 不停止：没有量测时只做时间更新，继续维护模型。
            if self.mode == 1 and self.fit.ekf_ready and self.fit.X is not None:
                try:
                    self.fit.run_ekf(0.0)
                except Exception:  
                    pass

            # 短时丢帧保持上一指令，避免 FIRE 后立刻回中。
            if (self.last_seen is not None
                    and now - self.last_seen <= self.lost_grace_seconds
                    and self.last_update is not None):
                # 短时丢帧也打断连续预瞄计时，重新捕获后必须重新稳定
                self.pred_stable_since = None
                self.stable_since = None
                upd = VisionUpdate(
                    yaw=self.last_update.yaw, pitch=self.last_update.pitch,
                    mode=1, fire=False, target=None, theta=None, quat=None,
                    state="HOLD",
                    debug=self._draw(image, blades, "HOLD") if self.debug_enabled else None,
                    event=self._event("HOLD"))
                self.last_update = upd
                return upd

            self.stable_since = None
            self.last_theta = None
            self.last_seen = None
            self._reset_attempt()
            return self._center_update(image, blades, yaw, pitch, "LOST->CENTER")

        self.last_seen = now

        # 换靶周期管理：从换靶开始计时，2.8 s 没有 FIRE 就等下一次换靶。
        obs_theta = self._obs_theta()
        switched = self._target_switched(obs_theta)
        if switched or self.target_start_time is None:
            self._start_target_attempt(now)

        if self.waiting_next_target:
            return self._waiting_update(image, blades, yaw, pitch, now)

        if self._target_timed_out(now):
            self.waiting_next_target = True
            self._reset_lock()
            return self._waiting_update(image, blades, yaw, pitch, now)

        # ---------------- EKF: first ekf_init_seconds ----------------
        if self.mode == 1 and not self.fit.ekf_ready:
            if self.fit.try_init_ekf():
                self.ekf_ready_at = now
                event = (f"EKF init done: a={self.fit.X[1]:.4f} "
                         f"w={self.fit.X[2]:.4f} lambda={self.fit.X[3]:.3f}")
                upd = self._center_update(image, blades, yaw, pitch, "EKF_INIT_DONE")
                upd.event = event
                return upd
            return self._center_update(image, blades, yaw, pitch, "EKF_INIT")

        # ---------------- motion pre-aim ----------------
        # 稳定后进入持续运动预瞄：每帧按当前预测 + 飞行时间重算未来命中点。
        if self.have_target and self.flight_time is not None:
            return self._move_update(image, blades, yaw, pitch, now)

        return self._track_update(image, blades, yaw, pitch, now)

    def _move_update(self, image, blades, yaw, pitch, now):
        """预瞄算法,主要就是在维护EKF的同时进行飞行时间的预测"""
        if self.mode == 0:
            theta_model = self.fit.Omega(self.lead_ls)
        else:
            theta_model = self.fit.predict(self.lead_ekf)
        if theta_model is None:
            self.pred_stable_since = None
            return self._center_update(image, blades, yaw, pitch, "WAIT_PREDICTION")

        real_theta = self.fit.theta_sign * float(theta_model)
        target = gw.target_point(self.side, real_theta)
        jump = None
        if self.last_theta is not None:
            jump = abs(gw.wrap_pi(real_theta - self.last_theta))
        self.last_theta = real_theta
        if jump is not None and jump > 0.5 * (2.0 * math.pi / 5.0):
            self._reset_lock()
            self.stable_since = None
            return self._center_update(image, blades, yaw, pitch, "LOST->CENTER")
        # 上面都是用来进行这个跳变检测的,并且维护这个EKF的更新()

        # 每帧根据当前目标重算飞行时间（固定靶/运动靶都适用）
        self.flight_time = (gw.flight_time_noair(self.side, target, self.ball_speed)
                            + self.fixed_pred_time)

        if self.mode == 0:
            theta_target = self.fit.Omega(self.flight_time)
        else:
            theta_target = self.fit.predict(self.flight_time, True)
        if theta_target is None:
            theta_target = theta_model

        real_target = self.fit.theta_sign * float(theta_target)
        target = gw.target_point(self.side, real_target)
        yaw_n, pitch_n = gw.aim_at(self.side, target, self.ball_speed,
                                   yaw, pitch, 3)

        err_yaw = gw.wrap_pi(yaw_n - yaw)
        err_pitch = pitch_n - pitch
        aligned_track = (abs(err_yaw) < self.track_tolerance
                         and abs(err_pitch) < self.track_tolerance)
        # tarck_tolerance这个是用来进行这个精度调控的

        if aligned_track:
            if self.pred_stable_since is None:
                self.pred_stable_since = now
            stable = (now - self.pred_stable_since) >= self.stable_seconds
            # stable_seconds是用来进行稳定时间的
        else:
            # 必须清零的是 pred_stable_since，不是 stable_since
            self.pred_stable_since = None
            stable = False

        fire = bool(self.fire_enabled and stable)
        if fire:
            self.target_has_fired = True
        state = "FIRE" if fire else "STACK"
        upd = VisionUpdate(
            yaw=yaw_n, pitch=pitch_n, mode=2 if fire else 1, fire=fire,
            target=target, theta=real_target,
            quat=tuple(gw.target_quaternion(self.side, real_target)),
            state=state,
            debug=self._draw(image, blades, state) if self.debug_enabled else None,
            event=self._event(state))
        self.last_update = self._annotate(upd, horizon=self.flight_time)
        return self.last_update


    def _track_update(self, image, blades, yaw, pitch, now):
        """追踪算法,必须要在预瞄之前追上这个靶"""
        track_ready = True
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
            return self._center_update(image, blades, yaw, pitch, "WAIT_PREDICTION")

        real_theta = self.fit.theta_sign * float(theta_model)
        target = gw.target_point(self.side, real_theta)
        yaw_c, pitch_c = gw.aim_at(self.side, target, self.ball_speed,
                                   yaw, pitch, 3)

        if self.last_theta is not None:
            jump = abs(gw.wrap_pi(real_theta - self.last_theta))
            if jump > 0.5 * (2.0 * math.pi / 5.0):
                self.stable_since = None
        self.last_theta = real_theta

        err_yaw = gw.wrap_pi(yaw_c - yaw)
        err_pitch = pitch_c - pitch
        aligned_track = (abs(err_yaw) < self.track_tolerance
                         and abs(err_pitch) < self.track_tolerance)

        if track_ready and aligned_track:
            if self.stable_since is None:
                self.stable_since = now
            stable = (now - self.stable_since) >= self.stable_seconds
        else:
            self.stable_since = None
            stable = False

        if not stable:
            state = "TRACK" if track_ready else ("EKF_SETTLE" if self.mode == 1 else "LS_WARMUP")
            upd = VisionUpdate(
                yaw=yaw_c, pitch=pitch_c, mode=1, fire=False,
                target=target, theta=real_theta,
                quat=tuple(gw.target_quaternion(self.side, real_theta)),
                state=state,
                debug=self._draw(image, blades, state) if self.debug_enabled else None,
                event=self._event(state))
            lead = self.lead_ls if self.mode == 0 else self.lead_ekf
            self.last_update = self._annotate(upd, horizon=lead)
            return self.last_update

        # ---- 稳定：进入运动预瞄准 ----
        flight = gw.flight_time_noair(self.side, target, self.ball_speed)
        pred_time = max(0.0, flight) + self.fixed_pred_time
        self.flight_time = flight + self.fixed_pred_time
        if self.mode == 0:
            theta_target = self.fit.Omega(pred_time)
        else:
            theta_target = self.fit.predict(pred_time, True)
        if theta_target is None:
            theta_target = theta_model

        real_target = self.fit.theta_sign * float(theta_target)
        target_pred = gw.target_point(self.side, real_target)
        yaw_n, pitch_n = gw.aim_at(self.side, target_pred, self.ball_speed,
                                   yaw, pitch, 3)
        self.have_target = True
        self.pred_stable_since = None
        state = "STACK"
        upd = VisionUpdate(
            yaw=yaw_n, pitch=pitch_n, mode=1, fire=False,
            target=target_pred, theta=real_target,
            quat=tuple(gw.target_quaternion(self.side, real_target)),
            state=state,
            debug=self._draw(image, blades, state) if self.debug_enabled else None,
            event=self._event(state))
        self.last_update = self._annotate(upd, horizon=pred_time)
        return self.last_update
