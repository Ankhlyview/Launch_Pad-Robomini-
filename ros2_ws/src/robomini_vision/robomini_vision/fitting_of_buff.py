from collections import deque

import math
import time

import numpy as np

from . import detect_of_buff as db
from . import geometry_of_world as gw
from . import myEKF

try:                       # exchange_info 目前还是占位文件，导入失败也不影响本模块
    from . import exchange_info as ei
except Exception:          # noqa: BLE001
    ei = None


class Fitting:
    def __init__(self, k, mode=0, color="blue", min_length=30, length=50,
                 init_seconds=2.5, min_init_samples=10, theta_sign=-1.0,
                 ekf_r=1e-2, ekf_a0=None, ekf_w0=None,
                 rune_mode="big", ekf_q=None, transpose_time=0.05):
        self.mode = int(mode)             # 0 最小二乘, 1 EKF
        self.init_seconds = float(init_seconds)
        self.rune_mode = str(rune_mode).lower()
        # 大/小机关是旋转靶，不能套用 fixed/random_fixed 的 static_mode
        self.rotating = self.rune_mode in ("small", "big")
        self.min_init_samples = int(min_init_samples)
        # 本仿真里 target theta = theta0 - hub_angle（hub 正转时 theta 减小），
        # 而 EKF 模型 dtheta/dt = K0-a+a*sin(...) 是“正转”为正。
        # 因此内部统一用 -point_to_theta 作为滤波角度，输出时再乘回来。
        self.theta_sign = float(theta_sign)
        self.k = None if k is None else np.asarray(k, dtype=float)   # 相机内参
        self.side = color
        self.length = int(length)
        self.min_length = int(min_length)

        self.origin_time = None
        self.reset_gap = 0.5              # 丢靶超过这么久就清空窗口
        self.transpose_time = float(transpose_time)  # 图像/处理链路延迟补偿

        self.window_theta = deque(maxlen=self.length)
        self.window_blade = deque(maxlen=self.length)
        self.window_time = deque(maxlen=self.length)
        self.window_have_theta = deque(maxlen=self.length)

        self.X = None
        self.P = None
        self.ekf_ready = False            # EKF 是否已完成一次完整初始化
        self.first_seen = None            # 第一次检测到待激活靶的相对时间
        self.init_elapsed = 0.0
        self.static_mode = False          # 靶静止（fixed/random_fixed）时的退化模式
        self.now = None
        self.ptime = None
        self.pred_time = None
        self.now_theta = None
        self.ptheta = None
        self.pred_theta = None            # 旋转 + 飞行时间之后的预测角

        self.Z = None
        self.have_z = None
        self.delta_angle = 0.0            # 换靶造成的 72° 整数倍偏移

        self.Detect = db.Detect(team_color=color)
        self.ekf_r = float(ekf_r)
        self.ekf_a0 = None if ekf_a0 is None or float(ekf_a0) <= 0 else float(ekf_a0)
        self.ekf_w0 = None if ekf_w0 is None or float(ekf_w0) <= 0 else float(ekf_w0)
        # [theta, a, w, lambda] 每秒过程噪声；a/w/lambda 是慢变量，不能和 theta 同量级
        if ekf_q is None:
            self.ekf_q = (1e-6, 1e-8, 1e-10, 1e-8)
        elif np.isscalar(ekf_q):
            self.ekf_q = (float(ekf_q),) * 4
        else:
            self.ekf_q = tuple(float(v) for v in ekf_q)
        self.EKF = myEKF.EKFofBuff(R=self.ekf_r, q=self.ekf_q)

    # ------------------------------------------------------------------
    #  取数
    # ------------------------------------------------------------------
    def get_value(self, img, yaw, pitch, stamp=None):
        """采一帧：检测 -> 像素转角度 -> 入窗。

        ``stamp`` 优先使用图像 header.stamp（仿真时间）；没有时退回墙钟。
        ``transpose_time`` 只在没有 stamp 的离线调用中扣除，用于补偿固定链路延迟。
        """
        if stamp is not None:
            # ROS 图像时间戳已经是采集时刻，不能再减去传输延迟，否则会重复补偿
            now = float(stamp)
            extra_delay = 0.0
        else:
            # 没有 header.stamp 的离线调用才用墙钟，并允许固定延迟补偿
            now = time.time()
            extra_delay = self.transpose_time
        if self.origin_time is None:
            self.origin_time = now
        self.now = now - self.origin_time - extra_delay

        blades = self.Detect.detect_process(img)
        self.window_blade.append(blades)

        if self.k is None:                      # 还没收到 camera_info
            self.have_z = -1
            self.Z = 114.0
            return None

        target = None
        for blade in blades:
            if blade.state == 1:
                target = blade
                break

        if target is None:
            self.have_z = -1
            self.Z = 114.0                      # 哨兵：本帧没有观测
            # 丢靶太久就重开窗口，保证 theta / time 一一对应
            if self.window_time and self.now - self.window_time[-1] > self.reset_gap:
                self.window_theta.clear()
                self.window_time.clear()
                self.window_have_theta.clear()
                if not self.ekf_ready:
                    self.first_seen = None
            return None

        point = gw.pixel_to_plane(target.center_x, target.center_y,
                                  self.k, self.side, yaw, pitch)
        if point is None:                       # 射线没打到靶平面
            self.have_z = -1
            self.Z = 114.0
            return None

        theta = self.theta_sign * gw.point_to_theta(self.side, point)
        # EKF 初始化期间如果裁判换了待激活靶（72° 跳变），重新开始完整初始化，
        # 避免把两块靶的轨迹混进同一个初始化窗口。
        if self.window_theta:
            jump = self.delta_theta(theta, self.window_theta[-1])
            if abs(jump) > 0.5 * (2.0 * math.pi / 5.0):
                # 裁判换了待激活靶：LS 直接重开窗口；EKF 未初始化时重新完整初始化。
                if self.mode == 0 or not self.ekf_ready:
                    self.window_theta.clear()
                    self.window_time.clear()
                    self.window_have_theta.clear()
                    if self.mode == 1:
                        self.first_seen = self.now
        if self.first_seen is None:
            self.first_seen = self.now
        self.have_z = 1
        self.Z = theta
        self.now_theta = theta
        self.window_theta.append(theta)
        self.window_time.append(self.now)
        self.window_have_theta.append(1)
        return theta


    def window_span(self):
        """当前角度窗口覆盖的时间长度（s）。"""
        if len(self.window_time) < 2:
            return 0.0
        return float(self.window_time[-1] - self.window_time[0])

    def try_init_ekf(self):
        """首次识别到待激活靶后，收集满 init_seconds 再做一次 EKF 初始化。

        只有在 EKF 模式且尚未初始化时才会执行；返回是否刚刚完成初始化。
        """
        if self.mode != 1 or self.ekf_ready:
            return False
        if self.first_seen is None:
            return False
        if self.now - self.first_seen < self.init_seconds:
            return False
        if len(self.window_theta) < max(5, self.min_init_samples):
            return False
        if not self.init_ekf():
            return False
        self.ekf_ready = True
        self.static_mode = False
        self.init_elapsed = float(self.now - self.first_seen)
        return True

    def recent_span(self, seconds=0.5):
        """最近 seconds 秒内角度的最大变化量（用于判断靶是否静止）。"""
        if len(self.window_time) < 3:
            return 0.0
        t_end = self.window_time[-1]
        vals = [th for (t, th) in zip(self.window_time, self.window_theta)
                if t_end - t <= seconds]
        if len(vals) < 3:
            return 0.0
        base = vals[0]
        unwrapped = [base + (((v - base) + math.pi) % (2.0 * math.pi) - math.pi)
                     for v in vals]
        return float(max(unwrapped) - min(unwrapped))

    def predict(self, delta, is_only: bool = False):
        """按当前模式预测 delta 秒后的角度。

        ``is_only=True`` 时只按 EKF 模型外推，不做状态更新，也不要求窗口非空；
        这是运动预瞄准里计算未来命中时刻使用的接口。
        """
        if is_only:
            if (not self.ekf_ready or self.X is None
                    or self.now is None):
                return None
            return self.EKF.predict_theta(self.X, self.now, self.now + delta)

        if not self.window_theta:
            return None
        if self.mode == 1:
            if not self.ekf_ready:
                return None
            span = self.recent_span(0.5)
            if len(self.window_theta) < 3:
                return float(self.window_theta[-1])
            if self.rotating:
                # 大小机关即使瞬时速度很低也不能当成 fixed 靶冻结 EKF
                self.static_mode = False
                return self.run_ekf(delta)
            if self.static_mode:
                if span > 0.15:
                    # fixed 靶开始运动：重新做一次完整初始化。
                    last_t = self.window_time[-1]
                    last_th = self.window_theta[-1]
                    self.window_theta.clear()
                    self.window_time.clear()
                    self.window_have_theta.clear()
                    self.window_theta.append(last_th)
                    self.window_time.append(last_t)
                    self.ekf_ready = False
                    self.static_mode = False
                    self.first_seen = self.now
                    return None
                return float(self.window_theta[-1])
            if span < 0.05:
                self.static_mode = True
                return float(self.window_theta[-1])
            return self.run_ekf(delta)
        return self.Omega(delta)

    def Omega(self, delta):
        """用窗口里的 (t, theta) 拟合直线，外推 delta 秒后的角度。"""
        n = len(self.window_theta)
        if n == 0:
            return 10.0                         # 哨兵：没有数据
        if n < max(3, self.min_length):
            return float(self.window_theta[-1])
        t = np.asarray(self.window_time, dtype=float)
        th = np.unwrap(np.asarray(self.window_theta, dtype=float))
        A = np.vstack([t - t[0], np.ones(n)]).T
        k, b = np.linalg.lstsq(A, th, rcond=None)[0]
        return float(k * (t[-1] - t[0] + delta) + b)

    # ------------------------------------------------------------------
    #  换靶（5 个靶，间隔 72°）
    # ------------------------------------------------------------------
    def delta_theta(self, theta, ptheta):
        """从 ptheta 到 theta 的最短有符号角差，落在 (-pi, pi]。"""
        return (float(theta) - float(ptheta) + math.pi) % (2.0*math.pi) - math.pi

    def change_delta_angle(self, theta, ptheta):
        """残差超过半个靶距(36°)就认为换了块靶，把 delta_angle 调 72° 的整数倍。"""
        step = 2.0 * math.pi / 5.0
        jump = self.delta_theta(float(theta) - self.delta_angle, float(ptheta))
        if abs(jump) > 0.5 * step:
            self.delta_angle += step * round(jump / step)
        return self.delta_angle

    # ------------------------------------------------------------------
    #  EKF：初始化 + 逐帧运行
    # ------------------------------------------------------------------
    def _fit_covariance(self, ts, zu, a0, w0, lam0, sig_theta):
        """用积分模型 + 数值 Jacobian 估计 [theta0,a,w,lambda] 的协方差。

        这比直接给固定的 0.08/0.05/0.30 标准差更符合本次拟合的数据质量。
        若拟合病态、协方差不可信，则退回一个保守的对角阵。
        """
        try:
            K0 = self.EKF.K0
            t = np.asarray(ts, dtype=float) - float(ts[0])
            theta0 = float(zu[0])

            def model(p):
                th, aa, ww, ll = p
                return (th + (K0 - aa) * t
                        + (aa / ww) * (np.cos(ll) - np.cos(ww * t + ll)))

            p = np.array([theta0, a0, w0, lam0], dtype=float)
            eps = np.array([1e-6, 1e-6, 1e-6, 1e-6], dtype=float)
            J = np.zeros((t.size, 4), dtype=float)
            for j in range(4):
                pp = p.copy()
                pm = p.copy()
                pp[j] += eps[j]
                pm[j] -= eps[j]
                J[:, j] = (model(pp) - model(pm)) / (2.0 * eps[j])

            residual = np.asarray(zu, dtype=float) - model(p)
            dof = max(1, t.size - 4)
            sigma2 = max(float(residual @ residual) / dof, 1e-8)

            JtJ = J.T @ J
            ridge = max(float(np.trace(JtJ)) / 4.0, 1.0) * 1e-9
            cov = sigma2 * np.linalg.pinv(JtJ + ridge * np.eye(4))

            if not np.all(np.isfinite(cov)):
                raise ValueError("non-finite covariance")

            floors = np.array([1e-6, 1e-4, 1e-6, 1e-4], dtype=float)
            caps = np.array([0.5 ** 2, 0.15 ** 2, 0.05 ** 2, 1.0 ** 2], dtype=float)
            for i in range(4):
                cov[i, i] = min(max(float(cov[i, i]), floors[i]), caps[i])
            cov = 0.5 * (cov + cov.T)

            # 保证正定，避免 EKF 数值爆炸
            vals, vecs = np.linalg.eigh(cov)
            vals = np.maximum(vals, 1e-10)
            cov = vecs @ np.diag(vals) @ vecs.T
            return cov
        except Exception:
            return np.diag([max(float(sig_theta) ** 2, 1e-6),
                            0.08 ** 2, 0.05 ** 2, 0.30 ** 2])

    def _clip_ekf_state(self):
        """把 a/w 限制到题设范围，并在裁剪时同步修正 P。

        原来只改 X 不改 P，会让滤波器仍然以为该参数方向很确定。
        这里把被裁剪状态的协方差行/列清零，并重新给一个小的边界方差，
        让后续量测仍然有机会把参数拉回范围内。
        """
        if self.X is None or self.P is None:
            return False
        clipped = False
        for idx, lo, hi, std in ((1, 0.780, 1.045, 0.020),
                                 (2, 1.884, 2.000, 0.005)):
            value = float(self.X[idx])
            bounded = min(max(value, lo), hi)
            if bounded != value:
                var = max(float(self.P[idx, idx]), std * std)
                self.X[idx] = bounded
                self.P[idx, :] = 0.0
                self.P[:, idx] = 0.0
                self.P[idx, idx] = var
                clipped = True
        if clipped:
            self.P = 0.5 * (self.P + self.P.T)
        return clipped

    def init_ekf(self):
        ekf = self.EKF
        K0 = ekf.K0
        ts = np.asarray(self.window_time, dtype=float)
        zs = np.asarray(self.window_theta, dtype=float)
        m = int(min(ts.size, zs.size))
        if m < 5:
            return False
        ts, zs = ts[-m:], zs[-m:]

        # 时间基准：只有 time.time() 的绝对时间戳才需要减 origin_time
        if ts[-1] > 1e6:
            if self.origin_time is None:
                self.origin_time = float(ts[0])
            ts = ts - float(self.origin_time)
        t_end = float(ts[-1])

        # 拼角度：去掉 2*pi 回绕；72°*5 = 360°，一次取模同时处理换靶和回绕
        step = 2.0 * math.pi / 5.0
        d = np.diff(zs)
        d = d - step * np.round(d / step)
        zu = zs[0] + np.concatenate(([0.0], np.cumsum(d)))

        dth = np.diff(zu)
        dts = np.diff(ts)
        sts = ts[:-1] + ts[1:]

        def scan(a_vals, w_vals, lam_grid):
            """固定 a、w 网格，对 λ 向量化求解，返回 (err2, a, w, lam)。"""
            out = (float("inf"), 0.0, 0.0, 0.0)
            for a in a_vals:
                base = dth - (K0 - a) * dts
                for w in w_vals:
                    amp = (2.0 * a / w) * np.sin(w * dts / 2.0)
                    phase = (w * sts / 2.0)[:, None] + lam_grid[None, :]
                    e = base[:, None] - amp[:, None] * np.sin(phase)
                    e2 = np.einsum("ij,ij->j", e, e)
                    j = int(np.argmin(e2))
                    if e2[j] < out[0]:
                        out = (float(e2[j]), float(a), float(w),
                               float(lam_grid[j]))
            return out

        # 粗网格：a、w 用题设区间，λ 覆盖整圈（0 和 2π 等价，去掉端点）
        best = scan(np.linspace(0.78, 1.045, 11),
                    np.linspace(1.884, 2.000, 11),
                    np.linspace(0.0, 2.0 * math.pi, 21, endpoint=False))

        # 两轮局部细化，把网格量化误差压掉（半径每轮缩小 4 倍）
        da, dw, dl = 0.0130, 0.0058, 0.150
        for _ in range(2):
            _, a0, w0, l0 = best
            best = scan(np.linspace(max(0.78, a0 - da), min(1.045, a0 + da), 9),
                        np.linspace(max(1.884, w0 - dw), min(2.000, w0 + dw), 9),
                        np.linspace(l0 - dl, l0 + dl, 9))
            da, dw, dl = da / 4.0, dw / 4.0, dl / 4.0

        e2, a0, w0, lam0 = best
        if self.ekf_a0 is not None:
            a0 = self.ekf_a0
        if self.ekf_w0 is not None:
            w0 = self.ekf_w0
        # 用最后一帧的原始角度作为 EKF 角度初值；zu[-1] 是去 72° 跳变后的
        # 连续角，换靶时可能与当前待激活靶相差一个 72° 的整数倍。
        theta_end = float(zs[-1]) if zs.size else float(zu[-1])
        # 差分残差的方差 ≈ 2σ²（两个噪声样本相减）
        sig_theta = max(math.sqrt(2.0 * e2 / m), 1e-3)

        self.X = np.array([theta_end, a0, w0, lam0], dtype=float)
        # P 不再用固定值，而是由本次积分模型拟合的 Jacobian/残差给出
        self.P = self._fit_covariance(ts, zu, a0, w0, lam0, sig_theta)
        # 如果显式给了已知 a/w，就把对应参数当成“确定量”
        if self.ekf_a0 is not None:
            self.P[1, :] = 0.0
            self.P[:, 1] = 0.0
            self.P[1, 1] = 1e-8
        if self.ekf_w0 is not None:
            self.P[2, :] = 0.0
            self.P[:, 2] = 0.0
            self.P[2, 2] = 1e-8
        self.ptime = t_end
        self.now = t_end
        self.ptheta = ekf.wrap(theta_end)
        self.pred_time = t_end
        self.pred_theta = self.ptheta
        return True

    def run_ekf(self, delta):
        if self.X is None or self.P is None:
            return self.pred_theta
        if self.now is None or self.ptime is None or self.now < self.ptime:
            return self.pred_theta

        ekf = self.EKF

        if self.have_z == 1:
            # ---- 有观测 ----
            step = 2.0 * math.pi / 5.0
            jump = self.delta_theta(float(self.Z), self.ptheta)
            if abs(jump) > 0.5 * step:
                # 裁判切换了待激活靶：把 EKF 的角度重新锚到当前靶，
                # a/w/lambda 仍然描述机关的转动规律，不需要重新初始化。
                self.X[0] = float(self.Z)
                self.ptheta = ekf.wrap(float(self.Z))
                self.delta_angle = 0.0
                self.P[0, 0] = max(float(self.P[0, 0]), 1e-3)
                z_used = ekf.wrap(float(self.Z))
            else:
                self.change_delta_angle(self.Z, self.ptheta)
                z_used = ekf.wrap(float(self.Z) - self.delta_angle)
            self.X, self.P = ekf.update(self.X, self.P, z_used,
                                        self.ptime, self.now)
            # a、w 只能在题设范围内；裁剪时同步修正 P
            self._clip_ekf_state()
            self.ptheta = ekf.wrap(float(self.X[0]))
        else:
            # ---- 无观测：只做时间更新 ----
            self.X, self.P = ekf.prediction(self.X, self.P,
                                            self.ptime, self.now)

        self.ptime = self.now
        self.pred_time = self.now + delta
        self.pred_theta = ekf.predict_theta(self.X, self.now, self.pred_time)
        return self.pred_theta
    
