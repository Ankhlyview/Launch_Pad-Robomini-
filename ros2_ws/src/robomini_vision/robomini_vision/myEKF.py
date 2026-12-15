import math

import numpy as np

K0 = 2.09


class EKFofBuff:
    def __init__(self, R=1e-4, q=1e-8):
        self.H = np.array([1.0, 0.0, 0.0, 0.0])   # 一维量测，用一维向量即可
        self.R = float(R)                         # 测角噪声方差
        # q 可以是标量（四个状态相同），也可以是 [theta, a, w, lambda] 的
        # 每秒过程噪声方差。a/w/lambda 是慢变量，应比 theta 小。
        if np.isscalar(q):
            q_diag = [float(q)] * 4
        else:
            q_diag = [float(v) for v in q]
            if len(q_diag) != 4:
                raise ValueError("q must be a scalar or a 4-vector")
        self.Q = np.diag(q_diag)
        self.K0 = K0
        self.I = np.eye(4)
        # 兼容旧字段
        self.state = None
        self.P = None
        self.now = -1.0

    @staticmethod
    def wrap(u):
        """把角度折到 (-pi, pi]。"""
        return (u + math.pi) % (2.0 * math.pi) - math.pi

    def f(self, X, pt, t):
        """通过给定函数用来计算角度"""
        theta, a, w, lam = np.asarray(X, dtype=float)
        dt = t - pt
        if abs(w) < 1e-9:                      # w -> 0 的极限，防止除零
            return np.array([theta + (self.K0 - a) * dt + a * math.sin(lam) * dt,
                             a, w, lam])
        return np.array([
            theta + (self.K0 - a) * dt
            + a * (math.cos(w * pt + lam) - math.cos(w * t + lam)) / w,
            a, w, lam,
        ])

    def jacobian(self, X, pt, t):
        """F = d x(t) / d x(pt)。"""
        theta, a, w, lam = np.asarray(X, dtype=float)
        dt = t - pt
        if abs(w) < 1e-9:
            s, c = math.sin(lam), math.cos(lam)
            d12 = -dt + s * dt
            d13 = 0.5 * a * dt * dt * c
            d14 = a * dt * c
        else:
            phi_p = w * pt + lam
            phi_t = w * t + lam
            c_p, c_t = math.cos(phi_p), math.cos(phi_t)
            s_p, s_t = math.sin(phi_p), math.sin(phi_t)
            d12 = -dt + (c_p - c_t) / w
            d13 = a * ((t * s_t - pt * s_p) / w - (c_p - c_t) / (w * w))
            d14 = a * (s_t - s_p) / w
        return np.array([[1.0, d12, d13, d14],
                         [0.0, 1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [0.0, 0.0, dt, 1.0]])

    def prediction(self, X, P, pt, t):
        """只做时间更新"""
        X = self.f(X, pt, t)
        F = self.jacobian(X, pt, t)
        P = F @ np.asarray(P, dtype=float) @ F.T + self.Q * (t - pt)
        return X, 0.5 * (P + P.T)

    def update(self, X, P, z, pt, t):
        """时间更新 + 量测更新"""
        X, P = self.prediction(X, P, pt, t)
        y = self.wrap(float(z) - float(self.H @ X))
        S = float(self.H @ P @ self.H.T) + self.R
        K = (P @ self.H.T) / S
        X = X + K.ravel() * y
        A = self.I - np.outer(K, self.H)
        P = A @ P @ A.T + self.R * np.outer(K, K)
        return X, 0.5 * (P + P.T)

    def predict(self, X, t, pret):
        return tuple(float(v) for v in self.f(X, t, pret))

    def predict_theta(self, X, t, pret):
        return float(self.f(X, t, pret)[0])


    def state_init(self, X, t, P=None):
        self.state = np.asarray(X, dtype=float)
        self.P = (np.diag([1e-4, 1e-2, 2.5e-3, 1e-2]) if P is None
                  else np.asarray(P, dtype=float))
        self.now = t
        return self.state, self.P
