#!/usr/bin/env python3
"""Plot a CSV produced by ``AngleRecorder``.

Examples:
    python3 -m robomini_vision.plot_angles /tmp/rune_angles.csv
    python3 -m robomini_vision.plot_angles /tmp/rune_angles.csv --show
    python3 -m robomini_vision.plot_angles /tmp/rune_angles.csv --save /tmp/plot.png
"""
"""这个是用AI写的绘图函数"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def _f(row, key):
    try:
        v = row.get(key, "")
        return float(v) if v not in ("", None) else math.nan
    except ValueError:
        return math.nan


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--save", default="")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--title", default="rune angle diagnostics")
    args = parser.parse_args(argv)

    rows = load_rows(args.csv_path)
    if not rows:
        raise SystemExit("CSV is empty")

    # 只在需要窗口时才选交互后端，服务器上直接 --save
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = _f(rows[0], "wall_time")
    if math.isnan(t0):
        t0 = 0.0
    t = []
    series = {k: [] for k in
              ("gt_theta", "obs_theta", "pred_now", "pred_theta",
               "err_obs", "err_pred_now", "err_pred_theta")}
    for i, row in enumerate(rows):
        ti = _f(row, "wall_time")
        t.append((ti - t0) if not math.isnan(ti) else i * 0.016)
        for key in series:
            series[key].append(_f(row, key))

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 7))
    ax1.plot(t, series["gt_theta"], label="gt_theta", color="black", linewidth=1.6)
    ax1.plot(t, series["obs_theta"], label="obs_theta (camera)", alpha=0.8)
    ax1.plot(t, series["pred_now"], label="pred_now (model)", alpha=0.8)
    ax1.plot(t, series["pred_theta"], label="pred_theta (output)", alpha=0.8)
    ax1.set_ylabel("theta [rad]")
    ax1.set_title(args.title)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    ax2.plot(t, series["err_obs"], label="obs - gt")
    ax2.plot(t, series["err_pred_now"], label="pred_now - gt")
    ax2.plot(t, series["err_pred_theta"], label="pred_theta - gt")
    ax2.set_xlabel("time since start [s]")
    ax2.set_ylabel("wrapped error [rad]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")
    fig.tight_layout()

    save_path = args.save or str(Path(args.csv_path).with_suffix(".png"))
    if save_path:
        fig.savefig(save_path, dpi=140)
        print(f"saved plot: {save_path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
