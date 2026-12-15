#!/usr/bin/env python3
"""Standalone OpenCV camera preview (no ROS).

Usage:
    /usr/bin/python3 open_camera.py
    /usr/bin/python3 open_camera.py --device 1
    /usr/bin/python3 open_camera.py --device /dev/video0
    /usr/bin/python3 open_camera.py --device /path/to/video.mp4

Press q or Esc in the OpenCV window to quit.
"""

from __future__ import annotations

import argparse
import sys

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="OpenCV camera preview")
    parser.add_argument("--device", default="2",
                        help="camera index, /dev/videoN, video file or RTSP URL")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--mirror", action="store_true",
                        help="flip image horizontally")
    parser.add_argument("--window-name", default="OpenCV Camera")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = int(args.device) if str(args.device).isdigit() else args.device

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera/video source: {args.device!r}",
              file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))
    cap.set(cv2.CAP_PROP_FPS, float(args.fps))

    print(f"camera opened: source={args.device!r}, "
          f"size={int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print("press q or Esc in the window to quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("ERROR: failed to read frame", file=sys.stderr)
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            cv2.imshow(args.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
