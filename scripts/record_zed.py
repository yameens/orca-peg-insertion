#!/usr/bin/env python3
"""Record the ZED (left camera) to an MP4 until stopped (Ctrl-C or kill); then also writes a sped-up timelapse.

    python scripts/record_zed.py                 # 10 fps, HD720, timelapse 20x
    python scripts/record_zed.py --fps 5 --speed 30

Output: data/videos/zed_<time>.mp4 (real time) and zed_<time>_timelapse.mp4. While this runs, nothing else can
use the ZED (run_trials --zed, vision_setup).
"""
import argparse
import datetime as dt
import os
import signal
import subprocess
import sys
import time

import cv2

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.hw import load_cfg  # noqa: E402
from fc.vision import Zed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fps", type=float, default=10.0)
ap.add_argument("--speed", type=float, default=20.0, help="timelapse speed-up factor")
ap.add_argument("--resolution", default="HD720")
args = ap.parse_args()

out_dir = os.path.join(WS, "data", "videos")
os.makedirs(out_dir, exist_ok=True)
stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
path = os.path.join(out_dir, f"zed_{stamp}.mp4")

stop = False


def _stop(*_):
    global stop
    stop = True


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)

zed = Zed(load_cfg()["camera"]["zed_serial"], resolution=args.resolution)
img = zed.grab()
h, w = img.shape[:2]
vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
print(f"RECORDING {w}x{h} @ {args.fps} fps -> {path}   (stop: Ctrl-C / kill)", flush=True)
n, t0, dtf = 0, time.time(), 1.0 / args.fps
try:
    while not stop:
        t = time.time()
        frame = zed.grab()
        cv2.putText(frame, dt.datetime.now().strftime("%H:%M:%S"), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(frame)
        n += 1
        if n % int(args.fps * 60) == 0:
            print(f"  {n} frames, {(time.time() - t0) / 60:.1f} min", flush=True)
        time.sleep(max(0.0, dtf - (time.time() - t)))
finally:
    vw.release()
    zed.close()
    print(f"saved {n} frames ({(time.time() - t0) / 60:.1f} min) -> {path}", flush=True)
    tl = path.replace(".mp4", "_timelapse.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", f"setpts=PTS/{args.speed}",
                        "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", tl])
    print(f"timelapse {args.speed:g}x -> {tl}" if r.returncode == 0 else "timelapse: ffmpeg failed", flush=True)
