#!/usr/bin/env python3
"""Export recorded demos (demo_recorder.py) from ZED SVO to the frame_*.npz stereo frames that the Handcontrol
robot pipeline (robot_demos/scripts/offline_robot_demo.py) reads: {'L': HxWx3 RGB, 'R': ..., 't': monotonic}.

    python scripts/export_demos.py data/demos/session_X                 # all SUCCESS episodes, 10 fps
    python scripts/export_demos.py data/demos/session_X --fps 30 --all   # every kept episode, full rate
    python scripts/export_demos.py data/demos/session_X/ep_004            # one episode

Disk: an HD720 stereo frame is ~5.5 MB uncompressed, so 60 s @ 10 fps = ~3.3 GB per episode. Export, process,
then delete frames with --clean if space runs short (the .svo2 stays the source of truth).
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np


def episodes(path, include_all):
    if os.path.exists(os.path.join(path, 'meta.json')):
        return [path]
    out = []
    for d in sorted(glob.glob(os.path.join(path, 'ep_*'))):
        try:
            m = json.load(open(os.path.join(d, 'meta.json')))
        except Exception:               # noqa: BLE001
            continue
        if include_all or m.get('outcome') == 'success':
            out.append(d)
    return out


def export(ep, fps, clean):
    import pyzed.sl as sl
    old = glob.glob(os.path.join(ep, 'frame_*.npz'))
    if clean:
        for f in old:
            os.remove(f)
        print(f'{ep}: removed {len(old)} frames'); return
    if old:
        print(f'{ep}: already has {len(old)} frames, skipping (use --clean first to redo)'); return
    ts = np.load(os.path.join(ep, 'zed_frames.npz'))['t']
    z = sl.Camera()
    ip = sl.InitParameters()
    ip.set_from_svo_file(os.path.join(ep, 'zed.svo2'))
    ip.svo_real_time_mode = False
    ip.depth_mode = sl.DEPTH_MODE.NONE
    if z.open(ip) != sl.ERROR_CODE.SUCCESS:
        print(f'{ep}: cannot open SVO'); return
    n_svo = z.get_svo_number_of_frames()
    if abs(n_svo - len(ts)) > 2:
        print(f'{ep}: WARNING svo has {n_svo} frames, timestamp log {len(ts)}; matching by index')
    L, R = sl.Mat(), sl.Mat()
    step = max(1, round(30 / fps))
    n_out = 0
    for i in range(min(n_svo, len(ts))):
        if z.grab() != sl.ERROR_CODE.SUCCESS:
            break
        if i % step:
            continue
        z.retrieve_image(L, sl.VIEW.LEFT); z.retrieve_image(R, sl.VIEW.RIGHT)
        np.savez(os.path.join(ep, f'frame_{n_out:05d}.npz'),
                 L=np.ascontiguousarray(L.get_data()[..., 2::-1]), R=np.ascontiguousarray(R.get_data()[..., 2::-1]),
                 t=float(ts[i]))
        n_out += 1
    z.close()
    print(f'{ep}: {n_out} frames @ {30 / step:.0f} fps')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--all', action='store_true', help='also failed episodes')
    ap.add_argument('--clean', action='store_true', help='delete exported frame_*.npz instead')
    a = ap.parse_args()
    eps = episodes(os.path.abspath(a.path), a.all)
    if not a.clean:
        need = sum(json.load(open(os.path.join(e, 'meta.json')))['duration_s'] for e in eps) * a.fps * 5.6e6
        free = shutil.disk_usage(a.path).free
        print(f'{len(eps)} episodes, ~{need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free')
        if need > free * 0.9:
            raise SystemExit('Not enough disk: lower --fps or export fewer episodes at a time.')
    for e in eps:
        export(e, a.fps, a.clean)


if __name__ == '__main__':
    main()
