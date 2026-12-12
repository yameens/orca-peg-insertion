#!/usr/bin/env python3
"""Export a small, shareable MP4 (left camera, 640x360, 15 fps, H.264) for every recorded episode.

    python scripts/export_videos.py data/demos/session_20261211_151845 [more sessions] --out data/videos_mp4
File names: <session>__ep_NNN__<outcome>.mp4 (with an outcome/time overlay).
"""
import argparse
import csv
import os
import subprocess

import cv2


def export(ep_dir, out_path, label, fps=15):
    import pyzed.sl as sl
    z = sl.Camera(); ip = sl.InitParameters()
    ip.set_from_svo_file(os.path.join(ep_dir, 'zed.svo2')); ip.svo_real_time_mode = False
    ip.depth_mode = sl.DEPTH_MODE.NONE
    if z.open(ip) != sl.ERROR_CODE.SUCCESS:
        print('cannot open', ep_dir); return
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '640x360',
                           '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out_path], stdin=subprocess.PIPE)
    m = sl.Mat(); i = 0; step = round(30 / fps)
    while z.grab() == sl.ERROR_CODE.SUCCESS:
        if i % step == 0:
            z.retrieve_image(m, sl.VIEW.LEFT)
            img = cv2.resize(m.get_data()[:, :, :3], (640, 360), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f'{label}  {i / 30:5.1f}s', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            ff.stdin.write(img.tobytes())
        i += 1
    z.close(); ff.stdin.close(); ff.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sessions', nargs='+')
    ap.add_argument('--out', default='data/videos_mp4')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in a.sessions:
        sname = os.path.basename(os.path.normpath(s))
        for r in csv.DictReader(open(os.path.join(s, 'index.csv'))):
            out = os.path.join(a.out, f"{sname}__{r['dir']}__{r['outcome']}.mp4")
            if os.path.exists(out):
                continue
            export(os.path.join(s, r['dir']), out, f"{r['dir']} {r['outcome'].upper()}")
            print(out, f'{os.path.getsize(out) / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    main()
