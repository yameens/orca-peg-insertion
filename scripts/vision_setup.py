#!/usr/bin/env python3
"""One-time camera setup for ground-truth checks (opens windows on this PC's screen).

  1. Live view: aim the ZED so the PICK spot and the green block's HOLE 1 are both clearly visible
     (camera upright, fixed in place). Press SPACE when happy.
  2. Draw a box around the weight at its PICK spot, press ENTER. Draw a box around HOLE 1, press ENTER.
     (Boxes a bit larger than the weight/hole are fine.)
  3. Reference A: weight AT THE PICK SPOT, arm at HOME (out of the boxes). Press SPACE.
  4. Reference B: weight IN HOLE 1 (fully), pick spot empty, arm at HOME. Press SPACE.
  5. Live test: move the weight around and watch both boxes. Press q to finish.

    python scripts/vision_setup.py            # full setup
    python scripts/vision_setup.py --test     # only the live test with the saved setup
"""
import argparse
import os
import sys

import cv2
import yaml

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.hw import load_cfg  # noqa: E402
from fc.vision import REFS, VCFG, Verifier, Zed, crop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--test", action="store_true")
args = ap.parse_args()
cfg = load_cfg()
zed = Zed(cfg["camera"]["zed_serial"])
WIN = "ZED (SPACE = capture, q = quit)"
SCALE = 0.5


def show_until_space(msg):
    print(f"\n>>> {msg}\n    (CLICK the camera window first, then SPACE/ENTER; q = quit)")
    while True:
        img = zed.grab()
        v = cv2.resize(img, None, fx=SCALE, fy=SCALE)
        cv2.putText(v, msg, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(WIN, v)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord(" "), 13, 10):                       # SPACE or ENTER
            return img
        if k == ord("q"):
            raise SystemExit("aborted")


try:
    if not args.test:
        img = show_until_space("Aim: PICK spot + HOLE 1 visible, camera upright. SPACE")
        rois = {}
        for name in ("pick", "hole"):
            small = cv2.resize(img, None, fx=SCALE, fy=SCALE)
            print(f"\n>>> Draw a box around {name.upper()} with the mouse, then press ENTER (c = redo)")
            r = cv2.selectROI(f"Draw box: {name.upper()} then ENTER", small, showCrosshair=False)
            cv2.destroyWindow(f"Draw box: {name.upper()} then ENTER")
            if r[2] == 0 or r[3] == 0:
                raise SystemExit(f"no box drawn for {name}")
            rois[name] = [int(v / SCALE) for v in r]
        a = show_until_space("REF A: weight AT PICK spot, arm at HOME. SPACE")
        b = show_until_space("REF B: weight IN HOLE 1, pick spot empty, arm at HOME. SPACE")
        os.makedirs(REFS, exist_ok=True)
        cv2.imwrite(str(REFS / "pick_full.png"), crop(a, rois["pick"]))
        cv2.imwrite(str(REFS / "hole_empty.png"), crop(a, rois["hole"]))
        cv2.imwrite(str(REFS / "pick_empty.png"), crop(b, rois["pick"]))
        cv2.imwrite(str(REFS / "hole_full.png"), crop(b, rois["hole"]))
        cv2.imwrite(str(REFS / "scene_A.png"), a)
        cv2.imwrite(str(REFS / "scene_B.png"), b)
        with open(VCFG, "w") as f:
            yaml.safe_dump({"rois": rois, "min_confidence": 0.15, "zed_serial": cfg["camera"]["zed_serial"]}, f)
        print(f"saved {VCFG} and references in {REFS}")

    ver = Verifier(zed)
    print("\n>>> live test: move the weight between the pick spot and hole 1. CLICK the window, then q = quit")
    while True:
        img = zed.grab()
        res = {r: ver.classify(r, img) for r in ver.cfg["rois"]}
        v = img.copy()
        for r, x in res.items():
            X, Y, W, H = ver.cfg["rois"][r]
            col = (0, 200, 0) if x["state"] == "full" else (0, 0, 255)
            if not x["certain"]:
                col = (0, 200, 255)
            cv2.rectangle(v, (X, Y), (X + W, Y + H), col, 4)
            cv2.putText(v, f"{r}: {x['state']} {x['confidence']:.2f}", (X, max(30, Y - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
        cv2.imshow(WIN, cv2.resize(v, None, fx=SCALE, fy=SCALE))
        if (cv2.waitKey(50) & 0xFF) in (ord("q"), 27):          # q or ESC
            break
finally:
    cv2.destroyAllWindows()
    zed.close()
