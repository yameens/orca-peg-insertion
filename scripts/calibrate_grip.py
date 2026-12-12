#!/usr/bin/env python3
"""TEACHING step: learn what a successful pick of the weight feels like (+ the force it needs).

For each grip force target (lowest first), pick the weight REPS times from the taught GRASP pose:
  close to the target -> lift check -> carry to HOME -> CAMERA checks the pick spot is empty -> put it back.
The lowest target where every rep succeeds is kept, and those reps become the grasp PROFILE
(force, thumb/index force, finger closure, weight pull on lift, finger joint positions), saved into
data/waypoints/latest.yaml as `grip_profile`. run_trials.py compares every pick against it.

    python scripts/calibrate_grip.py                         # targets 1.5,2.0,2.5,3.0 N, 3 reps each
    python scripts/calibrate_grip.py --targets 2,2.5 --reps 4
    python scripts/calibrate_grip.py --no-camera
"""
import argparse
import datetime as dt
import os
import sys
import time

import numpy as np
import yaml

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.grip import GripController  # noqa: E402
from fc.hw import Arm, Hand, Tactile, load_cfg  # noqa: E402
from fc.picking import Picker  # noqa: E402
from fc.waypoints import load_waypoints  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--targets", default="1.5,2.0,2.5,3.0")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--no-camera", action="store_true")
args = ap.parse_args()
cfg = load_cfg()
WPF = os.path.join(WS, "data", "waypoints", "latest.yaml")
wp = load_waypoints(WPF, cfg)
for k in ("home", "grasp", "hand_open", "hand_pinch"):
    if k not in wp:
        sys.exit(f"missing '{k}' in waypoints: teach it first")
GRASP = list(wp["grasp"]["pose"]); GRASP[2] += cfg["adjust"]["grasp_dz_mm"]
targets = [float(t) for t in args.targets.split(",")]

arm = Arm(cfg); arm.enable()
hand = Hand(cfg); tac = Tactile(cfg)
zed = vis = None
outdir = os.path.join(WS, "data", "grip_calibration", dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(outdir, exist_ok=True)
if not args.no_camera:
    from fc.vision import VCFG, Verifier, Zed
    if VCFG.exists():
        zed = Zed(cfg["camera"]["zed_serial"]); vis = Verifier(zed, outdir)
    else:
        print("NOTE: no camera setup (scripts/vision_setup.py) -> pressure-only calibration")

grip = None
log = []
try:
    hand.stiff()
    grip = GripController(hand, tac, cfg, wp["hand_pinch"])
    grip.apply_current()
    picker = Picker(arm, hand, grip, cfg, wp)
    input(f"\nGrip calibration: targets {targets} N x {args.reps} reps. Weight at the PICK spot, area clear. Enter...")
    chosen, good = None, []
    for t in targets:
        print(f"\n=== target {t} N")
        picker.profile = {"target_N": t}                         # attempt() uses this as the force target
        reps = []
        for r in range(args.reps):
            grip.stop(); hand.go(wp["hand_open"]); arm.move_joints(wp["home"]["joints"])
            if vis:
                v = vis.classify("pick", tag=f"t{t}_r{r}_before")
                if v["certain"] and v["state"] == "empty":
                    input("  CAMERA: weight not at the pick spot. Put it there, Enter...")
            print(f"  rep {r + 1}/{args.reps}")
            m = picker.attempt(GRASP, "taught")
            cam = None
            if m["ok"]:
                arm.move_joints(wp["home"]["joints"])            # carry it away so the camera sees the spot
                if vis:
                    v = vis.classify("pick", tag=f"t{t}_r{r}_lifted")
                    cam = (v["state"] == "empty") if v["certain"] else None
                    print(f"  CAMERA: pick spot {'EMPTY -> really picked up' if cam else ('STILL FULL -> NOT picked up' if cam is False else 'unsure')}")
                m["carry_F_N"] = round(grip.F, 3)
                arm.move(picker.up(GRASP))
                picker.release_at(GRASP)                         # put it back for the next rep
            success = m["ok"] and cam is not False
            m.update(rep=r, camera_picked=cam, success=success)
            reps.append(m); log.append(m)
            print(f"  -> {'SUCCESS' if success else 'FAIL: ' + m['reason'] if not m['ok'] else 'FAIL: camera says not picked up'}")
            if not success:
                break                                            # this force is not reliable; try the next one
        if len(reps) == args.reps and all(x["success"] for x in reps):
            chosen, good = t, reps
            break
    arm.move_joints(wp["home"]["joints"])

    if chosen is None:
        print("\nNo target picked up reliably. Check the GRASP pose (scripts/nudge.py grasp) and the grip "
              "(scripts/grip_test.py), or try higher --targets.")
    else:
        def ms(key):
            a = np.array([g[key] for g in good], dtype=float)
            return {"mean": round(float(a.mean()), 3), "std": round(float(a.std()), 3)}
        hand_keys = good[0]["hand"].keys()
        profile = {
            "target_N": chosen, "F_N": ms("F_N"), "thumb_N": ms("thumb_N"), "index_N": ms("index_N"),
            "closure_deg": ms("closure_deg"), "lift_dv_N": ms("lift_dv_N"), "carry_F_N": ms("carry_F_N"),
            "hand_closed_deg": {k: round(float(np.mean([g["hand"][k] for g in good if g["hand"][k] is not None])), 2)
                                for k in hand_keys if good[0]["hand"][k] is not None},
            "reps": len(good), "camera_confirmed": sum(bool(g["camera_picked"]) for g in good),
            "calibrated": dt.datetime.now().isoformat(timespec="seconds"), "log_dir": outdir,
        }
        raw = yaml.safe_load(open(WPF))
        raw["grip_profile"] = profile
        with open(WPF, "w") as f:
            yaml.safe_dump(raw, f, sort_keys=False)
        print(f"\nGRIP PROFILE saved (target {chosen} N): closure {profile['closure_deg']}, "
              f"weight pull {profile['lift_dv_N']}, F {profile['F_N']}, camera-confirmed "
              f"{profile['camera_confirmed']}/{profile['reps']}")
finally:
    with open(os.path.join(outdir, "log.yaml"), "w") as f:
        yaml.safe_dump(log, f, sort_keys=False)
    if grip:
        grip.stop()
    if zed:
        zed.close()
    tac.close(); hand.close(); arm.close()
