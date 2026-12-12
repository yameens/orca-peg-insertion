#!/usr/bin/env python3
"""Precisely adjust a taught waypoint (no freedrive), or record HOME.

    python scripts/nudge.py home       # FREEDRIVE: guide arm + shape fingers by hand, Enter = save as HOME
    python scripts/nudge.py grasp      # go (slowly) to grasp, then nudge it
    python scripts/nudge.py inserted   # go (slowly) to inserted, then nudge it
    python scripts/nudge.py wrist      # arm goes to the PICK pose; adjust ONLY the ORCA wrist: w +2 / w -3, save

Commands at the prompt (mm / deg, base frame):
    z -1        move down 1 mm          x 0.5 / y -0.3      move in x / y
    yaw 2       rotate tool yaw +2 deg  (also roll, pitch)
    open        open the hand          close              pinch pre-shape (no force control)
    where       print the pose
    save        store the current pose into the waypoint file
    up          lift 45 mm (approach height) and quit
    q           quit without saving
Moves go to the target via the approach point above it (straight down at approach speed).
Each nudge is capped at 5 mm / 5 deg.
"""
import argparse
import datetime as dt
import os
import sys

import yaml

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.hw import Arm, Hand, load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("target", choices=["home", "grasp", "inserted", "wrist"])
ap.add_argument("--waypoints", default=os.path.join(WS, "data", "waypoints", "latest.yaml"))
args = ap.parse_args()
cfg = load_cfg()
M = cfg["motion"]
from fc.waypoints import load_waypoints  # noqa: E402
wp = load_waypoints(args.waypoints, cfg)


def save():
    wp.setdefault("meta", {})["nudged"] = dt.datetime.now().isoformat(timespec="seconds")
    with open(args.waypoints, "w") as f:
        yaml.safe_dump(wp, f, sort_keys=False)
    with open(args.waypoints.replace(".yaml", dt.datetime.now().strftime("_%Y%m%d_%H%M%S.yaml")), "w") as f:
        yaml.safe_dump(wp, f, sort_keys=False)


arm = Arm(cfg)
arm.enable()
hand = None
try:
    if args.target == "home":
        hand = Hand(cfg)
        hand.limp()
        input("\nHOME: the arm switches to FREEDRIVE and the fingers go LIMP. Keep a hand on the arm. Enter...")
        arm.freedrive(True)
        try:
            print("Guide the arm to the START pose (clear of the block/weight, e.g. above the pick area) and shape "
                  "the fingers into the START hand pose.")
            r = input("  [Enter] = save arm + fingers as HOME   o = save arm, use the taught OPEN hand   "
                      "q = quit: ").strip().lower()
            if r == "q":
                sys.exit("nothing saved")
            joints, pose = arm.joints[:7], arm.pose
            hand_home = dict(wp["hand_open"]) if r == "o" else hand.get()
        finally:
            arm.freedrive(False)
        wp["home"] = {"joints": joints, "pose": pose, "hand": hand_home}
        save()
        print(f"HOME saved (freedrive OFF, arm holds here).\n  arm joints {[round(j, 2) for j in joints]}\n"
              f"  pose       {[round(p, 1) for p in pose]}\n"
              f"  hand       {'taught OPEN' if r == 'o' else 'shaped by hand'}")
        sys.exit(0)

    hand = Hand(cfg)
    hand.stiff()
    hand.go(wp["hand_open"])
    if args.target == "wrist":
        lo, hi = -65.0, 35.0                                     # ORCA wrist joint range (config joint_roms)
        w0 = float(wp["hand_open"]["wrist"])
        if "home" in wp:
            arm.move_joints(wp["home"]["joints"])
        g = list(wp["grasp"]["pose"])
        arm.move([g[0], g[1], g[2] + M["approach_height_mm"], *g[3:6]])
        input("About to lower the arm to the PICK pose (weight there?) so you can see the wrist around it. Enter...")
        arm.move(g, speed=M["approach_speed"])
        w = w0
        print(f"wrist now {w:.1f} deg (range {lo}..{hi}). Commands: w +2 | w -3 | close | open | save | q")
        while True:
            cmd = input("[wrist] > ").strip().lower().split()
            if not cmd:
                continue
            if cmd[0] == "w" and len(cmd) == 2:
                w = max(lo, min(hi, w + max(-10.0, min(10.0, float(cmd[1])))))
                pose = dict(wp["hand_open"]); pose["wrist"] = w
                hand.go(pose, steps=30)
                print(f"   wrist {w:.1f} deg (change {w - w0:+.1f})")
            elif cmd[0] == "close":
                pose = dict(wp["hand_pinch"]); pose["wrist"] = w
                hand.go(pose)
            elif cmd[0] == "open":
                pose = dict(wp["hand_open"]); pose["wrist"] = w
                hand.go(pose)
            elif cmd[0] == "save":
                raw = yaml.safe_load(open(args.waypoints))      # write only the wrist values
                for k in ("hand_open", "hand_pinch"):
                    raw[k]["wrist"] = w
                if (raw.get("home") or {}).get("hand"):
                    raw["home"]["hand"]["wrist"] = w
                wp.clear(); wp.update(raw)
                save()
                print(f"   saved wrist = {w:.1f} deg for OPEN, PINCH and HOME hand")
            elif cmd[0] == "q":
                hand.go(wp["hand_open"])
                arm.move([g[0], g[1], g[2] + M["approach_height_mm"], *g[3:6]], speed=M["approach_speed"])
                break
            else:
                print("   ? w +2 | w -3 | close | open | save | q")
        sys.exit(0)
    tgt = list(wp[args.target]["pose"])
    above = [tgt[0], tgt[1], tgt[2] + M["approach_height_mm"], *tgt[3:6]]
    if "home" in wp:
        print("going HOME (joint space) ...")
        arm.move_joints(wp["home"]["joints"])
    print(f"going above {args.target} ...")
    arm.move(above)
    input(f"About to descend to {args.target} at {M['approach_speed']} mm/s. Area clear? Enter...")
    arm.move(tgt, speed=M["approach_speed"])
    print(f"at {args.target}: pose error {arm.pose_error(tgt):.2f} mm. Commands: z -1 | x 0.5 | yaw 2 | "
          "open | close | where | save | up | q")
    cur = list(tgt)
    axes = {"x": 0, "y": 1, "z": 2, "roll": 3, "pitch": 4, "yaw": 5}
    while True:
        cmd = input(f"[{args.target}] > ").strip().lower().split()
        if not cmd:
            continue
        if cmd[0] in axes and len(cmd) == 2:
            d = max(-5.0, min(5.0, float(cmd[1])))
            cur[axes[cmd[0]]] += d
            arm.move(cur, speed=M["insert_speed"])
            print(f"   pose {[round(v, 2) for v in arm.pose]}  (total change vs taught: "
                  f"{[round(c - t, 2) for c, t in zip(cur, tgt)]})")
        elif cmd[0] == "open":
            hand.go(wp["hand_open"])
        elif cmd[0] == "close":
            hand.go(wp["hand_pinch"])
        elif cmd[0] == "where":
            print(f"   pose {[round(v, 2) for v in arm.pose]}  joints {[round(v, 2) for v in arm.joints[:7]]}")
        elif cmd[0] == "save":
            wp[args.target] = {"pose": arm.pose, "joints": arm.joints[:7]}
            save()
            print(f"   saved {args.target} (change vs before: {[round(c - t, 2) for c, t in zip(cur, tgt)]})")
        elif cmd[0] == "up":
            hand.go(wp["hand_open"])
            p = arm.pose
            arm.move([p[0], p[1], p[2] + M["approach_height_mm"], *p[3:6]], speed=M["approach_speed"])
            break
        elif cmd[0] == "q":
            break
        else:
            print("   ? commands: z -1 | x 0.5 | y -0.3 | yaw 2 | open | close | where | save | up | q")
finally:
    if hand:
        hand.close()
    arm.close()
