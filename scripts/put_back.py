#!/usr/bin/env python3
"""Recovery after an interrupted run: if the hand still holds the weight, carry it back to the PICK spot (slowly,
along the taught path), set it down, open thumb+index, go back up to ABOVE, then HOME (arm + hand).

    python scripts/put_back.py
"""
import os
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.hw import Arm, Hand, load_cfg  # noqa: E402
from fc.waypoints import load_waypoints  # noqa: E402

cfg = load_cfg()
M = cfg["motion"]
wp = load_waypoints(os.path.join(WS, "data", "waypoints", "latest.yaml"), cfg)
H = M["approach_height_mm"]
arm = Arm(cfg); arm.enable()
hand = Hand(cfg)
try:
    hand.stiff()                                                 # torque on, no finger motion
    p = arm.pose
    print(f"arm at {[round(v, 1) for v in p[:3]]}: lifting straight up 20 mm")
    arm.move([p[0], p[1], p[2] + 20, *p[3:6]], speed=M["insert_speed"] * 2)
    INS = wp["inserted"]["pose"]
    arm.move([p[0], p[1], max(p[2] + 20, INS[2] + H), *INS[3:6]], speed=M["approach_speed"])
    print("-> taught ABOVE (arm shape), then down to GRASP")
    arm.move_joints(wp["above"]["joints"])
    arm.move(wp["above"]["pose"], speed=M["approach_speed"])
    arm.move(wp["grasp"]["pose"], speed=M["approach_speed"])
    print("-> open thumb + index (weight stays at the pick spot)")
    hand.go(wp["hand_release"]); time.sleep(0.3)
    arm.move(wp["above"]["pose"], speed=M["approach_speed"])
    print("-> HOME")
    hand.go(wp["home"]["hand"])
    arm.move_joints(wp["home"]["joints"])
    print("done: weight at the pick spot, arm + hand at HOME")
finally:
    hand.close(); arm.close()
