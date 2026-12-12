#!/usr/bin/env python3
"""Hand-only closed-loop grip test (the arm does not move).

Closes thumb + index until the fingertip sensors read grip.target_N, then REGULATES the force for a few
seconds (pull, push, twist the weight to disturb it) and reports how steady it stayed.

    python scripts/grip_test.py                    # target from config (grip.target_N)
    python scripts/grip_test.py --target 3 --seconds 15
    python scripts/grip_test.py --current 600      # try a higher current limit on the grip motors
"""
import argparse
import os
import sys
import time

import yaml

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.grip import GripController  # noqa: E402
from fc.hw import Hand, Tactile, load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float)
ap.add_argument("--current", type=float)
ap.add_argument("--seconds", type=float, default=10.0)
args = ap.parse_args()
cfg = load_cfg()
if args.target is not None:
    cfg["grip"]["target_N"] = args.target
if args.current is not None:
    cfg["grip"]["current_mA"] = args.current
from fc.waypoints import load_waypoints  # noqa: E402
wp = load_waypoints(os.path.join(WS, "data", "waypoints", "latest.yaml"), cfg)
g = cfg["grip"]
print(f"target {g['target_N']} N, grip joints {g['joints']}, grip current {g['current_mA']} mA, "
      f"max closure {g['u_max_deg']} deg")

hand, tac = Hand(cfg), Tactile(cfg)
grip = None
try:
    hand.stiff()
    grip = GripController(hand, tac, cfg, wp["hand_pinch"])
    grip.apply_current()
    hand.go(wp["hand_open"])
    time.sleep(0.5)
    grip.zero()
    input("\nHand is OPEN (tactile zeroed). Hold the weight's body (near the top) between thumb and index, "
          "WITHOUT touching the pads yet, then press Enter...")
    F = grip.close()
    reached = F >= g["target_N"] - g["deadband_N"]
    lo, hi = g["closure_range_deg"]
    print(f"closed: F={F:.2f} N at closure u={grip.u:.1f} deg  "
          + ("(target reached)" if reached else f"(TARGET NOT REACHED, u at limit {g['u_max_deg']}?)")
          + ("" if grip.closure_ok() else f"  closure outside expected [{lo}, {hi}] deg"))
    print("Regulating. Let go of the weight, then pull, push or twist it to disturb the grip:")
    grip.regulate()
    t_end = time.time() + args.seconds
    while time.time() < t_end and grip.mode == "regulate":
        print(f"  F={grip.F:5.2f} N (target {g['target_N']:.1f})   closure u={grip.u:5.1f} deg   "
              f"finger deflection={grip.deflection():4.1f} deg   ", end="\r")
        time.sleep(0.1)
    grip.hold()
    st = grip.stats("regulate")
    print(f"\nregulated force: {st}")
    temps = hand.h.get_motor_temp(as_dict=True)
    print(f"grip motor temps (C): { {m: temps[m] for m in grip._grip_motors} }")
    if st:
        steady = st["in_band_pct"] >= 80 and abs(st["median_N"] - g["target_N"]) <= g["consistency_band_N"]
        print(f"{'CONSISTENT' if steady else 'INCONSISTENT'} GRIP: {st['in_band_pct']}% of samples within "
              f"{g['target_N']} +/- {g['consistency_band_N']} N (deliberate pulls/twists count against this)")
    input("\nHold the weight, then press Enter to OPEN the hand...")
    grip.stop()
    hand.go(wp["hand_open"])
finally:
    if grip:
        grip.stop()
    tac.close(); hand.close()
