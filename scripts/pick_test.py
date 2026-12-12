#!/usr/bin/env python3
"""PICK-ONLY test: HOME -> taught pick -> lift to ABOVE -> HOLD there for a few seconds (regulated) -> set the
weight back down at the pick spot -> HOME. Prints every finger's force so the grasp can be tuned without going to
the hole.

    python scripts/pick_test.py            # 1 pick, hold 5 s
    python scripts/pick_test.py --n 3 --hold 8
"""
import argparse
import os
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.grip import GripController  # noqa: E402
from fc.hw import Arm, Hand, Tactile, load_cfg  # noqa: E402
from fc.picking import Picker  # noqa: E402
from fc.waypoints import load_waypoints  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--hold", type=float, default=5.0)
args = ap.parse_args()
cfg = load_cfg(); M = cfg["motion"]
wp = load_waypoints(os.path.join(WS, "data", "waypoints", "latest.yaml"), cfg)
ABOVE, GRASP = wp["above"]["pose"], wp["grasp"]["pose"]
arm = Arm(cfg); arm.enable(); hand = Hand(cfg); tac = Tactile(cfg)
grip = None
try:
    hand.stiff()
    grip = GripController(hand, tac, cfg, wp["hand_pinch"]); grip.apply_current()
    picker = Picker(arm, hand, grip, cfg, wp, stats=None, reach=lambda n, p, speed=None: arm.move(p, speed=speed))
    for i in range(args.n):
        print(f"\n=== pick test {i + 1}/{args.n}")
        hand.go(wp["home"]["hand"]); arm.move_joints(wp["home"]["joints"])
        m = picker.attempt(list(GRASP), "taught", above=ABOVE)
        if not m["ok"]:
            print(f"  PICK FAILED: {m['reason']}")
            continue
        print(f"  holding above the pick spot for {args.hold:.0f} s (regulated):")
        t0, Fmin = time.time(), 99.0
        while time.time() - t0 < args.hold:
            time.sleep(0.5)
            Fmin = min(Fmin, grip.F)
            sa, sb = grip.sides()
            print(f"    t={time.time() - t0:4.1f}s  F={grip.F:4.2f} N  " + "  ".join(f"{k} {v:4.2f}" for k, v in grip.Ff.items())
                  + f"   thumb-side {sa:4.2f} / other side {sb:4.2f}  closure {grip.u:4.1f} deg")
        ok = Fmin >= 0.6 * cfg["grip"]["target_N"]
        print(f"  HOLD {'OK' if ok else 'WEAK / SLIPPING'}: min grip {Fmin:.2f} N during the hold")
        print("  setting it back down at the pick spot")
        picker.release_at(list(GRASP), ABOVE)
    hand.go(wp["home"]["hand"]); arm.move_joints(wp["home"]["joints"])
finally:
    if grip:
        grip.stop()
        try:
            grip.force()
            if grip.F >= 0.5:
                input(f"!! still holding ({grip.F:.1f} N): HOLD THE WEIGHT, then Enter to let go...")
        except Exception:
            pass
    tac.close(); hand.close(); arm.close()
