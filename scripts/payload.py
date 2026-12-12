#!/usr/bin/env python3
"""xArm TCP payload (what's mounted on the flange: the ORCA hand). A wrong payload makes freedrive drift or
fail with error 37 ("abnormal movement in manual mode").

    python scripts/payload.py                       # show the current setting
    (--identify is DISABLED: the controller's identification motion is fast and autonomous; the user E-stopped it)
    python scripts/payload.py --set 1.3 0 0 60      # mass kg, center of gravity x y z (mm, flange frame)
"""
import argparse
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.hw import Arm, load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--identify", action="store_true")
ap.add_argument("--set", nargs=4, type=float, metavar=("KG", "CX", "CY", "CZ"))
ap.add_argument("--estimate", type=float, default=1.2, help="rough mass guess (kg) for --identify")
args = ap.parse_args()
arm = Arm(load_cfg())
a = arm.api
try:
    print(f"current payload: {a.tcp_load[0]} kg, center of gravity {a.tcp_load[1]} mm")
    new = None
    if args.identify:
        raise SystemExit("--identify is DISABLED: the xArm's automatic payload identification moves the arm fast and on "
                         "its own (2026-12-08 the user had to E-stop it). Use --set KG CX CY CZ with measured values.")
    elif args.set:
        new = (args.set[0], args.set[1:4])
    if new:
        if input(f"Apply payload {new[0]:.3f} kg, CoG {[round(v, 1) for v in new[1]]} mm and save it on the "
                 "controller? [y/N]: ").strip().lower() == "y":
            a.set_tcp_load(new[0], new[1], wait=True)
            a.save_conf()
            arm.enable()
            print(f"saved. payload now {a.tcp_load}")
finally:
    arm.close()
