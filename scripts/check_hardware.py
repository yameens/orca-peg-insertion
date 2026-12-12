#!/usr/bin/env python3
"""Read-only hardware check for the failure-correction station. Moves NOTHING.

    python scripts/check_hardware.py               # status of arm, hand, tactile, ZED
    python scripts/check_hardware.py --enable-arm  # also clear latched xArm error (after E-stop) + enable (no motion)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fc.hw import load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--enable-arm", action="store_true")
args = ap.parse_args()
cfg = load_cfg()
ok_all = True


def report(name, ok, msg):
    global ok_all
    ok_all &= ok
    print(f"[{'OK ' if ok else 'BAD'}] {name:8s} {msg}")


# xArm
try:
    from fc.hw import Arm
    arm = Arm(cfg)
    if args.enable_arm:
        arm.enable()
    a = arm.api
    report("xArm", a.connected and a.error_code == 0 and a.state != 4,
           f"state={a.state} mode={a.mode} error={a.error_code} pose={[round(x, 1) for x in a.position]}")
    arm.close()
except Exception as e:
    report("xArm", False, repr(e))

# ORCA motors (raw ping, torque untouched)
try:
    from dynamixel_sdk import PacketHandler, PortHandler
    port = cfg_port = None
    import yaml
    hcfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            cfg["hand"]["config"])))
    p = PortHandler(hcfg["port"]); p.openPort(); p.setBaudRate(hcfg["baudrate"])
    ph = PacketHandler(2.0)
    found = [i for i in hcfg["motor_ids"] if ph.ping(p, i)[1] == 0]
    torque = [i for i in found if ph.read1ByteTxRx(p, i, 64)[0] == 1]
    herr = {i: e for i in found if (e := ph.read1ByteTxRx(p, i, 70)[0])}
    p.closePort()
    report("ORCA", len(found) == len(hcfg["motor_ids"]) and not herr,
           f"{len(found)}/{len(hcfg['motor_ids'])} motors, torque_on={torque or 'none'}, hw_errors={herr or 'none'}")
except Exception as e:
    report("ORCA", False, repr(e))

# Tactile
try:
    from fc.hw import Tactile
    t = Tactile(cfg)
    f = t.read()
    t.close()
    report("tactile", len(f) == 5, {k: [round(float(x), 2) for x in v] for k, v in f.items()})
except Exception as e:
    report("tactile", False, repr(e))

# ZED
try:
    import pyzed.sl as sl
    devs = [(d.serial_number, str(d.camera_state)) for d in sl.Camera.get_device_list()]
    want = cfg["camera"]["zed_serial"]
    report("ZED", any(s == want for s, _ in devs), f"devices={devs} (want {want}; must be on USB 3)")
except Exception as e:
    report("ZED", False, repr(e))

print("\nALL OK" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
