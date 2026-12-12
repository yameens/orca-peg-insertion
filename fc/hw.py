"""Thin wrappers around existing drivers (xArm SDK, orca_core). No driver code is copied or modified."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import yaml

WS = Path(__file__).resolve().parents[1]


def load_cfg(path: str | os.PathLike = WS / "config" / "station.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------------------- xArm
class Arm:
    """xArm7 in position mode. All poses are [x, y, z, roll, pitch, yaw] in mm / deg (base frame)."""

    def __init__(self, cfg: dict):
        from xarm.wrapper import XArmAPI
        self.cfg = cfg
        self.m = cfg["motion"]
        self.api = XArmAPI(cfg["xarm"]["ip"], is_radian=False)
        time.sleep(0.3)
        self.floor_z: float | None = None      # set by caller: never command below this

    # ---- state
    def check(self):
        a = self.api
        if a.error_code != 0 or a.state == 4:
            raise RuntimeError(f"xArm not ready: state={a.state} error={a.error_code} "
                               "(E-stop? clear it, then run scripts/check_hardware.py --enable-arm)")

    def enable(self):
        """Clear latched errors (e.g. after E-stop) and enable position mode. Does not move."""
        a = self.api
        a.clean_warn(); a.clean_error()
        a.motion_enable(enable=True); a.set_mode(0); a.set_state(0)
        time.sleep(0.5)
        self.check()

    @property
    def pose(self) -> list[float]:
        return list(self.api.position)

    @property
    def joints(self) -> list[float]:
        return list(self.api.angles)

    def torques(self) -> np.ndarray:
        return np.asarray(self.api.joints_torque, dtype=float)

    # ---- motion
    def move(self, pose, speed=None, wait=True):
        self.check()
        if self.floor_z is not None and pose[2] < self.floor_z:
            raise RuntimeError(f"refusing z={pose[2]:.2f} below floor {self.floor_z:.2f}")
        code = self.api.set_position(*pose[:6], speed=speed or self.m["transit_speed"],
                                     mvacc=self.m["mvacc"], wait=wait)
        if code != 0:
            raise RuntimeError(f"set_position failed code={code} err={self.api.error_code}")

    def move_joints(self, joints, speed=None, wait=True):
        """Joint-space move to exact joint angles (deg). Standardizes the whole arm shape (elbow, wrist)."""
        self.check()
        code = self.api.set_servo_angle(angle=list(joints)[:7], speed=speed or self.m["joint_speed"],
                                        mvacc=self.m["joint_acc"], wait=wait)
        if code != 0:
            raise RuntimeError(f"set_servo_angle failed code={code} err={self.api.error_code}")

    def pose_error(self, target) -> float:
        """Euclidean xyz error (mm) between the current pose and target."""
        p = self.pose
        return float(np.linalg.norm(np.subtract(p[:3], target[:3])))

    def joint_error(self, target_joints) -> float:
        return float(np.max(np.abs(np.subtract(self.joints[:7], list(target_joints)[:7]))))

    # ---- teaching
    def freedrive(self, on: bool, retries: int = 2):
        """Manual (hand-guiding) mode on/off. The arm must be STILL and UNTOUCHED while switching: a push during
        the switch is read as 'abnormal movement in manual mode' (error 37). Retries (clear + re-enable, no motion)
        before giving up."""
        for k in range(retries + 1):
            time.sleep(0.8)                                      # let the arm come to rest
            self.api.set_mode(2 if on else 0)
            self.api.set_state(0)
            time.sleep(0.8)
            if self.api.error_code == 0 and self.api.mode == (2 if on else 0):
                return
            if k < retries:
                print(f"    (xArm error {self.api.error_code} while switching to {'freedrive' if on else 'locked'}; "
                      f"clearing and retrying {k + 1}/{retries}, keep HANDS OFF the arm)")
                self.enable()
        if self.api.error_code != 0:
            code = self.api.error_code
            self.enable()                                # clear + back to locked position mode
            hint = (" (37 = abnormal movement in manual mode: the TCP PAYLOAD setting is wrong, e.g. "
                    "the ORCA hand + weight; see scripts/payload.py)") if code == 37 else ""
            raise RuntimeError(f"freedrive {'on' if on else 'off'} failed: xArm error {code}{hint}. "
                               "Arm is locked in position mode again.")

    def close(self):
        self.api.disconnect()


# --------------------------------------------------------------------------------------- ORCA hand
class Hand:
    """Left ORCA Hand Touch motors via orca_core (config + calibration are workspace copies)."""

    def __init__(self, cfg: dict):
        from orca_core.hardware_hand import OrcaHand
        self.cfg = cfg
        self.h = OrcaHand(config_path=str(WS / cfg["hand"]["config"]))
        if not self.h.calibrated:
            raise RuntimeError("hand calibration missing; refusing (would trigger a full calibration sweep)")
        ok, msg = self.h.connect()
        if not ok:
            raise RuntimeError(msg)
        self.torque = False

    def limp(self):
        self.h.disable_torque(); self.torque = False

    def stiff(self):
        """Enable torque WITHOUT moving (init_joints w/o neutral; calibration already present)."""
        self.h.init_joints(move_to_neutral=False); self.torque = True

    def get(self) -> dict:
        return {k: (None if v is None else float(v)) for k, v in self.h.get_joint_position().as_dict().items()}

    def go(self, pose: dict, steps: int | None = None):
        if not self.torque:
            raise RuntimeError("hand torque is off; call stiff() first")
        self.h.set_joint_positions(pose, num_steps=steps or self.cfg["hand"]["pose_steps"], step_size=0.02)

    def close(self):
        try:
            self.h.disconnect()
        except Exception:
            pass


# --------------------------------------------------------------------------------------- tactile
class Tactile:
    """Paxini fingertip resultant forces (polling). Returns {finger: np.array([fx, fy, fz])}."""

    def __init__(self, cfg: dict):
        from orca_core.hardware.tactile_client import TactileClient
        h = cfg["hand"]
        self.c = TactileClient(port=h["tactile_port"], baudrate=h["tactile_baud"],
                               finger_to_sensor_id=h["finger_to_sensor_id"])
        self.c.connect()
        self._lock = threading.Lock()                # shared by the grip-controller thread and the main loop

    def read(self) -> dict[str, np.ndarray]:
        with self._lock:
            return {k: np.asarray(v, dtype=float) for k, v in self.c.read_resultant_force().items()}

    def close(self):
        try:
            self.c.disconnect()
        except Exception:
            pass
