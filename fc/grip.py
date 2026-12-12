"""Closed-loop grip-force controller for the ORCA hand, using the fingertip tactile sensors of grip.fingers
(default thumb + index; now thumb + index + middle).

The taught PINCH is only a pre-shape. A scalar closure u (deg) is added to the grip joints
(cmd[j] = pinch[j] + sign_j * u) and adjusted until  F = sum_f |F_f - F0_f|  reaches the target, where F0 is
measured with the hand open (no contact).

modes:  close()     GATHER: each finger closes on its own (uf[finger]) until ITS pad touches (gather_contact_N),
                    then SQUEEZE: all together (u) until F >= target (or u_max / timeout). Like a real grab: the
                    first finger to touch no longer stops the others (2026-12-08: index never reached the weight)
        regulate()  background thread holds F near target (integral control on u); use while carrying
        hold()      freeze u (fingers keep their commanded positions) so external loads show up in tactile
        stop()      end the thread (u stays as last commanded)
"""
from __future__ import annotations

import threading
import time

import numpy as np


class GripController:
    def __init__(self, hand, tac, cfg: dict, pinch: dict):
        g = cfg["grip"]
        self.hand, self.tac, self.g = hand, tac, g
        self.pinch = dict(pinch)
        self.joints = dict(g["joints"])                      # {joint: +1/-1 closing direction}
        self.fingers = tuple(g.get("fingers", ("thumb", "index")))          # close + feel
        self.ctrl = tuple(g.get("control_fingers", self.fingers))           # squeeze target on these
        self.side_a = tuple(g.get("thumb_side", ("thumb",)))
        self.side_b = tuple(g.get("opposing", tuple(f for f in self.fingers if f not in self.side_a)))
        self.u = 0.0                                         # common squeeze closure (deg)
        self.uf: dict = {k: 0.0 for k in self.fingers}       # per-finger gather closure (deg)
        self.f0 = None
        self.F = 0.0
        self.mode = "idle"
        self._thread = None
        self._stop = threading.Event()
        self.trace: list[tuple[float, float, float, str]] = []   # (t, F, u, mode)
        self.last_cmd: dict = dict(pinch)                    # last commanded hand pose (deg)
        self.vec: dict = {}
        self.Ff: dict = {k: 0.0 for k in self.fingers}
        self._t0 = time.time()
        self._set_grip_current()

    # ------------------------------------------------------------------ helpers
    def sides(self):
        """(thumb side N, opposing side N): a real pinch needs force on BOTH sides."""
        return (sum(self.Ff.get(k, 0.0) for k in self.side_a), sum(self.Ff.get(k, 0.0) for k in self.side_b))

    def _set_grip_current(self):
        h = self.hand.h
        j2m = {j: m for m, j in h.config.motor_to_joint_dict.items()}
        base = float(h.config.max_current)
        tj = set(self.g.get("thumb_joints", []))
        tc = float(self.g.get("thumb_current_mA", base))

        def lim(m):
            j = h.config.motor_to_joint_dict.get(m)
            return float(self.g["current_mA"]) if j in self.joints else (tc if j in tj else base)
        cur = [lim(m) for m in h.config.motor_ids]
        self._grip_motors = [j2m[j] for j in self.joints if j in j2m]
        self._current = cur

    def apply_current(self):
        """Call after hand.stiff() (init_joints resets the current limit)."""
        self.hand.h.set_max_current(self._current)

    def zero(self):
        """Record no-contact tactile reference. Call with the hand OPEN and nothing touching the pads."""
        f = [self.tac.read() for _ in range(5)]
        self.f0 = {k: np.mean([x[k] for x in f], 0) for k in self.fingers}

    def force(self) -> float:
        f = self.tac.read()
        self.vec = {k: f[k] - self.f0[k] for k in self.fingers}             # per-finger force vectors (N)
        self.Ff = {k: float(np.linalg.norm(v)) for k, v in self.vec.items()}
        self.F = float(sum(self.Ff[k] for k in self.ctrl))                 # pinch force (thumb + index)
        return self.F

    def _command(self):
        cmd = dict(self.pinch)
        for j, s in self.joints.items():
            if cmd.get(j) is not None:
                cmd[j] = cmd[j] + s * (self.u + self.uf.get(j.split("_")[0], 0.0))
        self.hand.h.set_joint_positions(cmd, num_steps=1)
        self.last_cmd = cmd

    def deflection(self) -> float:
        """Max |actual - commanded| (deg) over the grip joints: how far the fingers are pushed off their
        command. Current-limited fingers act as springs, so an external load on the weight deflects them."""
        act = self.hand.h.get_joint_position().as_dict()
        return float(max(abs(act[j] - self.last_cmd[j]) for j in self.joints
                         if act.get(j) is not None and self.last_cmd.get(j) is not None))

    def closure_ok(self) -> bool:
        lo, hi = self.g["closure_range_deg"]
        return lo <= self.u <= hi

    def _log(self):
        self.trace.append((time.time() - self._t0, self.F, self.u, self.mode))

    def check_temp(self):
        t = self.hand.h.get_motor_temp(as_dict=True)
        hot = {m: v for m, v in t.items() if v >= self.g["max_temp_C"]}
        if hot:
            raise RuntimeError(f"ORCA motors too hot {hot} C: stop and let them cool")

    # ------------------------------------------------------------------ modes
    def close(self) -> float:
        """Go to the pinch pre-shape, then close until F >= target. Returns F."""
        if self.f0 is None:
            raise RuntimeError("call zero() with the hand open first")
        self.stop()
        self.mode = "close"
        self.check_temp()
        self.u = 0.0
        self.uf = {k: 0.0 for k in self.fingers}
        self.hand.h.set_joint_positions(self.pinch, num_steps=self.g["preshape_steps"], step_size=0.02)
        g, step, umax = self.g, self.g["close_step_deg"], self.g["u_max_deg"]
        touch = g.get("gather_contact_N", 0.4)
        t_end = time.time() + g["close_timeout_s"]
        # 1) GATHER: every finger that does not feel the weight yet keeps closing; touching fingers wait
        while time.time() < t_end:
            self._command()
            time.sleep(0.03)
            self.force()
            moving = [k for k in self.fingers if self.Ff[k] < touch and self.uf[k] < umax]
            other_on = any(self.Ff[k] >= touch for k in self.side_b) or all(self.uf[k] >= umax for k in self.side_b)
            if not other_on:                                 # thumb waits until the other side is on the weight
                moving = [k for k in moving if k not in self.side_a]
            if not moving or self.F >= g.get("gather_max_N", 1.5 * g["target_N"]):
                break
            for k in moving:
                self.uf[k] = min(self.uf[k] + step, umax)
            self._log()
        # 2) SQUEEZE: all fingers together until the pinch force reaches the target
        while time.time() < t_end and self.F < g["target_N"] and self.u < umax:
            self.u = min(self.u + step, umax)
            self._command()
            time.sleep(0.03)
            self.force()
            self._log()
        time.sleep(0.1); self.force()
        self._log()
        return self.F

    def gather_str(self) -> str:
        return " ".join(f"{k} {v:.1f}" for k, v in self.uf.items()) + f" | squeeze {self.u:.1f} deg"

    def regulate(self):
        """Background loop: keep F near target by adjusting u."""
        self.stop()
        self.mode = "regulate"
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        g, n = self.g, 0
        while not self._stop.is_set():
            err = g["target_N"] - self.force()
            if abs(err) > g["deadband_N"]:
                du = float(np.clip(g["ki_deg_per_N"] * err, -g["max_du_deg"], g["max_du_deg"]))
                self.u = float(np.clip(self.u + du, 0.0, g["u_max_deg"]))
                self._command()
            self._log()
            n += 1
            if n % 50 == 0:
                try:
                    self.check_temp()
                except RuntimeError:
                    self.mode = "overheat"; return
            time.sleep(1.0 / g["rate_hz"])

    def hold(self):
        """Freeze the fingers at the current closure (no more corrections)."""
        self.stop()
        self.mode = "hold"
        self._log()

    def stop(self):
        if self._thread is not None:
            self._stop.set(); self._thread.join(timeout=1.0); self._thread = None
        self.mode = "idle" if self.mode in ("regulate", "close") else self.mode

    def stats(self, mode="regulate"):
        F = np.array([f for _, f, _, m in self.trace if m == mode])
        U = np.array([u for _, _, u, m in self.trace if m == mode])
        if not len(F):
            return {}
        band = self.g["consistency_band_N"]
        return {"mean_N": round(float(F.mean()), 3), "median_N": round(float(np.median(F)), 3),
                "std_N": round(float(F.std()), 3), "min_N": round(float(F.min()), 3), "max_N": round(float(F.max()), 3),
                "in_band_pct": round(100.0 * float(np.mean(np.abs(F - self.g["target_N"]) <= band)), 1),
                "closure_mean_deg": round(float(U.mean()), 2), "closure_range_deg": [round(float(U.min()), 2),
                                                                                    round(float(U.max()), 2)],
                "n": int(len(F))}
