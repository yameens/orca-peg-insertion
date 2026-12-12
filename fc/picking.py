"""Pressure-checked picking, shared by grip calibration (teaching) and the trials.

* grasp profile : what a SUCCESSFUL pick of this weight feels like, measured during teaching
                  (scripts/calibrate_grip.py): force, per-finger force, closure, weight pull on lift, finger joints.
* strategies    : grasp variations tried in turn when a pick fails (lower / higher / firmer ...).
                  Successes and failures are counted in data/grip_strategies.yaml and the best ones go first,
                  so the robot learns which variation works for this weight.
"""
from __future__ import annotations

import os
import time

import numpy as np
import yaml

STRATEGIES = {                      # name: (grasp z offset mm, target force offset N)
    "taught":        (0.0, 0.0),
    "lower2":        (-2.0, 0.0),
    "firmer":        (0.0, 0.5),
    "lower2_firmer": (-2.0, 0.5),
    "higher2":       (2.0, 0.0),
    "lower4":        (-4.0, 0.0),
}


class StrategyStats:
    def __init__(self, path):
        self.path = path
        self.s = yaml.safe_load(open(path)) if os.path.exists(path) else {}

    def order(self, names=None):
        names = list(names or STRATEGIES)
        rate = lambda n: (self.s.get(n, {}).get("success", 0) + 1) / (self.s.get(n, {}).get("tries", 0) + 2)  # noqa
        return sorted(names, key=lambda n: (-rate(n), names.index(n)))

    def record(self, name, success):
        d = self.s.setdefault(name, {"tries": 0, "success": 0})
        d["tries"] += 1
        d["success"] += int(bool(success))
        with open(self.path, "w") as f:
            yaml.safe_dump(self.s, f, sort_keys=False)


class Picker:
    def __init__(self, arm, hand, grip, cfg, wp, stats: StrategyStats | None = None, reach=None):
        self.arm, self.hand, self.grip, self.cfg, self.wp = arm, hand, grip, cfg, wp
        self.M, self.G = cfg["motion"], cfg["grip"]
        self.profile = wp.get("grip_profile")
        self.stats = stats
        self.reach = reach or (lambda name, pose, speed=None: arm.move(pose, speed=speed))

    def up(self, p, dz=None):
        dz = self.M["approach_height_mm"] if dz is None else dz
        return [p[0], p[1], p[2] + dz, *p[3:6]]

    def base_target(self):
        ov = self.cfg.get("adjust", {}).get("grip_target_N")
        return ov if ov else (self.profile or {}).get("target_N", self.G["target_N"])

    # ---------------------------------------------------------------- one grasp
    def grasp_once(self, at, target):
        """Arm at `at`, hand open + tactile zeroed. Close, verify, lift-check. Returns metrics dict."""
        g, G, M = self.grip, self.G, self.M
        g.g["target_N"] = target
        F = g.close()
        m = {"F_N": round(F, 3), **{f"{k}_N": round(v, 3) for k, v in g.Ff.items()},
             "closure_deg": round(g.u, 2), "target_N": target}
        each = ", ".join(f"{k} {v:.2f}" for k, v in g.Ff.items())
        sa, sb = g.sides()
        print(f"    closed: F={F:.2f} N ({each})   gather: {g.gather_str()}")
        m["gather_deg"] = {k: round(v, 1) for k, v in g.uf.items()}
        fail = None
        if F < G["min_N"] and all(v >= G["u_max_deg"] for v in g.uf.values()):
            fail = (f"NO WEIGHT between the fingers: all fingers closed fully, total {F:.2f} N "
                    f"(is the weight at the pick spot?)")
        elif F < G["min_N"]:
            fail = f"too little pressure ({F:.2f} < {G['min_N']} N)"
        elif min(sa, sb) < G["min_each_N"]:
            fail = (f"one-sided: {'+'.join(g.side_a)} {sa:.2f} N vs {'+'.join(g.side_b)} {sb:.2f} N "
                    f"(each side needs >= {G['min_each_N']})")
        if fail is None:
            g.hold()
            time.sleep(0.2); g.force(); v0 = {k: v.copy() for k, v in g.vec.items()}
            self.arm.move(self.up(at, G["lift_check_mm"]), speed=M["insert_speed"])
            time.sleep(0.3); g.force()
            dv = sum(float(np.linalg.norm(g.vec[k] - v0[k])) for k in v0)
            self.load_vec = {k: (g.vec[k] - v0[k]).tolist() for k in v0}   # what the weight's 100 g does to the
                                                                          # fingertips: gone again = resting on
                                                                          # something (hole bottom or block)
            m.update(lift_dv_N=round(dv, 3), F_lifted_N=round(g.F, 3))
            m["hand"] = {k: (None if v is None else round(float(v), 2)) for k, v in self.hand.get().items()}
            print(f"    lift check: weight pull {dv:.2f} N (need >= {G['weight_check_N']}), F now {g.F:.2f} N")
            if g.F < G["min_N"] * 0.5:
                fail = f"pressure lost while lifting (F {g.F:.2f} N): slipped"
            elif g.F < (1.0 - G.get("lift_drop_frac", 0.4)) * F:
                fail = (f"SLIPPING on the lift: grip {F:.2f} -> {g.F:.2f} N (-{100 * (1 - g.F / max(F, 1e-6)):.0f}%); "
                        f"the weight is rotating out of the fingers")
            elif dv < G["weight_check_N"]:
                fail = f"no weight felt when lifting (pull {dv:.2f} N): fingers on air/each other?"
            else:
                dev = self.profile_deviation(m)
                m["profile_deviation"] = dev
                hard = [d for d in dev if d.startswith("weight pull")]   # closure differences: warning only
                for d in dev:
                    if d not in hard:
                        print(f"    note: {d} (not a failure)")
                if hard:
                    fail = "does not feel like the taught pick: " + "; ".join(hard)
        g.g["target_N"] = self.base_target()
        m["ok"], m["reason"] = fail is None, fail or "ok"
        return m

    def profile_deviation(self, m):
        """Compare a grasp with the taught profile. Returns a list of human-readable deviations."""
        p = self.profile
        if not p or "closure_deg" not in p:
            return []
        P = self.cfg["grip"]["profile_check"]
        out = []
        tol_u = max(P["closure_min_tol_deg"], P["k_std"] * p["closure_deg"]["std"])
        if abs(m["closure_deg"] - p["closure_deg"]["mean"]) > tol_u:
            out.append(f"closure {m['closure_deg']:.1f} deg vs taught {p['closure_deg']['mean']:.1f}+/-{tol_u:.1f}")
        if m.get("lift_dv_N") is not None and m["lift_dv_N"] < P["lift_frac"] * p["lift_dv_N"]["mean"]:
            out.append(f"weight pull {m['lift_dv_N']:.2f} N < {P['lift_frac']:.0%} of taught "
                       f"{p['lift_dv_N']['mean']:.2f} N")
        return out

    # ---------------------------------------------------------------- attempts
    def attempt(self, at, strategy, above=None):
        """Full attempt with a strategy from above `at` (or the taught ABOVE pose). Leaves the weight down +
        hand open on failure."""
        dz, dF = STRATEGIES[strategy]
        tgt = [at[0], at[1], at[2] + dz, *at[3:6]]
        g, M = self.grip, self.M
        g.stop()
        self.hand.go(self.wp["hand_open"])                       # taught approach shape (wrist #1)
        aj = (self.wp.get("above") or {}).get("joints")
        if above is not None and aj:
            self.arm.move_joints(aj)                             # EXACT taught arm shape at ABOVE (7-DOF: the
                                                                 # same hand pose can have a different elbow)
        self.reach("above_grasp", above or self.up(at))
        g.zero()                                                 # tactile reference: open, nothing touching
        self.reach("grasp", tgt, speed=M["approach_speed"])
        m = self.grasp_once(tgt, self.base_target() + dF)
        m["strategy"] = strategy
        if m["ok"]:
            g.regulate()
            time.sleep(0.3)
            self.arm.move(above or self.up(at), speed=M["approach_speed"])   # back up the taught way (ABOVE)
        else:
            self.release_at(tgt, above)
        return m

    def release_at(self, tgt, above=None):
        """Set the weight back down at tgt, open, go up (to the taught ABOVE if given)."""
        self.arm.move(tgt, speed=self.M["insert_speed"])
        self.grip.stop()
        self.hand.go(self.wp.get("hand_release", self.wp["hand_open"])); time.sleep(0.3)   # open, keep grasp wrist
        self.arm.move(above or self.up(tgt), speed=self.M["approach_speed"])

    def pick(self, at, exclude=(), max_attempts=None, above=None):
        """Try strategies (best first) until one passes the pressure checks. Returns (ok, attempts)."""
        names = [n for n in (self.stats.order() if self.stats else list(STRATEGIES)) if n not in exclude]
        attempts = []
        for k, name in enumerate(names[:max_attempts or self.G["max_attempts"]], 1):
            print(f"  grasp attempt {k}: strategy '{name}' (dz {STRATEGIES[name][0]:+.0f} mm, "
                  f"force {self.base_target() + STRATEGIES[name][1]:.1f} N)")
            m = self.attempt(at, name, above=above)
            attempts.append(m)
            if m["ok"]:
                return True, attempts
            print(f"    FAILED: {m['reason']}")
            if self.stats:
                self.stats.record(name, False)
        return False, attempts

    def carry_ok(self, where):
        time.sleep(0.15)
        if self.grip.F < self.G["carry_min_N"]:
            print(f"  DROPPED? grip pressure {self.grip.F:.2f} N < {self.G['carry_min_N']} N after {where}")
            return False
        return True
