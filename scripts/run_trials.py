#!/usr/bin/env python3
"""Failure-correction insertion trials: fixed (taught) trajectory + injected XY offset + spiral recovery.

Per trial:
  pick   : open -> above grasp -> grasp -> PINCH -> lift
  insert : above hole + (dx, dy) -> guarded descent (stop on tactile/torque jam or on reaching inserted_z)
  recover: if jammed, slide in contact along a spiral around the jam point until the load releases,
           then guarded descent again (repeat) until inserted or spiral exhausted
  reset  : lift out -> back to pick spot -> place -> open -> lift          (weight ends where it started)

    python scripts/run_trials.py --dry-run          # print the plan, connect to nothing
    python scripts/run_trials.py --probe 2,0        # ONE descent with offset (2,0) mm, print signals, no recovery
    python scripts/run_trials.py                    # all offsets from config, Enter before each trial
    python scripts/run_trials.py --offsets "1,0;0,1" --zed

Ctrl-C at any time stops the arm (it then needs `check_hardware.py --enable-arm`).
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import yaml

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.grip import GripController  # noqa: E402
from fc.picking import STRATEGIES, Picker, StrategyStats  # noqa: E402
from fc.hw import Arm, Hand, Tactile, load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--waypoints", default=os.path.join(WS, "data", "waypoints", "latest.yaml"))
ap.add_argument("--offsets", help='override, e.g. "1,0;0,1;-2,1.5"')
ap.add_argument("--probe", help='"dx,dy": single guarded descent, print signals, no recovery, no reset')
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--zed", action="store_true",
                help="camera ground truth (needs scripts/vision_setup.py): weight at pick spot at start, pick spot "
                     "empty after picking, weight in hole after release; saves annotated images")
ap.add_argument("--yes", action="store_true", help="don't wait for Enter between trials")
args = ap.parse_args()

cfg = load_cfg()
M, D, S, G = cfg["motion"], cfg["detection"], cfg["spiral"], cfg["grip"]
V = cfg.get("vision", {"release_check": True})
from fc.waypoints import load_waypoints  # noqa: E402
wp = load_waypoints(args.waypoints, cfg)
for k in ("hand_open", "hand_pinch", "grasp", "inserted"):
    if k not in wp:
        sys.exit(f"waypoints missing '{k}': run scripts/teach.py first")

H = M["approach_height_mm"]
GRASP = list(wp["grasp"]["pose"]); GRASP[2] += cfg["adjust"]["grasp_dz_mm"]
INS = list(wp["inserted"]["pose"]); INS[2] += cfg["adjust"]["inserted_dz_mm"]
HOME = wp.get("home")
up = lambda p, dz=H: [p[0], p[1], p[2] + dz, *p[3:6]]          # noqa: E731
FLOOR = INS[2] - M["floor_margin_mm"]


def parse_offsets(s):
    return [tuple(float(v) for v in item.split(",")) for item in s.split(";") if item.strip()]


offsets = parse_offsets(args.probe) if args.probe else (
    parse_offsets(args.offsets) if args.offsets else [tuple(o) for o in cfg["trials"]["offsets_mm"]])
for dx, dy in offsets:
    if math.hypot(dx, dy) > cfg["trials"]["max_offset_mm"]:
        sys.exit(f"offset ({dx},{dy}) exceeds max_offset_mm={cfg['trials']['max_offset_mm']}")

print(f"grasp    {np.round(GRASP, 1).tolist()}\ninserted {np.round(INS, 1).tolist()}  (floor z={FLOOR:.1f})")
print(f"offsets  {offsets}")
if HOME is None:
    print("NOTE: no HOME in the waypoints. Put the arm in a clear start pose and run: scripts/nudge.py home")
else:
    print(f"home     joints {np.round(HOME['joints'], 1).tolist()}")
if HOME is None and not args.dry_run:
    sys.exit("HOME is required for standardized trials (scripts/nudge.py home)")
if args.dry_run:
    for dx, dy in offsets:
        a = up(INS); a[0] += dx; a[1] += dy
        print(f"  trial ({dx:+.1f},{dy:+.1f}): above_hole={np.round(a[:3], 1).tolist()} -> descend to z={INS[2]:.1f}")
    sys.exit(0)

# ------------------------------------------------------------------------------------------- hardware
arm = Arm(cfg); arm.enable()
hand = Hand(cfg); tac = Tactile(cfg)
session = os.path.join(WS, "data", "trials", dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(session, exist_ok=True)
zed = vis = None
if args.zed:
    from fc.vision import VCFG, Verifier, Zed
    zed = Zed(cfg["camera"]["zed_serial"])
    if VCFG.exists():
        vis = Verifier(zed, session)
    else:
        print("NOTE: no config/vision.yaml -> only plain snapshots (run scripts/vision_setup.py for ground truth)")
FINGERS = tuple(G.get("fingers", ("thumb", "index")))          # pads used for contact sensing (= grip fingers)
TAU_J = [1, 3, 5]                                        # xArm joints 2, 4, 6 (0-indexed)


def signals():
    f = tac.read()
    return np.concatenate([f[k] for k in FINGERS]), arm.torques()[TAU_J]


def baseline(n=D["baseline_samples"]):
    time.sleep(0.5)                                              # let the arm/fingers settle after the move
    fs, ts = zip(*(signals() for _ in range(n)))
    d0 = float(np.mean([grip.deflection() for _ in range(3)]))
    return np.mean(fs, 0), np.mean(ts, 0), d0


LAST = {"defl": 0.0, "sup": 0.0}
LOAD = {"vec": None}                                             # weight-load vector (thumb+index), from the pick


def deltas(base):
    f, t = signals()
    f0, t0, d0 = base
    dtac = sum(np.linalg.norm((f - f0)[3 * i:3 * i + 3]) for i in range(len(FINGERS)))
    dtau = float(np.max(np.abs(t - t0)))
    LAST["defl"] = grip.deflection() - d0                       # finger deflection vs. baseline (deg)
    L = LOAD["vec"]
    if L is not None and float(L @ L) > 1e-6:                    # 0 = weight hanging in the fingers, 1 = resting
        LAST["sup"] = float(-(f - f0) @ L / (L @ L))
    return float(dtac), dtau


class Log:
    def __init__(self, path):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "phase", "x", "y", "z", "d_tactile_N", "d_torque_Nm", "d_finger_deg", "closure_u_deg",
                         "event", "support"])
        self.t0 = time.time()

    def row(self, phase, dtac, dtau, event=""):
        p = arm.pose
        self.w.writerow([f"{time.time() - self.t0:.3f}", phase, *(f"{v:.3f}" for v in p[:3]),
                         f"{dtac:.3f}", f"{dtau:.3f}", f"{LAST['defl']:.2f}", f"{grip.u:.2f}", event,
                         f"{LAST['sup']:.3f}"])

    def close(self):
        self.f.close()


def _over(v, lim, k=1.0):
    return lim is not None and v > k * lim                     # limit None -> signal is logged only


def jammed(dtac, dtau, k=1.0):
    return (_over(dtac, D["tactile_delta_N"], k) or _over(dtau, D["torque_delta_Nm"], k)
            or _over(abs(LAST["defl"]), D["finger_deflect_deg"], k))


def hard(dtac, dtau):
    return _over(dtac, D["abort_tactile_N"]) or _over(dtau, D["abort_torque_Nm"])


def guarded_descent(x, y, z_from, z_to, rpy, base, log, phase, verbose=False):
    """Step down from z_from to z_to. Returns ('reached', z) or ('jam', z).
    Jam = a sudden RISE in fingertip force / finger deflection over the last `rise_steps` steps (slow creep of the
    frozen grip is ignored), and only inside the contact window (near the block). Above it only the hard limit."""
    z_to = max(z_to, FLOOR)                                      # never below the taught insertion depth - margin
    z_win = INS[2] + D.get("contact_window_mm", 30.0)
    k = D.get("rise_steps", 4)
    hist = []
    u0 = grip.u                                                  # closure when the descent starts
    d_start = LAST["defl"]
    z = z_from
    while z > z_to + 1e-6:
        step = M["insert_step_mm"] if z > INS[2] + 10.0 else S["peck_step_mm"]  # finer in the last 10 mm
        z = max(z - step, z_to)
        arm.move([x, y, z, *rpy], speed=M["insert_speed"])
        dtac, dtau = deltas(base)
        hist.append((dtac, abs(LAST["defl"])))
        ref = hist[max(0, len(hist) - 1 - k)]
        rise_tac, rise_def = dtac - ref[0], abs(LAST["defl"]) - ref[1]
        sup = LAST["sup"]
        if LOAD["vec"] is not None and sup >= D["support_on"] and z <= INS[2] + D["seat_tol_mm"]:
            ev = "seated"                                        # the 100 g left the fingers at the END height
        elif LOAD["vec"] is not None and sup >= S["contact_support"] and z <= z_win:
            ev = "jam"                                           # LIGHT touch on the block / rim: stop now
        elif phase == "finish" and abs(LAST["defl"] - d_start) > S["contact_finger_deg"]:
            ev = "jam"                                           # fingers pushed while going in: stop, don't shear
        elif _over(rise_def, D["finger_deflect_deg"]) or grip.u - u0 > D.get("slip_closure_deg", 5.0):
            ev = "tilt"                                          # weight rotating / slipping in the pinch
                                                                 # (sudden finger push, or the grip loop has to keep
                                                                 # closing because the force is draining away)
        elif hard(dtac, dtau):
            ev = "jam"                                           # real collision anywhere: stop
        elif z <= z_win and _over(rise_tac, S["contact_rise_N"]):
            ev = "jam"
        else:
            ev = ""
        log.row(phase, dtac, dtau, ev)
        if verbose or ev or round((z_from - z) / M["insert_step_mm"]) % 10 == 0:
            print(f"    [{phase}] z={z:8.2f} ({z - INS[2]:+6.2f} vs inserted)  d_tactile={dtac:5.2f} N  "
                  f"d_finger={LAST['defl']:+5.2f} deg  weight-on-fingers={1 - LAST['sup']:4.0%}  {ev}")
        if ev == "seated" or (ev == "jam" and z <= INS[2] + D["seat_tol_mm"]):
            return "seated", z                                   # at the END depth and resisting = fully in
        if ev:
            return ev, z
    return "reached", z


def spiral_points(cx, cy):
    th, r = 0.0, 0.0
    while True:
        th += S["arc_step_mm"] / max(r, S["arc_step_mm"])
        r = S["pitch_mm"] * th / (2 * math.pi)
        if r > S["max_radius_mm"]:
            return
        yield cx + r * math.cos(th), cy + r * math.sin(th), r


LEARNED = os.path.join(WS, "data", "learned_offset.yaml")
EVENTS: list = []                                                # error-classification events of the current trial


def classify(z, ev=None):
    """Name what a touch at height z means (relative to the taught END and the measured block-top height)."""
    surf = INS[2] + D["surface_above_end_mm"]
    if ev == "tilt":
        lab = "slip_in_grasp"
    elif z <= INS[2] + D["seat_tol_mm"]:
        lab = "seated"
    elif z > surf + D["surface_tol_mm"]:
        lab = "obstacle_high"
    elif z >= surf - D["surface_tol_mm"]:
        lab = "on_block_surface"
    else:
        lab = "partially_in_tight"
    p = arm.pose
    EVENTS.append({"label": lab, "z": round(z, 2), "z_vs_end": round(z - INS[2], 2),
                   "xy": [round(p[0], 2), round(p[1], 2)], "weight_on_fingers": round(1 - LAST["sup"], 2)})
    what = {"slip_in_grasp": "the weight is slipping/tilting in the fingers",
            "seated": "at the END depth: fully in",
            "obstacle_high": "touched ABOVE the block-top height: unexpected obstacle",
            "on_block_surface": "resting on the block TOP: hole is shifted sideways -> search",
            "partially_in_tight": "partly IN the hole, tight -> peck further down"}[lab]
    print(f"  >> ERROR CLASS: {lab.upper()}  (z {z - INS[2]:+.2f} mm vs END; {what})")
    return lab


def load_learned():
    if cfg["trials"].get("use_learned_offset") and os.path.exists(LEARNED):
        d = yaml.safe_load(open(LEARNED)) or {}
        return float(d.get("dx", 0.0)), float(d.get("dy", 0.0))
    return 0.0, 0.0


def save_learned(dx, dy, n_runs):
    with open(LEARNED, "w") as f:
        yaml.safe_dump({"dx": round(dx, 3), "dy": round(dy, 3), "runs": n_runs,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "note": "where the search found hole 1 relative to the taught END (block moved)"}, f)


def touching(base, hist):
    """Light contact: part of the weight resting on something, a fingertip-force rise over the last 4 steps, or the
    FINGERS being pushed (weight shoved up / tilted in the pinch = shear; 2026-12-08 a peck 'missed' that)."""
    dtac, dtau = deltas(base)
    hist.append((dtac, LAST["defl"]))
    rise = dtac - hist[max(0, len(hist) - 5)][0]
    pushed = abs(LAST["defl"] - hist[0][1]) > S["contact_finger_deg"]   # vs. the start of this peck
    return (LOAD["vec"] is not None and LAST["sup"] >= S["contact_support"]) or rise > S["contact_rise_N"] \
        or pushed or hard(dtac, dtau), dtac, dtau


def recover(x, y, z_c, rpy, base, log):
    """PECK search around (x, y): never slide while touching (that shears the weight in the fingers).
    For each point (spiral, closest first): lift to z_c + peck_lift, move sideways in the AIR, lower in small steps.
    Touch near z_c = still on the block -> next point. Reach z_c - peck_in without touching = over the hole -> go down
    to the END (seated = in)."""
    n, t0 = 0, time.time()
    if z_c <= INS[2] + D["seat_tol_mm"]:
        return "inserted", {"spiral_points": 0, "found_r_mm": 0.0, "found_xy": [x, y], "seated": True}
    up_z = z_c + S["peck_lift_mm"]
    in_z = max(z_c - S["peck_in_mm"], INS[2] - D["push_past_mm"])   # never push deeper than this
    print(f"  recovery: PECK search around ({x:.1f}, {y:.1f}), contact at z={z_c:.2f}, up to r={S['max_radius_mm']} mm")
    p = arm.pose
    arm.move([p[0], p[1], up_z, *rpy], speed=M["insert_speed"])  # off the block first
    u0 = grip.u
    for px, py, r in [(x, y, 0.0)] + list(spiral_points(x, y)):
        n += 1
        if time.time() - t0 > S["max_time_s"]:
            return "failed", {"spiral_points": n, "reason": "search_timeout"}
        if grip.u - u0 > D.get("slip_closure_deg", 5.0):
            return "slipped", {"spiral_points": n, "reason": "weight slipping in the fingers during the search"}
        arm.move([px, py, up_z, *rpy], speed=M["insert_speed"])  # sideways, in the air
        d_now, _ = deltas(base)                                  # reference = this peck's start (in the air)
        hist, z, hit = [(d_now, LAST["defl"])], up_z, False
        while z > in_z + 1e-6:
            z = max(z - S["peck_step_mm"], in_z)
            arm.move([px, py, z, *rpy], speed=M["insert_speed"])
            hit, dtac, dtau = touching(base, hist)
            if hit:
                log.row("peck", dtac, dtau, "touch")
                break
        if n % 10 == 0 or not hit:
            print(f"    [peck] n={n:3d} r={r:4.2f} mm  {'touch at z=%.2f' % z if hit else 'NO touch down to z=%.2f' % z}"
                  f"  weight-on-fingers={1 - LAST['sup']:4.0%}")
        if hit:
            arm.move([px, py, up_z, *rpy], speed=M["insert_speed"])   # lift straight off before moving sideways
            continue
        log.row("peck", 0.0, 0.0, "free")
        res, zj = guarded_descent(px, py, z, INS[2] - D["push_past_mm"], rpy, base, log, "finish")
        if res in ("seated", "reached"):
            return "inserted", {"spiral_points": n, "found_r_mm": round(r, 2), "found_xy": [px, py],
                                "seated": res == "seated"}
        if res == "tilt":
            return "slipped", {"spiral_points": n, "reason": "weight tilting while going down"}
        lab = classify(zj)
        if lab == "seated":
            return "inserted", {"spiral_points": n, "found_r_mm": round(r, 2), "found_xy": [px, py], "seated": True}
        print(f"    [peck] touched again at z={zj:.2f} ({zj - INS[2]:+.2f} vs END): searching around here")
        arm.move([px, py, zj + S["peck_lift_mm"], *rpy], speed=M["insert_speed"])
        return recover(px, py, zj, rpy, base, log) if zj < z_c - 0.5 else ("failed", {
            "spiral_points": n, "reason": "touched again at the same height"})
    return "failed", {"spiral_points": n, "reason": "search_exhausted"}


def snapshot(name):
    if zed is None:
        return
    import cv2
    cv2.imwrite(os.path.join(session, name), zed.grab())


def see(roi, tag):
    """Camera check of one region; prints and returns the verdict (None without vision)."""
    if vis is None:
        return None
    v = vis.classify(roi, tag=tag)
    print(f"  CAMERA {roi}: {v['state']} (confidence {v['confidence']:.2f}{'' if v['certain'] else ', UNSURE'})")
    return v


ERR: dict = {}


def reach(name, pose, speed=None):
    """Move and record how far the arm actually ended up from the commanded waypoint."""
    arm.move(pose, speed=speed)
    e = arm.pose_error(pose)
    ERR[name] = round(e, 3)
    if e > M["pose_warn_mm"]:
        print(f"  WARNING: {name} reached with {e:.2f} mm error")


def go_home():
    """Standard start: arm at HOME joint angles + hand at HOME finger positions; verify both. Returns the errors."""
    grip.stop()
    hand_home = HOME.get("hand") or wp["hand_open"]
    hand.go(hand_home)
    arm.move_joints(HOME["joints"])
    time.sleep(0.3)
    je = arm.joint_error(HOME["joints"])
    act = hand.get()
    errs = {j: abs(act[j] - v) for j, v in hand_home.items() if v is not None and act.get(j) is not None}
    he = max(errs.values())
    worst = sorted(errs.items(), key=lambda kv: -kv[1])[:3]
    print(f"  start check: arm joints within {je:.3f} deg of HOME, fingers within {he:.1f} deg of HOME hand "
          f"(largest: {', '.join(f'{j} {e:.1f}' for j, e in worst)})")
    if je > M["home_joint_tol_deg"] or he > M["home_hand_tol_deg"]:
        raise RuntimeError(f"non-standard start state (arm {je:.3f} deg, hand {he:.1f} deg): check the arm/hand")
    return {"arm_joint_err_deg": round(je, 4), "hand_joint_err_deg": round(he, 2)}


def place_back():
    if grip.mode != "regulate":
        grip.regulate()
    p = arm.pose
    arm.move([p[0], p[1], INS[2] + H, *INS[3:6]], speed=M["approach_speed"])    # straight up out of the hole
    UPG = (wp.get("above") or {}).get("pose") or up(GRASP)       # taught ABOVE
    if (wp.get("above") or {}).get("joints"):
        arm.move_joints(wp["above"]["joints"])                  # taught arm shape at ABOVE (holding the weight)
    arm.move(UPG); arm.move(GRASP, speed=M["approach_speed"])
    grip.stop()
    hand.go(wp["hand_release"]); time.sleep(0.3)
    arm.move(UPG, speed=M["approach_speed"])


# ------------------------------------------------------------------------------------------- main
results = []
grip = None
KEEP_GRIP = False
try:
    hand.stiff()
    grip = GripController(hand, tac, cfg, wp["hand_pinch"])
    grip.apply_current()
    stats = StrategyStats(os.path.join(WS, "data", "grip_strategies.yaml"))
    picker = Picker(arm, hand, grip, cfg, wp, stats=stats, reach=reach)
    if picker.profile and list(picker.profile.get("fingers", ["thumb", "index"])) != list(FINGERS):
        print(f"NOTE: the taught pressure test used {picker.profile.get('fingers', ['thumb', 'index'])}, now squeezing "
              f"with {list(FINGERS)}: closure/pull comparisons with the taught pick are SKIPPED -> re-teach "
              f"(teach.py --from grasp) for a matching profile")
        picker.profile = {k: v for k, v in picker.profile.items() if k == "target_N"}
    if picker.profile and "closure_deg" in picker.profile:
        pf = picker.profile
        print(f"grip profile: target {pf['target_N']} N, closure {pf['closure_deg']['mean']} deg, "
              f"weight pull {pf['lift_dv_N']['mean']} N  (calibrated {pf['calibrated']})")
    else:
        print("NOTE: no grip profile yet -> run scripts/calibrate_grip.py (teaching) for profile checks")
    print(f"grasp strategy order (learned): {stats.order()}")

    ABOVE = (wp.get("above") or {}).get("pose")

    def pick(at=None, exclude=()):
        ok, attempts = picker.pick(list(at or GRASP), exclude=exclude, above=None if at else ABOVE)
        return ok, {"attempts": attempts}

    for i, (dx, dy) in enumerate(offsets):
        if not args.yes:
            r = input(f"\n=== trial {i} offset ({dx:+.1f}, {dy:+.1f}) mm. Weight at pick spot, area clear? "
                      f"[Enter]=go  s=skip  q=quit: ").strip().lower()
            if r == "q":
                break
            if r == "s":
                continue
        log = Log(os.path.join(session, f"trial_{i:02d}.csv"))
        t0 = time.time()
        ERR.clear()
        info = {"trial": i, "offset_mm": [dx, dy], "start_check": go_home()}
        v = see("pick", f"trial_{i:02d}_a_start")
        while v and v["certain"] and v["state"] == "empty":
            input("  CAMERA: the weight is NOT at the pick spot. Put it there, then press Enter...")
            v = see("pick", f"trial_{i:02d}_a_start")
        info["camera_start"] = v
        gripped, pinfo = pick()
        info.update(pinfo)
        info["grip_N"] = round(grip.F, 3)
        lv = getattr(picker, "load_vec", None)
        LOAD["vec"] = np.concatenate([np.asarray(lv[k]) for k in FINGERS]) if lv else None
        info["grip_closure_deg"] = round(grip.u, 2)
        if not gripped:
            grip.stop(); hand.go(wp["hand_release"]); arm.move(ABOVE or up(GRASP), speed=M["approach_speed"])
            info.update(outcome="no_grip", duration_s=round(time.time() - t0, 2))
            print(f"--- trial {i}: no_grip after {G['max_attempts']} attempts: "
                  + "; ".join(a["reason"] for a in pinfo["attempts"]))
            results.append(info); log.close()
            with open(os.path.join(session, f"trial_{i:02d}.json"), "w") as fh:
                json.dump(info, fh, indent=2, default=str)
            continue
        lx, ly = load_learned()
        if lx or ly:
            print(f"  using LEARNED block shift ({lx:+.2f}, {ly:+.2f}) mm from earlier searches")
        info["learned_offset_mm"] = [lx, ly]
        EVENTS.clear()
        info["error_events"] = EVENTS
        x, y, rpy = INS[0] + dx + lx, INS[1] + dy + ly, INS[3:6]
        reach("above_hole", [x, y, INS[2] + H, *rpy])
        # ---- did we REALLY pick it up? pressure says yes; check the camera, and if wrong: go back, try another way
        tried = [a["strategy"] for a in info["attempts"]]
        false_grips = 0
        while True:
            v = see("pick", f"trial_{i:02d}_b_after_pick_{false_grips}")   # arm is away from the pick spot now
            info["camera_after_pick"] = v
            press_ok = picker.carry_ok("moving to the hole")
            if v and v["certain"] and v["state"] == "full":
                print(f"  CAMERA: the weight is STILL at the pick spot -> strategy '{tried[-1]}' fooled the "
                      "pressure checks. Going back to try another way.")
                stats.record(tried[-1], False); false_grips += 1
            elif not press_ok:
                print("  pressure lost while carrying")
                stats.record(tried[-1], False); false_grips += 1
                if v and v["certain"] and v["state"] == "empty":
                    print("  CAMERA: pick spot is empty too -> the weight fell somewhere else. Stopping this trial.")
                    break
            else:
                stats.record(tried[-1], True)
                break
            remaining = [n for n in STRATEGIES if n not in tried]
            if not remaining or false_grips >= G["max_attempts"]:
                break
            grip.stop(); hand.go(wp["hand_release"])
            ok2, pinfo2 = pick(exclude=tried)
            info["attempts"] += pinfo2["attempts"]
            tried = [a["strategy"] for a in info["attempts"]]
            if not ok2:
                break
            reach("above_hole", [x, y, INS[2] + H, *rpy])
        info["false_grips"] = false_grips
        info["strategy"] = tried[-1]
        if not picker.carry_ok("moving to the hole") or (v and v["certain"] and v["state"] == "full"):
            info.update(outcome="false_grip" if false_grips else "dropped", duration_s=round(time.time() - t0, 2))
            grip.stop(); hand.go(wp["hand_release"])
            results.append(info); log.close()
            with open(os.path.join(session, f"trial_{i:02d}.json"), "w") as fh:
                json.dump(info, fh, indent=2, default=str)
            print(f"--- trial {i}: {info['outcome']}. Check where the weight is; put it at the pick spot.")
            continue
        info["grip_carry"] = grip.stats("regulate")
        if grip.mode != "regulate":
            grip.regulate()                                      # keep SQUEEZING during the descent (upright weight)
        base = baseline()                                        # weight HANGING above the hole = support 0
        LAST["sup"] = 0.0
        res, z = guarded_descent(x, y, INS[2] + H, INS[2] - D["push_past_mm"], rpy, base, log, "descent",
                                 verbose=bool(args.probe))
        info["first_contact_z"] = z if res == "jam" else None
        if res == "reached":
            EVENTS.append({"label": "no_contact", "z_vs_end": round(z - INS[2], 2)})
            print("  >> ERROR CLASS: NO_CONTACT  (went to the END depth without touching: perfectly aligned, "
                  "or NO BLOCK under it -> check!)")
        if res in ("reached", "seated"):
            if res == "seated":
                classify(z)
            outcome = "inserted_direct"
            info["seated"] = res == "seated"
        elif res == "tilt":
            classify(z, "tilt")
            outcome = "slipped"
            print(f"  SLIP/TILT: the weight is rotating out of the pinch at z={z:.1f} ({z - INS[2]:+.1f} vs END). "
                  "No spiral; putting it back.")
        elif args.probe:
            outcome = "probe_jam"
        else:
            lab = classify(z)
            arm.move([x, y, z + S["backoff_after_contact_mm"], *rpy], speed=M["insert_speed"])   # stop pressing
            if lab == "obstacle_high":
                outcome = "obstacle_high"
            else:
                r2, extra = recover(x, y, z, rpy, base, log)
                info.update(extra)
                outcome = "recovered" if r2 == "inserted" else r2
                if r2 == "inserted" and extra.get("found_xy"):
                    fx, fy = extra["found_xy"]
                    sx, sy = fx - (INS[0] + dx), fy - (INS[1] + dy)   # shift of the hole vs the taught END
                    save_learned(sx, sy, len(results) + 1)
                    info["hole_shift_mm"] = [round(sx, 2), round(sy, 2)]
                    print(f"  >> hole found {math.hypot(sx, sy):.2f} mm from the taught END "
                          f"(dx {sx:+.2f}, dy {sy:+.2f}); saved -> next run goes straight there")
        grip.trace.clear()
        info["waypoint_err_mm"] = dict(ERR)
        info["error_events"] = list(EVENTS)
        if EVENTS:
            print("  error classification: " + " -> ".join(e["label"] for e in EVENTS))
        info.update(outcome=outcome, final_pose=arm.pose, duration_s=round(time.time() - t0, 2))
        snapshot(f"trial_{i:02d}.png")
        log.close()
        print(f"--- trial {i}: {outcome}  " + json.dumps({k: v for k, v in info.items()
                                                         if k not in ("final_pose",)}, default=str))
        results.append(info)
        with open(os.path.join(session, f"trial_{i:02d}.json"), "w") as f:
            json.dump(info, f, indent=2, default=str)
        if vis is not None and not args.probe and outcome in ("inserted_direct", "recovered") and V["release_check"]:
            at = arm.pose                                       # where the weight went in
            grip.stop(); hand.go(wp["hand_release"]); time.sleep(0.3)
            arm.move(up(at), speed=M["approach_speed"])          # get the hand out of the camera's way
            v = see("hole", f"trial_{i:02d}_c_after_insert")
            info["camera_inserted"] = v
            truth = None if v is None or not v["certain"] else (v["state"] == "full")
            info["truth_inserted"] = truth
            print(f"  GROUND TRUTH: {'IN THE HOLE' if truth else ('NOT in the hole' if truth is False else 'unsure')}")
            with open(os.path.join(session, f"trial_{i:02d}.json"), "w") as f:
                json.dump(info, f, indent=2, default=str)
            if truth is False:
                input("  The weight is not in hole 1. Put it back at the PICK spot, then press Enter...")
                continue
            ok2, _ = picker.pick(list(at), exclude=[n for n in STRATEGIES if n != "taught"])  # no z variations
                                                                # near the block: just the taught grasp
            if not ok2:
                input("  Could not re-grasp from the hole. Put the weight back at the PICK spot, then press Enter...")
                continue
        if args.probe:
            print("probe done. Putting the weight back at the PICK spot.")
            place_back()
            break
        if vis is None and outcome in ("inserted_direct", "recovered") and cfg["trials"].get("after_insert") == "drop":
            # DROP OFF: open thumb + index, leave the weight in the hole, lift straight up, go HOME
            grip.stop(); hand.go(wp["hand_release"]); time.sleep(0.5)
            p = arm.pose
            arm.move([p[0], p[1], INS[2] + H, *p[3:6]], speed=M["insert_speed"] * 2)
            hand.go(HOME.get("hand") or wp["hand_open"]); arm.move_joints(HOME["joints"])
            print("  DROPPED OFF: weight left in hole 1, arm + hand at HOME.")
            if i < len(offsets) - 1:
                input("  Put the weight back at the PICK spot (upright), then press Enter for the next trial...")
            continue
        place_back()
except KeyboardInterrupt:
    arm.api.set_state(4)
    print("\nSTOPPED by Ctrl-C (arm halted; run check_hardware.py --enable-arm before the next run)")
except Exception as e:
    print(f"\nERROR: {e!r}  (arm state={arm.api.state} err={arm.api.error_code})")
finally:
    if results:
        ok = sum(r["outcome"] in ("inserted_direct", "recovered") for r in results)
        print(f"\nSUMMARY: {ok}/{len(results)} inserted (robot's own verdict)  ->  {session}")
        cam = [r for r in results if r.get("truth_inserted") is not None]
        if cam:
            agree = sum(r["truth_inserted"] == (r["outcome"] in ("inserted_direct", "recovered")) for r in cam)
            print(f"CAMERA ground truth: {sum(r['truth_inserted'] for r in cam)}/{len(cam)} really in the hole; "
                  f"robot verdict agreed with the camera in {agree}/{len(cam)}")
        fg = sum(r["outcome"] == "false_grip" for r in results)
        if fg:
            print(f"{fg} grip(s) were lost while carrying (pressure checks had accepted them)")
        with open(os.path.join(session, "summary.json"), "w") as f:
            json.dump({"results": results, "config": cfg, "waypoints_file": args.waypoints}, f, indent=2, default=str)
    if grip:
        grip.stop()
        try:
            grip.force()
            if grip.F >= 0.5:
                input(f"\n!! The hand still HOLDS the weight ({grip.F:.1f} N). Closing the program switches the finger "
                      "motors off.\n   HOLD THE WEIGHT with your hand, then press Enter to let go...")
        except EOFError:                                         # nobody can answer: keep the fingers powered
            KEEP_GRIP = True
            print("!! Still holding the weight and no keyboard: leaving the finger motors ON (weight stays held).")
        except Exception:
            pass
    if zed:
        zed.close()
    tac.close(); arm.close()
    if not KEEP_GRIP:
        hand.close()
