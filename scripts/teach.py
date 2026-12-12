#!/usr/bin/env python3
"""TEACH: one session, in order. Saves data/waypoints/latest.yaml (+ timestamped copy).

  1. HOME     freedrive: arm at its start pose, fingers at rest (in the air).                   Enter
  2. ABOVE    freedrive: arm just above the weight, WRIST (#1) + OPEN fingers as they should approach. Enter
  3. GRASP    freedrive: arm down, WRIST (#2) + fingers EXACTLY around the weight (pads lightly touching). Enter
  4. PRESSURE TEST right there: arm locks, fingers squeeze to the target force, lift 5 mm to feel the weight.
              PASS/FAIL with numbers. FAIL (or r) -> redo step 3. Afterwards the weight is set back down.
  5. END      default CARRY: the robot picks the weight and keeps holding it (2 N regulated); FREEDRIVE: you guide
              it into hole 1 (fingers 2-3 mm above the block). Enter saves; the hand opens, the weight stays in.
              Needs a correct payload (scripts/payload.py --identify once), else xArm error 37.
              --place: you put the weight in the hole by hand, freedrive the EMPTY hand above it, jog down, `test`
              compares the squeeze with step 3, `done` saves.

Middle / ring / pinky: curled into their GRASP position BEFORE the hand goes down; only thumb + index open/close.

    python scripts/teach.py              # full session
    python scripts/teach.py --from above # restart at a step, keeping the earlier ones: home | above | grasp | end
    python scripts/teach.py --end-only   # = --from end
    python scripts/teach.py --target 2.5 # different squeeze force (N)
"""
import argparse
import datetime as dt
import os
import sys
import time

import numpy as np
import yaml

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.grip import GripController  # noqa: E402
from fc.hw import Arm, Hand, Tactile, load_cfg  # noqa: E402
from fc.waypoints import approach_hand, release_hand  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float, help="squeeze force in N (default: config grip.target_N)")
ap.add_argument("--end-only", action="store_true", help="= --from end")
ap.add_argument("--from", dest="start", choices=["home", "above", "grasp", "end"], default="home",
                help="restart at this step, keeping the earlier steps from the saved file")
ap.add_argument("--place", action="store_true",
                help="step 4 by placing the weight in the hole by hand + jogging (default: CARRY it in freedrive)")
ap.add_argument("--name", default="latest")
args = ap.parse_args()
cfg = load_cfg()
G, M = cfg["grip"], cfg["motion"]
H = M["approach_height_mm"]
if args.target:
    G["target_N"] = args.target
out = os.path.join(WS, "data", "waypoints", f"{args.name}.yaml")
_good = sorted(f for f in os.listdir(os.path.dirname(out)) if f.startswith("good_")) if os.path.isdir(os.path.dirname(out)) else []
PREV_END = ((yaml.safe_load(open(os.path.join(os.path.dirname(out), _good[-1]))) or {}).get("inserted") or {}).get("pose") \
    if _good else None                                           # last known-good END (hole 1), for keyboard jogging


CMD = "cd ~/failure_correction_ws && ~/handcontrol-venv/bin/python scripts/teach.py --from "


def hint(at=None):
    """Spell out how to restart at the current step."""
    k = at or CUR
    print(f"    (not happy? type q, then restart this step with:\n       {CMD}{k} )")


def print_redo():
    print("Redo any part later (earlier steps are kept):")
    for k, what in (("home", "everything"), ("above", "ABOVE onwards"), ("grasp", "GRASP + pressure test + END"),
                    ("end", "only the END")):
        print(f"   {what:28s} {CMD}{k}")


def step(title, msg):
    print(f"\n=== {title}\n    {msg}")
    hint()
    r = input("    [Enter] = record   q = quit: ").strip().lower()
    if r == "q":
        raise SystemExit(f"quit. Restart with:\n   {CMD}{CUR}")


def lifted(p, dz):
    return [p[0], p[1], p[2] + dz, *p[3:6]]


def zero_tactile():
    s = [tac.read() for _ in range(10)]
    return {k: np.mean([x[k] for x in s], 0) for k in GF}


CURL = cfg["hand"].get("curl_others", True)
GF = tuple(G.get("fingers", ("thumb", "index")))                 # squeezing fingers (thumb, index, middle)


def release(wp):
    """Open thumb + index only; others stay curled; keep the GRASP wrist."""
    return release_hand(wp, CURL, GF)


def approach(wp):
    """Open thumb + index (taught ABOVE shape), others already curled like at GRASP."""
    return approach_hand(wp, CURL, GF)


def save(wp):
    wp.setdefault("meta", {}).update(taught=dt.datetime.now().isoformat(timespec="seconds"),
                                     approach_height_mm=H, wrist_deg=wp["hand_pinch"]["wrist"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for path in (out, os.path.join(os.path.dirname(out), dt.datetime.now().strftime("%Y%m%d_%H%M%S.yaml"))):
        with open(path, "w") as f:
            yaml.safe_dump(wp, f, sort_keys=False)


START = "end" if args.end_only else args.start
PREV = yaml.safe_load(open(out)) if os.path.exists(out) else {}
NEED = {"home": [], "above": ["home"], "grasp": ["home", "above", "hand_open"],
        "end": ["home", "above", "grasp", "hand_open", "hand_pinch", "grip_profile"]}[START]
missing = [k for k in NEED if k not in PREV]
if missing:
    sys.exit(f"--from {START} needs these steps saved first: {missing}. Start earlier (e.g. --from home).")
CUR = START

arm = Arm(cfg); arm.enable()
hand = Hand(cfg); tac = Tactile(cfg)
grip = None
free = False


def jog_until_done(prompt):
    """Keyboard jog (base frame) until `done`. x/y/z in mm (max 20), roll/pitch/yaw in deg (max 5)."""
    axes = {"x": 0, "y": 1, "z": 2, "roll": 3, "pitch": 4, "yaw": 5}
    print("      x 5 | y -2 | z -1 | yaw 2 | where | done (save here) | q (quit)")
    while True:
        cmd = input(prompt()).strip().lower().split()
        if not cmd:
            continue
        if cmd[0] in axes and len(cmd) == 2:
            try:
                d = float(cmd[1])
            except ValueError:
                print("    number?"); continue
            lim = 20.0 if axes[cmd[0]] < 3 else 5.0
            d = max(-lim, min(lim, d))
            tgt = list(arm.pose); tgt[axes[cmd[0]]] += d
            arm.move(tgt, speed=M["insert_speed"] if abs(d) <= 2 else M["approach_speed"])
            q = arm.pose
            print(f"    at x={q[0]:.1f} y={q[1]:.1f} z={q[2]:.1f}")
        elif cmd[0] == "where":
            print(f"    pose {[round(v, 2) for v in arm.pose]}")
        elif cmd[0] == "done":
            return
        elif cmd[0] == "q":
            raise SystemExit(f"quit: END not saved (steps 1-4 are). Restart with:\n   {CMD}end")
        else:
            print("    ? x 5 | y -2 | z -1 | yaw 2 | where | done | q")


def set_free(on):
    global free
    if on:
        arm.freedrive(True); free = True
    else:
        arm.freedrive(False); free = False


try:
    # =========================================================================== steps 1-4
    if START != "end":
        wp = dict(PREV) if START != "home" else {}
        hand.limp()
        input("\nTEACH from " + START.upper() + ". The arm goes into FREEDRIVE and the fingers go LIMP. Fingers NOT "
              "touching anything, hands OFF the arm, then Enter...")
        if START == "grasp":
            f0 = zero_tactile()                                  # fingertips free in the air -> zero reference
        set_free(True)
        if START == "home":
            CUR = "home"
            step("1/5 HOME", "Put the arm at its START pose (clear of the weight and block). Shape the fingers "
                             "how they should rest at the start, NOT touching anything.")
            wp["home"] = {"joints": arm.joints[:7], "pose": arm.pose, "hand": hand.get()}
        if START in ("home", "above"):
            CUR = "above"
            step("2/5 ABOVE", "Weight at its PICK spot. Guide the arm to JUST ABOVE the weight (the approach). "
                              "Shape the WRIST + thumb/index OPEN as they should come down (wrist angle #1). "
                              "(Middle/ring/pinky: their curl is taken from GRASP.)")
            wp["above"] = {"pose": arm.pose, "joints": arm.joints[:7]}
            wp["hand_open"] = hand.get()
            print(f"    wrist #1 (above): {wp['hand_open']['wrist']:.1f} deg")
            f0 = zero_tactile()                                  # fingertips free in the air -> zero reference
        CUR = "grasp"
        while True:
            if not free:
                hand.limp(); set_free(True)
            step("3/5 GRASP", "Guide the arm DOWN and shape the WRIST and FINGERS exactly around the weight "
                              "(wrist angle #2), thumb + index pads LIGHTLY touching it. CURL middle/ring/pinky out "
                              "of the way: they will be curled like this BEFORE every descent.")
            wp["grasp"] = {"pose": arm.pose, "joints": arm.joints[:7]}
            wp["hand_pinch"] = hand.get()
            print(f"    wrist #1 (above) {wp['hand_open']['wrist']:.1f} deg -> wrist #2 (grip) "
                  f"{wp['hand_pinch']['wrist']:.1f} deg   | arm moved down "
                  f"{wp['above']['pose'][2] - wp['grasp']['pose'][2]:.1f} mm")
            set_free(False)                                      # arm locks exactly here
            hand.stiff()
            grip = GripController(hand, tac, cfg, wp["hand_pinch"]); grip.apply_current(); grip.f0 = f0
            print(f"\n=== 4/5 PRESSURE TEST: squeezing to {G['target_N']} N ...")
            F = grip.close()
            Fe, u = dict(grip.Ff), grip.u                        # per-finger force (N)
            th = Fe["thumb"]
            each = ", ".join(f"{k} {v:.2f}" for k, v in Fe.items())
            sa, sb = grip.sides()
            grip.hold()
            time.sleep(0.2); grip.force(); v0 = {k: v.copy() for k, v in grip.vec.items()}
            p = arm.pose
            arm.move(lifted(p, G["lift_check_mm"]), speed=M["insert_speed"])
            time.sleep(0.4); grip.force()
            pull = sum(float(np.linalg.norm(grip.vec[k] - v0[k])) for k in v0)
            checks = {
                f"squeeze force ({' + '.join(grip.ctrl)}) {F:.2f} N >= {G['min_N']}": F >= G["min_N"],
                f"both sides pressing: {'+'.join(grip.side_a)} {sa:.2f} N, {'+'.join(grip.side_b)} {sb:.2f} N "
                f"(each >= {G['min_each_N']}; {each})": min(sa, sb) >= G["min_each_N"],
                f"weight pull when lifted {pull:.2f} N >= {G['weight_check_N']}": pull >= G["weight_check_N"],
                f"still gripping after the lift ({grip.F:.2f} N)": grip.F >= 0.5 * G["min_N"],
            }
            for k, ok in checks.items():
                print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
            print(f"    finger closure needed: {u:.1f} deg")
            passed = all(checks.values())
            hint("grasp")
            r = input(f"\n    {'PASSED' if passed else 'FAILED'}.  [Enter] = "
                      f"{'continue' if passed else 'redo GRASP'}   r = redo GRASP   q = quit: ").strip().lower()
            if r == "q":
                raise SystemExit(f"quit. Restart with:\n   {CMD}grasp")
            arm.move(p, speed=M["insert_speed"])                 # set the weight back down where it was
            grip.stop()
            hand.go(release(wp)); time.sleep(0.3)                # open, keeping the grip wrist
            if passed and r != "r":
                wp["grip_profile"] = {
                    "target_N": G["target_N"], "F_N": {"mean": round(F, 3), "std": 0.0},
                    **{f"{k}_N": {"mean": round(v, 3), "std": 0.0} for k, v in Fe.items()}, "fingers": list(GF),
                    "closure_deg": {"mean": round(u, 2), "std": 0.0}, "lift_dv_N": {"mean": round(pull, 3), "std": 0.0},
                    "reps": 1, "calibrated": dt.datetime.now().isoformat(timespec="seconds"), "source": "teach.py"}
                arm.move(wp["above"]["pose"], speed=M["approach_speed"])   # back up to the taught ABOVE
                break
        wp.pop("inserted", None)
        save(wp)                                                 # steps 1-3 are kept even if step 4 is aborted
        print(f"    saved HOME / ABOVE / GRASP / pressure test -> {out}\n"
              f"    (if anything goes wrong from here: {CMD}end )")
    else:
        wp = dict(PREV)
        hand.stiff()
        hand.go(approach(wp))
        f0 = zero_tactile()                                      # hand open in the air
        grip = GripController(hand, tac, cfg, wp["hand_pinch"]); grip.apply_current(); grip.f0 = f0

    # =========================================================================== step 5: END
    CUR = "end"
    GR = wp["grasp"]["pose"]
    pf = wp["grip_profile"]
    if not hand.torque:
        hand.stiff()
    if not args.place:
        # ---- CARRY: pick the weight, hold it, freedrive into the hole
        print("\n=== 5/5 END (carry)")
        hint()
        input("    Weight at the PICK spot. Enter = the robot picks it up and keeps holding it...")
        UP = (wp.get("above") or {}).get("pose") or lifted(GR, H)        # the taught ABOVE pose
        grip.stop()
        print("    -> HOME (taught arm joints + taught HOME fingers)")
        hand.go(wp["home"]["hand"])
        arm.move_joints(wp["home"]["joints"])
        grip.f0 = zero_tactile()                                 # fingers in the air
        print("    -> curl middle/ring/pinky, open thumb+index (wrist #1), then taught ABOVE")
        hand.go(approach(wp))
        if (wp.get("above") or {}).get("joints"):
            arm.move_joints(wp["above"]["joints"])              # EXACT taught arm shape (elbow etc.)
        arm.move(UP)
        print("    -> down to taught GRASP, squeeze")
        arm.move(GR, speed=M["approach_speed"])
        F = grip.close()
        print(f"    gripped: {F:.2f} N ({', '.join(f'{k} {v:.2f}' for k, v in grip.Ff.items())}), "
              f"closure {grip.u:.1f} deg (pick test: {pf['closure_deg']['mean']} deg)")
        if F < G["min_N"]:
            raise SystemExit("grip too weak to carry; check the weight is at the pick spot / redo the full teach")
        grip.regulate()
        print("    -> back up to taught ABOVE, holding")
        arm.move(UP, speed=M["approach_speed"])
        try:                                                     # (payload left as is: it works for empty-hand freedrive)
            input(f"    Holding {grip.F:.2f} N. Take your hands OFF the arm, then press Enter to switch to "
                  f"FREEDRIVE...")
            try:
                set_free(True)
            except RuntimeError as e:                            # xArm refused (error 37): jog by keyboard instead
                print(f"    {e}\n    -> no freedrive. Still HOLDING the weight. Jog it into hole 1 by keyboard.")
                if PREV_END:
                    if input("    Go above the previous END first? [Enter]=yes  n=no: ").strip().lower() != "n":
                        arm.move(lifted(PREV_END, H))
                jog_until_done(lambda: f"[END jog, grip {grip.F:.2f} N] > ")
            if free:
                while True:
                    r = input(f"[END carry, grip {grip.F:.2f} N] FREEDRIVE ON: now guide the weight INTO hole 1, fingers 2-3 mm above "
                              f"the block. [Enter] = save   q = quit: ").strip().lower()
                    if r == "q":
                        raise SystemExit(f"quit: END not saved (steps 1-4 are). Restart with:\n   {CMD}end")
                    if r == "":
                        break
                set_free(False)
        finally:
            pass
        wp["inserted"] = {"pose": arm.pose, "joints": arm.joints[:7], "method": "carry",
                          "grip_at_end_N": round(grip.F, 3)}
        grip.stop()
        hand.go(release(wp))                                     # let go: the weight stays in the hole
        arm.move(lifted(arm.pose, H), speed=M["approach_speed"])
        save(wp)
        i = wp["inserted"]["pose"]
        print(f"\nSAVED {out}\n  inserted xyz=({i[0]:.1f}, {i[1]:.1f}, {i[2]:.1f}) (carried, grip at end "
              f"{wp['inserted']['grip_at_end_N']} N). Put the weight back at the PICK spot before trials.")
        print_redo()
        raise SystemExit(0)
    hand.go(release(wp))                                         # open fingers, grasp wrist
    input("\n=== 5/5 END\n    Put the weight UPRIGHT and FULLY into hole 1 by hand. Enter = FREEDRIVE "
          "(empty hand, fingers stay OPEN). Hands OFF the arm while it switches...")
    tested = None
    while True:
        set_free(True)
        step("5/5 END", "Guide the hand YOURSELF down around the weight in the hole: open fingers around it at the "
                        "same spot as at the pick, fingers 2-3 mm above the block. Enter = lock + squeeze test")
        set_free(False)                                          # arm locks exactly where you left it
        F = grip.close()
        th, u = grip.Ff["thumb"], grip.u
        du = u - pf["closure_deg"]["mean"]
        bal, bal0 = th / max(F, 1e-6), pf["thumb_N"]["mean"] / max(pf["F_N"]["mean"], 1e-6)
        ok_u, ok_b = abs(du) <= 3.0, abs(bal - bal0) <= 0.2
        print(f"    squeeze {F:.2f} N ({', '.join(f'{k} {v:.2f}' for k, v in grip.Ff.items())})")
        print(f"    closure {u:.1f} deg vs pick {pf['closure_deg']['mean']:.1f}  -> "
              f"{'OK' if ok_u else ('fingers close MORE than at the pick: hand too high / not around the body' if du > 0 else 'fingers close LESS: hand too low / off-center')}")
        print(f"    thumb share {bal:.0%} vs pick {bal0:.0%}  -> {'OK' if ok_b else 'off-center'}")
        tested = ok_u and ok_b
        grip.stop(); hand.go(release(wp)); time.sleep(0.3)      # open again (weight stays in the hole)
        r = input(f"    {'MATCHES the pick.' if tested else 'Does NOT match the pick.'}  [Enter] = save this END   "
                  f"r = guide again   q = quit: ").strip().lower()
        if r == "q":
            raise SystemExit(f"quit: END not saved (steps 1-4 are). Restart with:\n   {CMD}end")
        if r != "r":
            break
    wp["inserted"] = {"pose": arm.pose, "joints": arm.joints[:7], "test_matched": tested}
    grip.stop()
    hand.go(release(wp))                                         # let go: the weight stays in the hole
    arm.move(lifted(arm.pose, H), speed=M["approach_speed"])
    save(wp)
    g, i = wp["grasp"]["pose"], wp["inserted"]["pose"]
    print(f"\nSAVED {out}\n  grasp    xyz=({g[0]:.1f}, {g[1]:.1f}, {g[2]:.1f})\n"
          f"  inserted xyz=({i[0]:.1f}, {i[1]:.1f}, {i[2]:.1f})   (END test matched the pick: {tested})\n"
          f"  wrist {wp['hand_pinch']['wrist']:.1f} deg | squeeze {pf['target_N']} N | closure "
          f"{pf['closure_deg']['mean']} deg | weight pull {pf['lift_dv_N']['mean']} N")
    print("Put the weight back at the PICK spot before running trials.")
    print_redo()
except (Exception, KeyboardInterrupt) as e:
    print(f"\n!! stopped during step {CUR.upper()}: {e!r}\n   Earlier steps are kept if they were saved. Resume with:\n"
          f"     {CMD}{CUR}")
    raise
finally:
    if free:
        try:
            arm.freedrive(False)
        except Exception:
            pass
    keep = False
    if grip:
        grip.stop()
        try:
            grip.force()
            if grip.F >= 0.5:
                input(f"\n!! The hand still HOLDS the weight ({grip.F:.1f} N). Closing switches the finger motors off.\n"
                      "   HOLD THE WEIGHT with your hand, then press Enter to let go...")
        except EOFError:
            keep = True
        except Exception:
            pass
    tac.close(); arm.close()
    if not keep:
        hand.close()
