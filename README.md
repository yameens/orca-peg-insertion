# failure_correction_ws

> **Results review (models v1):** https://github.com/yameens/orca-peg-insertion-results · **Videos:** release `videos-v1` · **Checkpoints:** release `models-v1`


Peg-in-hole **failure-correction test** on the xArm7 + left ORCA Hand Touch (+ ZED 2i).
Standalone workspace: it **imports** existing code (`orca_core`, xArm SDK, pyzed from `~/handcontrol-venv`)
and **copies** the hand config/calibration. Nothing in `~/Handcontrol` is modified.

## Current result

**21 of 30 trials successful (70%).**

## Task
- Insert a 100 g weight (25.08 mm body, 6.79 mm knob) into hole 1 of the green block
  (151.65 × 39.82 × 35.96 mm, 5 × 25.40 mm holes). **Clearance: 0.16 mm per side.**
- Hole 1 center = 46.4 mm (1.827 in) from the white marker's top-left corner.
- Fixed (taught) trajectory, a deliberately injected XY offset, jam detection (ORCA fingertip tactile + xArm
  joint-torque estimate; the arm has **no F/T sensor**), and recovery by sliding along a spiral in contact.

## Layout
```
config/station.yaml        all parameters (IPs, by-id ports, geometry, speeds, thresholds, offsets)
config/orca_left/          copy of hand_control/.../orcahand_v2_left config (by-id ports) + calibration
fc/hw.py                   Arm / Hand / Tactile wrappers
scripts/check_hardware.py  read-only status check   (--enable-arm clears a latched E-stop error)
scripts/teach.py           teach hand OPEN/PINCH + arm HOME/GRASP/INSERTED  -> data/waypoints/latest.yaml
scripts/nudge.py           record HOME (current joints) / precisely adjust grasp or inserted (z -1, x 0.5, save)
scripts/grip_test.py       hand-only closed-loop grip test (force consistency, closure, finger deflection)
fc/grip.py                 closed-loop grip force controller (tactile), closure + deflection tracking
fc/vision.py               ZED ground truth: pick-spot / hole-1 regions compared to reference images
scripts/vision_setup.py    one-time: aim camera, draw PICK + HOLE boxes, capture references, live test
scripts/run_trials.py      run trials                                   -> data/trials/<timestamp>/
```

## Run (in a terminal; scripts are interactive)
```bash
cd ~/failure_correction_ws
PY=~/handcontrol-venv/bin/python
$PY scripts/teach.py                          # ONE session: HOME -> GRASP -> pressure test -> END (in hole)
$PY scripts/run_trials.py --probe 0,0         # one aligned run
$PY scripts/run_trials.py                     # all offsets
```
Optional extras: `nudge.py` (fine-tune a pose by mm), `grip_test.py`, `vision_setup.py` + `--zed` (camera
ground truth), `calibrate_grip.py` (multi-force grip profile).

Output per trial: `trial_XX.csv` (z, tactile/torque deltas, events), `trial_XX.json` (outcome, spiral
points, found radius), optional `trial_XX.png` (ZED), and `summary.json`.

Outcomes: `inserted_direct` | `recovered` | `failed` | `probe_jam`.

## Standardization (every trial)
- Starts at HOME in **joint space** (all 7 xArm joints) with the hand OPEN, and verifies arm joints
  within 0.2 deg and hand within 3 deg, else stops.
- Logs the reached-vs-commanded error at each waypoint (`waypoint_err_mm`), and warns above 0.5 mm.
- Grip: closes to 2.0 N, expects 7-22 deg of closure (13 deg measured), and logs force/closure while carrying.

## Grip profile + learned grasp strategies
- `calibrate_grip.py` tries force targets (1.5 to 3 N, lowest first), 3 reps each, camera-checked. The lowest reliable
  target and its "feel" (force, closure, weight pull on lift, finger joints) are saved as `grip_profile`.
- Trials compare each pick with the profile. If it doesn't match, or the camera sees the weight still at the pick spot, the
  robot puts it down and tries another grasp strategy (taught / lower2 / firmer / lower2_firmer / higher2 / lower4).
  Results accumulate in `data/grip_strategies.yaml`, and the best strategies are tried first next time.

## Camera ground truth (--zed with config/vision.yaml)
- Start: the weight must be at the pick spot (asks you to place it if not).
- After picking: the pick spot must look EMPTY, else `false_grip` (the pressure checks were fooled).
- After inserting: release, lift out of view, and check that hole 1 looks FULL -> `truth_inserted`. Then re-grasp from the hole and reset.
- The summary reports the camera truth and how often the robot's verdict agreed with it.

## Safety
- Ctrl-C halts the arm (state 4). Afterwards: `check_hardware.py --enable-arm`.
- Insertion never commands z below `inserted_z - floor_margin_mm`; offsets are capped at `max_offset_mm`.
- Spiral backs off when the load exceeds `abort_*` limits.
- The red E-stop on the control box latches xArm error 1, so clear it with `--enable-arm` after releasing.
- Guarded descent covers the full 45 mm approach at 0.5 mm steps (slow but safe). Once you know the real insertion
  depth, a faster pre-descent can be added.
