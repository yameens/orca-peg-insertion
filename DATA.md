# Data

Recorded 2026-12-11 with `scripts/demo_recorder.py` (browser recorder) + `scripts/teleop_record.sh`.

| Session | Episodes | Success | Notes |
|---|---|---|---|
| `data/demos/session_20261211_151845` | 68 | 41 | main dataset (current camera angle) |
| `data/demos/session_20261211_150133_OLD_CAMERA_ANGLE` | 5 | 5 | earlier camera angle, not used for training |

Each episode folder: `zed.svo2` (ZED 2i stereo HD720@30, H.265), `joints.npz`, `joint_commands.npz`,
`end_effector.npz`, `cartesian_velocity.npz`, `tactile.npz` (1089 = 363 taxels x xyz), `tactile_forces.npz`
(firmware per-finger resultant; ring/pinky stuck — don't use), `glove.jsonl.gz` (raw Rokoko packets), `meta.json`.
Only `meta.json`, `index.csv` and `session.json` are in git; the rest (~4.6 GB) lives on the robot PC
(`~/failure_correction_ws/data/demos`).

Training dataset: `python policy/build_dataset.py data/demos/session_20261211_151845 --out data/processed/peg_insert_v1.zarr`
(10 Hz, 41 successes, 18,204 steps, 1.1 GB). Insertion labels are heuristic (see `policy/README.md`).
