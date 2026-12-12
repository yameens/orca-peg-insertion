# Peg-insertion policy (xArm7 + left ORCA Hand Touch)

Action-chunk policy trained by **flow matching** or **diffusion (DDPM/DDIM)** on the teleop demos, with an
**insertion classifier** on the same features.

- **Obs (history 2 @ 10 Hz):** ZED left image (144x256, random crop 128x232) -> ResNet18-GN; proprio (flange pose
  + 6D rotation, arm joints sin/cos, 17 measured hand joints); tactile (363 taxel magnitudes, log-scaled + summed
  force vector).
- **Action (16-step chunk @ 10 Hz):** SpaceMouse-equivalent cartesian velocity (6, /[80 mm/s, 20 deg/s]) + 17 hand
  joint targets.
- **Heads:** phase (pre-grasp / grasped / **INSERTING** / after) + time-to-insertion (s). The holes are hard to see
  from the side camera, so the "it's going in" moment is supervised from proprio + touch.
- **Labels (heuristic, `build_dataset.py`):** insertion = lowest flange point within 4 s before the release (last
  sustained >=2.5 deg drop of the commanded grip). Visually checked: 35/41 land on the block; the 6 without a clean
  release (ep_004, 011, 015, 020, 040, 048) are masked from the classifier loss (`label/valid`).

```bash
python policy/build_dataset.py data/demos/session_20261211_151845 --out data/processed/peg_insert_v1.zarr
python policy/train.py --method flow --gpu 0 --name flow_v1
python policy/train.py --method ddpm --gpu 1 --name ddpm_v1
```
Runs land in `policy/runs/<name>/` (`config.json`, `stats.npz`, `log.csv`, `best.pt`, `last.pt`).
4 episodes are held out for validation (`config.json: val_episodes`).

Not done yet: on-robot rollout node (policy -> /cartesian_velocity_commands + /joint_commands), manual review of
the insertion labels, hand-eye calibration for the moved camera.
