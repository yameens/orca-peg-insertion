# Station handoff: xArm7 + ORCA Hand Touch + ZED 2i (2026-12-08)

## Hardware status (all verified live today)

| Device | Connection | Stable ID / address | Status |
|---|---|---|---|
| UFACTORY **xArm7** (fw v2.5.1, ctrl AC1304, SN XS1305) | Ethernet `enp9s0` | `192.168.1.235` (PC = `192.168.1.11`, nmcli profile `enp9s0`) | Connected, error cleared, **motors enabled**, mode 0, idle |
| **ORCA Hand Touch** motors (17 Dynamixel, IDs 1-17, 1 Mbaud, ID1 = model 1080, 2-17 = XC330 model 1220) | USB from the **board behind the wrist** (FTDI FT232H, built-in U2D2-equivalent) | `/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBEQK0R-if00-port0` (currently `ttyUSB0`) | All 17 respond, **torque OFF**, no HW errors |
| ORCA touch sensors (**Paxini** adapter) | USB from the port on the back of the hand | `/dev/serial/by-id/usb-PaxiniAdapte3_Paxini__Adapter_DEC667754511-if00` (ttyACM*) | Connected, not yet read |
| **ZED 2i** SN **30320822** ("cam1" in notes) | USB 3 (5 Gbps) | factory calib at `/usr/local/zed/settings/SN30320822.conf` | Opens in pyzed (SDK 5.0.7, in `~/handcontrol-venv`), 30/30 frames @ 30 fps 720p |
| Rokoko glove | (unplugged now) | `usb-Rokoko_Electronics_CDC_Communication_Interface_BD5B7DDEDEAD` | **Parked**, see below |

## Gotchas learned today
- **xArm error 1 latches.** After releasing the red E-stop on the control box, the arm stays in state 4 / error 1 until
  `clean_error()` is called (or "Clear error" in UFACTORY Studio at http://192.168.1.235:18333). This is not a wiring fault.
- **If Ethernet shows carrier but no IP**, run `nmcli con up enp9s0`.
- **The ORCA motor bus is NOT the white 4-pin socket on the hand.** Use the USB port on the board behind the wrist.
- **Port name clash:** configs hard-code `/dev/ttyACM0` for tactile and `/dev/ttyUSB1` / `/dev/ttyACM2` for motors
  (`orca_core/.../orcahand-touch/config.yaml`, `hand_control/src/hands/models/orcahand_v2_left/config.yaml`).
  The real names depend on plug order, so **use the `/dev/serial/by-id/...` paths above.**
- **The ZED needs USB 3.** On a USB 2 port it shows up as `/dev/video*` only, and `pyzed` lists no cameras.
- **The ZED is currently mounted sideways** and aimed mostly at the room/whiteboard. The arm and hand are at the frame edge,
  so it needs re-aiming at the workspace.

## Rokoko glove (parked)
- The existing teleop (`rokoko_listener`) expects **Rokoko Studio Custom JSON over UDP :14043**, not USB.
  The glove sends nothing on USB without Studio.
- Studio has no Linux build (the `.exe` in `~/Downloads` can't run here). A Mac with Studio was tried, but
  **"streaming is locked"**, which is likely the plan or account tier. It needs the lab's Rokoko account.
- PC IPs for streaming: `10.34.83.144` (Stanford Wi-Fi) or `100.127.45.113` (Tailscale).

## Software state
- Env: `source ~/Handcontrol/hand_control/activate_env.sh` (ROS 2 Humble + `~/handcontrol-venv`).
- **`hand_control` workspace is NOT built** (no `install/`). Build with:
  `cd ~/Handcontrol/hand_control && python -m colcon build --merge-install` (use venv python).
- Existing teleop: `ros2 launch robot_demos teleop_retargeter.launch.py`. In it, Rokoko drives the ORCA fingers and a
  **SpaceMouse** drives the xArm ("xArm is spacemouse-only"). No SpaceMouse is connected. `tactile_mode` defaults to true.
- Camera hand-tracking alternatives exist: `human_demos/hand_keypoint_node.py`, MediaPipe scripts,
  `hands/scripts/calibrate_zed_charuco.py`, `calibrate_zed_handeye.py` (default xArm IP 192.168.1.235).

## Open decisions / next steps
1. **What the ZED is for:** camera-based hand tracking to replace the glove, or a robot camera for demos/policies.
2. Re-mount and aim the ZED at the workspace, then run ChArUco / hand-eye calibration.
3. Build the `hand_control` workspace.
4. A gentle ORCA hand test (torque on, open/close slowly) plus a live tactile readout. **Ask the user before enabling torque.**
5. Turn this `station/` folder into the single entry point: a config with by-id ports, a `check_hardware.py`, and launch commands.

## Safety
The xArm motors were left **enabled**. Keep the area clear, and remember that the E-stop re-latches error 1.

## Update (later 2026-12-08): failure-correction workspace
- Moved here: this workspace `~/failure_correction_ws` is the station's home (see README.md).
  **The user asked that existing code in ~/Handcontrol NOT be modified.** Import and copy from it only.
- Hand = LEFT ORCA Hand Touch. All 17 motors are inside `orcahand_v2_left/calibration.yaml` limits, so it is
  calibrated, and no calibration sweep is needed. orca_core joint values are in DEGREES.
- Paxini tactile: all 5 fingertips report.
- xArm has NO F/T sensor configured. Jam detection uses tactile + `joints_torque` estimates.
- Status: scripts written and dry-run tested. Teaching and live trials NOT yet run.
