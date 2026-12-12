#!/usr/bin/env python3
"""Browser-driven teleop demo recorder (xArm7 + left ORCA Hand Touch + Rokoko glove + ZED 2i).

    scripts/teleop_record.sh            # terminal 1: teleop, Rokoko listener on :14044 (behind this gate)
    scripts/demo_recorder.sh            # terminal 2: this app -> opens http://localhost:8090

Flow per episode:
    IDLE      glove GATED OFF, hand held at the reset pose, nothing recorded
    START     -> 3 s countdown: the glove gate opens (hand follows your glove again), recording not yet on
    RECORDING everything below is recorded
    SUCCESS / FAIL -> episode saved with that label;  DISCARD -> episode deleted
              -> glove gated off, hand ramps to the reset pose, back to IDLE.  The ARM is never moved by this
                 app: drive it back to the start with the SpaceMouse.

Glove gate: Rokoko Studio streams to this PC :14043 -> this app -> 127.0.0.1:14044 (rokoko_listener) while
the gate is open. While it is closed the retargeter gets no packets, so it stops publishing /joint_commands
and this app owns the hand (it publishes the reset pose on /joint_commands).

Episode folder (same files the Handcontrol robot pipeline reads, frame_*.npz come from export_demos.py):
    data/demos/<session>/ep_NNN/
        zed.svo2               stereo HD720 @30 (H.265)        zed_frames.npz  (svo idx -> monotonic t)
        joints.npz             /joint_states  (arm 7 rad + hand 17)   joint_commands.npz  /joint_commands
        end_effector.npz       /end_effector pose [x y z qx qy qz qw] (m, base_link)
        cartesian_velocity.npz /cartesian_velocity_commands (SpaceMouse arm action)
        tactile.npz            /tactile_taxels (1089)    tactile_forces.npz /tactile_forces (5x3)
        glove.jsonl.gz         raw Rokoko JSON packets (t_mono \t json)
        meta.json              outcome, timing, counts, ZED intrinsics (fx0.. baseline), tactile era
    data/demos/<session>/index.csv  one row per kept episode
All timestamps are time.monotonic() of this process.
"""
import argparse
import csv
import datetime as dt
import gzip
import json
import os
import shutil
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
from fc.xarm_kin import check as kin_check  # noqa: E402
RESET_POSE_FILE = os.path.join(WS, 'config', 'demo_reset_pose.yaml')
ZED_SERIAL = 30320822
HAND_JOINTS = [
    'left_wrist',
    'left_thumb_cmc', 'left_thumb_abd', 'left_thumb_mcp', 'left_thumb_dip',
    'left_index_abd', 'left_index_mcp', 'left_index_pip',
    'left_middle_abd', 'left_middle_mcp', 'left_middle_pip',
    'left_ring_abd', 'left_ring_mcp', 'left_ring_pip',
    'left_pinky_abd', 'left_pinky_mcp', 'left_pinky_pip',
]
COUNTDOWN_S = 3.0
RESET_RAMP_S = 1.5


# ─────────────────────────── glove UDP gate ───────────────────────────
class GloveGate(threading.Thread):
    def __init__(self, listen_port, forward_port):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('0.0.0.0', listen_port))
        self.sock.settimeout(0.5)
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.fwd = ('127.0.0.1', forward_port)
        self.open = False
        self.last_rx = 0.0
        self.last_has_actor = False
        self.n_rx = 0
        self.record = None              # list to append (t, bytes) to while recording

    def run(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            t = time.monotonic()
            self.n_rx += 1
            self.last_rx = t
            if self.n_rx % 15 == 1:                       # cheap check that Studio sends an actor
                self.last_has_actor = b'"actors":[]' not in data[:400]
            rec = self.record
            if rec is not None:
                rec.append((t, data))
            if self.open:
                self.out.sendto(data, self.fwd)


# ─────────────────────────── ZED (SVO recording) ───────────────────────────
class ZedCam(threading.Thread):
    def __init__(self, serial):
        super().__init__(daemon=True)
        self.serial = serial
        self.ok = False
        self.error = ''
        self.calib = None
        self.preview_jpg = None
        self.fps = 0.0
        self._lock = threading.Lock()
        self._want = None               # ('start', path) | ('stop',)
        self._done = threading.Event()
        self.rec_path = None
        self.rec_ts = []                # monotonic t per recorded frame
        self.running = True

    def start_rec(self, path):
        self._done.clear(); self._want = ('start', path); self._done.wait(5.0)

    def stop_rec(self):
        self._done.clear(); self._want = ('stop',); self._done.wait(5.0)
        ts, self.rec_ts = self.rec_ts, []
        return ts

    def run(self):
        try:
            import pyzed.sl as sl
        except Exception as e:          # noqa: BLE001
            self.error = f'pyzed import failed: {e}'; return
        z = sl.Camera()
        ip = sl.InitParameters()
        ip.camera_resolution = sl.RESOLUTION.HD720
        ip.camera_fps = 30
        ip.depth_mode = sl.DEPTH_MODE.NONE
        ip.coordinate_units = sl.UNIT.METER
        ip.set_from_serial_number(int(self.serial))
        for attempt in range(1, 21):                    # the previous owner may still be releasing it
            err = z.open(ip)
            if err == sl.ERROR_CODE.SUCCESS:
                self.error = ''; break
            self.error = f'ZED open failed: {err} (attempt {attempt}/20, retrying)'
            z.close(); time.sleep(3.0)
        else:
            self.error = f'ZED open failed: {err} (USB 3? another program using it?)'; return
        c = z.get_camera_information().camera_configuration.calibration_parameters
        b = c.get_camera_baseline(); b = b / 1000.0 if b > 1.0 else b
        self.calib = {'fx0': c.left_cam.fx, 'fy0': c.left_cam.fy, 'cx0': c.left_cam.cx,
                      'cy0': c.left_cam.cy, 'baseline': float(b)}
        self.ok = True
        mat = sl.Mat()
        recording = False
        n, t_fps = 0, time.monotonic()
        while self.running:
            w = self._want
            if w is not None:
                self._want = None
                if w[0] == 'start':
                    rp = sl.RecordingParameters(w[1], sl.SVO_COMPRESSION_MODE.H265)
                    e = z.enable_recording(rp)
                    recording = e == sl.ERROR_CODE.SUCCESS
                    if not recording:
                        self.error = f'SVO record failed: {e}'
                    self.rec_ts = []
                elif recording:
                    z.disable_recording(); recording = False
                self._done.set()
            if z.grab() != sl.ERROR_CODE.SUCCESS:
                time.sleep(0.005); continue
            t = time.monotonic()
            if recording:
                self.rec_ts.append(t)
            n += 1
            if n % 3 == 0:                              # ~10 Hz browser preview
                z.retrieve_image(mat, sl.VIEW.LEFT)
                img = mat.get_data()[:, :, :3]
                img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self.preview_jpg = jpg.tobytes()
            if t - t_fps >= 2.0:
                self.fps = n / (t - t_fps); n, t_fps = 0, t
        if recording:
            z.disable_recording()
        z.close()


# ─────────────────────────── ROS side ───────────────────────────
class RosSide:
    def __init__(self):
        rclpy.init()
        self.node = Node('demo_recorder')
        self.lock = threading.Lock()
        self.recording = False
        self.streams = self._empty()
        self.last_cmd = None            # latest hand command dict (from anyone)
        self.last_hand = None           # latest measured hand dict
        self.last_ee = None
        self.last_arm = None            # latest arm joints (rad)
        self.last_rx = {}
        n = self.node
        n.create_subscription(JointState, '/joint_states', self._js, 50)
        n.create_subscription(JointState, '/joint_commands', self._cmd, 50)
        n.create_subscription(PoseStamped, '/end_effector', self._ee, 50)
        n.create_subscription(Float64MultiArray, '/cartesian_velocity_commands', self._cart, 50)
        n.create_subscription(Float64MultiArray, '/tactile_taxels', self._tac, 50)
        n.create_subscription(Float64MultiArray, '/tactile_forces', self._tacf, 50)
        self.cmd_pub = n.create_publisher(JointState, '/joint_commands', 10)
        self._own_pub = 0               # count of our own publishes (ignored in the cmd stream)
        threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()

    @staticmethod
    def _empty():
        return {k: [] for k in ('joints', 'cmd', 'ee', 'cart', 'tac', 'tacf')}

    def _mark(self, k):
        self.last_rx[k] = time.monotonic()

    def _js(self, m):
        t = time.monotonic(); self._mark('joint_states')
        if m.name and m.name[0].startswith('left_'):
            self.last_hand = dict(zip(m.name, m.position))
        elif m.name and m.name[0] == 'joint1' and len(m.position) >= 7:
            self.last_arm = list(m.position[:7])
        with self.lock:
            if self.recording:
                self.streams['joints'].append((t, list(m.name), list(m.position)))

    def _cmd(self, m):
        t = time.monotonic(); self._mark('joint_commands')
        self.last_cmd = dict(zip(m.name, m.position))
        with self.lock:
            if self.recording:
                self.streams['cmd'].append((t, list(m.name), list(m.position)))

    def _ee(self, m):
        t = time.monotonic(); self._mark('end_effector')
        p, o = m.pose.position, m.pose.orientation
        self.last_ee = [p.x, p.y, p.z, o.x, o.y, o.z, o.w]
        with self.lock:
            if self.recording:
                self.streams['ee'].append((t, self.last_ee))

    def _cart(self, m):
        t = time.monotonic(); self._mark('cartesian_velocity')
        with self.lock:
            if self.recording:
                self.streams['cart'].append((t, list(m.data)))

    def _tac(self, m):
        t = time.monotonic(); self._mark('tactile')
        with self.lock:
            if self.recording:
                self.streams['tac'].append((t, np.asarray(m.data, np.float32)))

    def _tacf(self, m):
        t = time.monotonic(); self._mark('tactile_forces')
        with self.lock:
            if self.recording:
                self.streams['tacf'].append((t, np.asarray(m.data, np.float32)))

    def start(self):
        with self.lock:
            self.streams = self._empty(); self.recording = True

    def stop(self):
        with self.lock:
            self.recording = False
            s, self.streams = self.streams, self._empty()
        return s

    def publish_hand(self, pose: dict):
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(HAND_JOINTS)
        msg.position = [float(pose[j]) for j in HAND_JOINTS]
        self.cmd_pub.publish(msg)


def write_streams(d, s):
    def joints(path, st):
        np.savez(path, ts=np.array([x[0] for x in st], np.float64),
                 names=np.array([x[1] for x in st], dtype=object),
                 positions=np.array([x[2] for x in st], dtype=object))
    joints(os.path.join(d, 'joints.npz'), s['joints'])
    joints(os.path.join(d, 'joint_commands.npz'), s['cmd'])
    np.savez(os.path.join(d, 'end_effector.npz'), ts=np.array([x[0] for x in s['ee']], np.float64),
             pose=np.array([x[1] for x in s['ee']], np.float32) if s['ee'] else np.zeros((0, 7), np.float32))
    np.savez(os.path.join(d, 'ee_target.npz'), ts=np.zeros(0), pose=np.zeros((0, 7), np.float32))
    np.savez(os.path.join(d, 'cartesian_velocity.npz'), ts=np.array([x[0] for x in s['cart']], np.float64),
             vel=np.array([x[1] for x in s['cart']], np.float32) if s['cart'] else np.zeros((0, 6), np.float32))
    np.savez(os.path.join(d, 'tactile.npz'), ts=np.array([x[0] for x in s['tac']], np.float64),
             forces=np.stack([x[1] for x in s['tac']]) if s['tac'] else np.zeros((0, 1089), np.float32))
    np.savez(os.path.join(d, 'tactile_forces.npz'), ts=np.array([x[0] for x in s['tacf']], np.float64),
             forces=np.stack([x[1] for x in s['tacf']]) if s['tacf'] else np.zeros((0, 15), np.float32))
    return {k: len(v) for k, v in s.items()}


# ─────────────────────────── xArm link (freedrive / back to teleop buttons) ───────────────────────────
class ArmLink(threading.Thread):
    """Own SDK connection: polls state/mode/error for the UI and switches freedrive (mode 2) <-> SpaceMouse
    cartesian velocity (mode 5). Never commands motion."""
    def __init__(self, ip):
        super().__init__(daemon=True)
        self.ip, self.arm, self.note = ip, None, ''
        self.lock = threading.Lock()

    def run(self):
        while True:
            if self.arm is None:
                try:
                    from xarm.wrapper import XArmAPI
                    self.arm = XArmAPI(self.ip); time.sleep(1.5); self.note = ''
                except Exception as e:  # noqa: BLE001
                    self.note = str(e); self.arm = None
            time.sleep(1.0)

    def status(self):
        a = self.arm
        if a is None or not a.connected:
            return {'connected': False, 'note': self.note}
        err = a.error_code
        txt = ''
        if err:
            try:
                from xarm.core.config.x_code import ControllerError
                txt = ControllerError(err).title['en']
            except Exception:           # noqa: BLE001
                txt = ''
        return {'connected': True, 'mode': a.mode, 'state': a.state, 'error': err, 'error_text': txt,
                'resetting': getattr(self, 'resetting', False), 'note': getattr(self, 'reset_note', '')}

    def _switch(self, mode):
        a = self.arm
        if a is None:
            return 'Arm not connected.'
        with self.lock:
            a.clean_error(); a.clean_warn(); time.sleep(0.3)
            a.motion_enable(True); time.sleep(0.3)
            a.set_mode(mode); time.sleep(0.3)
            a.set_state(0); time.sleep(0.8)
            return a.mode, a.state, a.error_code

    # ── hold-to-run reset to the safe pose ──────────────────────────────────────────
    SAFE_FILE = os.path.join(WS, 'config', 'arm_safe_pose.yaml')
    SAFE_DEFAULT = [106.1, -37.1, 218.9, 74.2, 235.4, 48.2, 166.9]   # 2026-12-11 teleop start, wide margins
    RESET_SPEED = 15.0            # deg/s joint speed (slow)
    RESET_ACC = 60.0
    GROUPS = {'shoulder': [1, 3], 'roll': [0, 2], 'wrist': [4, 5, 6]}

    def safe_pose(self):
        try:
            with open(self.SAFE_FILE) as f:
                return [float(x) for x in yaml.safe_load(f)['joints_deg']]
        except Exception:               # noqa: BLE001
            return list(self.SAFE_DEFAULT)

    def save_safe_pose(self, kin):
        a = self.arm
        if a is None:
            return 'Arm not connected.'
        if not kin or kin.get('level', 2) != 0:
            return 'Only a green (ARM OK) pose can be saved as the safe pose.'
        q = [round(float(x), 2) for x in a.angles[:7]]
        with open(self.SAFE_FILE, 'w') as f:
            yaml.safe_dump({'saved': dt.datetime.now().isoformat(timespec='seconds'), 'joints_deg': q}, f)
        return f'Safe pose saved: {q}'

    def _plan(self, q0, q1):
        """Pick the joint-group order (shoulder / roll / wrist, each moved alone) whose path stays highest."""
        import itertools
        from fc.xarm_kin import frame_points
        best = None
        for order in itertools.permutations(self.GROUPS):
            q, wps, zmin = np.array(q0, float), [], 9.0
            for g in order:
                n = q.copy(); n[self.GROUPS[g]] = np.asarray(q1)[self.GROUPS[g]]
                if np.abs(n - q).max() > 0.2:
                    for s_ in np.linspace(0, 1, 25):
                        zmin = min(zmin, frame_points(np.radians(q + s_ * (n - q)))[-1, 2])
                    wps.append(n)
                q = n
            if best is None or zmin > best[0]:
                best = (zmin, wps, order)
        return best

    def reset_start(self):
        a = self.arm
        if a is None:
            return 'Arm not connected.'
        with self.lock:
            if getattr(self, 'resetting', False):
                self.hb = time.monotonic(); return 'Moving...'
            q0 = [float(x) for x in a.angles[:7]]
            q1 = self.safe_pose()
            from fc.xarm_kin import frame_points
            z0 = frame_points(np.radians(q0))[-1, 2]; z1 = frame_points(np.radians(q1))[-1, 2]
            zmin, wps, order = self._plan(q0, q1)
            if not wps:
                a.set_mode(5); a.set_state(0)
                return 'Already at the safe pose. Teleop on.'
            floor = min(z0, z1) - 0.03
            if zmin < floor:
                return (f'Refused: the safest path would dip the flange to {zmin * 100:.0f} cm '
                        f'(start {z0 * 100:.0f}, end {z1 * 100:.0f}). Freedrive it up a bit first.')
            a.clean_error(); a.clean_warn(); time.sleep(0.3)
            a.motion_enable(True); time.sleep(0.3)
            a.set_mode(0); time.sleep(0.2); a.set_state(0); time.sleep(0.4)
            self.resetting, self.hb, self.reset_wps = True, time.monotonic(), [w.tolist() for w in wps]
            self.reset_note = f'Moving to safe pose: {" -> ".join(order)} (lowest flange {zmin * 100:.0f} cm)'
        threading.Thread(target=self._reset_loop, daemon=True).start()
        return self.reset_note

    def reset_hb(self):
        self.hb = time.monotonic()
        return 'ok'

    def reset_stop(self):
        self.hb = 0.0
        return 'Released.'

    def _halt(self):
        a = self.arm
        try:
            a.set_state(4); time.sleep(0.3); a.set_state(0)
        except Exception:               # noqa: BLE001
            pass

    def _reset_loop(self):
        a = self.arm
        msg = ''
        try:
            for wp in self.reset_wps:
                a.set_servo_angle(angle=wp, speed=self.RESET_SPEED, mvacc=self.RESET_ACC, wait=False)
                while True:
                    time.sleep(0.03)
                    if time.monotonic() - self.hb > 0.35:          # button released / page closed -> stop
                        self._halt(); msg = 'Released: arm stopped. Hold RESET again to continue.'; return
                    if a.error_code:
                        msg = f'Arm error {a.error_code} during reset: stopped.'; return
                    if np.abs(np.array(a.angles[:7]) - np.array(wp)).max() < 0.3:
                        break
            time.sleep(0.3)
            a.set_mode(5); time.sleep(0.2); a.set_state(0)
            msg = 'At the safe pose. SpaceMouse teleop is back on.'
        finally:
            self.reset_note = msg
            self.resetting = False

    def freedrive(self):
        r = self._switch(2)
        if isinstance(r, str):
            return r
        return f'Freedrive ON (mode {r[0]}, error {r[2]}). Hold the arm and move it by hand.' if r[0] == 2 else f'Freedrive failed: mode {r[0]} error {r[2]}'

    def teleop(self):
        r = self._switch(5)
        if isinstance(r, str):
            return r
        return f'Back to SpaceMouse teleop (mode {r[0]}, error {r[2]}).' if r[0] == 5 and not r[2] else f'Teleop switch: mode {r[0]} error {r[2]}'



# ─────────────────────────── episode state machine ───────────────────────────
class Recorder:
    def __init__(self, args):
        self.args = args
        self.session = args.session or dt.datetime.now().strftime('session_%Y%m%d_%H%M%S')
        self.root = os.path.join(WS, 'data', 'demos', self.session)
        os.makedirs(self.root, exist_ok=True)
        self.target = args.target
        self.task = args.task
        self.ros = RosSide()
        self.gate = GloveGate(args.glove_port, args.listener_port); self.gate.start()
        self.zed = ZedCam(ZED_SERIAL); self.zed.start()
        self.arm = ArmLink(args.xarm_ip); self.arm.start()
        self.reset_pose = self._load_reset_pose()
        self.state = 'IDLE'
        self.msg = 'Ready. Drive the arm to the start pose, then press START.'
        self.t_state = time.monotonic()
        self.ep_dir = None
        self.lock = threading.Lock()
        self.counts = self._scan_counts()
        self.hold_until = time.monotonic() + 3.0         # startup: ramp (not jump) from the glove pose
        threading.Timer(0.8, self._ramp_to_reset).start()
        threading.Thread(target=self._idle_hold_loop, daemon=True).start()
        self._write_session_json()

    # persistence ----------------------------------------------------------
    def _load_reset_pose(self):
        try:
            with open(RESET_POSE_FILE) as f:
                p = yaml.safe_load(f)['joint_commands_rad']
            return {j: float(p[j]) for j in HAND_JOINTS}
        except Exception:               # noqa: BLE001
            return None

    def _scan_counts(self):
        c = {'success': 0, 'fail': 0, 'next': 1}
        idx = os.path.join(self.root, 'index.csv')
        if os.path.exists(idx):
            for r in csv.DictReader(open(idx)):
                c[r['outcome']] = c.get(r['outcome'], 0) + 1
                c['next'] = max(c['next'], int(r['episode']) + 1)
        return c

    def _write_session_json(self):
        info = {'session': self.session, 'task': self.task, 'target_successes': self.target,
                'created': dt.datetime.now().isoformat(timespec='seconds'),
                'robot': 'xArm7 (192.168.1.235) + left ORCA Hand Touch', 'arm_teleop': 'SpaceMouse cartesian velocity',
                'hand_teleop': 'Rokoko glove -> orca_retargeting (legacy, correction ON)',
                'camera': {'model': 'ZED 2i', 'serial': ZED_SERIAL, 'resolution': 'HD720', 'fps': 30},
                'reset_pose_file': RESET_POSE_FILE}
        p = os.path.join(self.root, 'session.json')
        if not os.path.exists(p):
            json.dump(info, open(p, 'w'), indent=2)

    # hand reset -------------------------------------------------------------
    def _idle_hold_loop(self):
        """While the gate is closed, keep re-publishing the reset pose (10 Hz) so the hand stays put."""
        while True:
            time.sleep(0.1)
            if self.state == 'IDLE' and not self.gate.open and self.reset_pose and time.monotonic() > self.hold_until:
                self.ros.publish_hand(self.reset_pose)

    def _ramp_to_reset(self):
        if not self.reset_pose:
            return
        start = dict(self.ros.last_cmd or self.ros.last_hand or self.reset_pose)
        start = {j: start.get(j, self.reset_pose[j]) for j in HAND_JOINTS}
        steps = int(RESET_RAMP_S * 30)
        self.hold_until = time.monotonic() + RESET_RAMP_S + 0.2
        for i in range(1, steps + 1):
            a = i / steps
            a = a * a * (3 - 2 * a)                     # smoothstep
            self.ros.publish_hand({j: start[j] + a * (self.reset_pose[j] - start[j]) for j in HAND_JOINTS})
            time.sleep(1 / 30)

    # actions -----------------------------------------------------------------
    def set_reset_pose(self):
        if self.state != 'IDLE' or not self.gate.open:
            return 'Press "Glove live" first, hold the hand pose you want, then press "Save reset pose".'
        if not self.ros.last_cmd:
            return 'No /joint_commands seen yet: is the glove streaming?'
        pose = {j: float(self.ros.last_cmd[j]) for j in HAND_JOINTS}
        with open(RESET_POSE_FILE, 'w') as f:
            yaml.safe_dump({'saved': dt.datetime.now().isoformat(timespec='seconds'),
                            'note': '/joint_commands space (rad), captured from the glove',
                            'joint_commands_rad': pose}, f, sort_keys=False)
        self.reset_pose = pose
        return 'Reset pose saved.'

    def glove_live(self, on):
        if self.state != 'IDLE':
            return 'Only in IDLE.'
        self.gate.open = bool(on)
        if not on:
            threading.Thread(target=self._ramp_to_reset, daemon=True).start()
            return 'Glove off: hand going to the reset pose.'
        return 'Glove live: the hand follows the glove (not recording).'

    def start(self):
        with self.lock:
            if self.state != 'IDLE':
                return 'Already running.'
            if not self.reset_pose:
                return 'Set a reset pose first (Glove live -> hold an open hand -> Save reset pose).'
            if not self.zed.ok:
                return f'Camera not ready: {self.zed.error or "opening..."}'
            self.state, self.t_state = 'COUNTDOWN', time.monotonic()
            self.gate.open = True
        threading.Thread(target=self._countdown, daemon=True).start()
        return 'Starting...'

    def _countdown(self):
        time.sleep(COUNTDOWN_S)
        with self.lock:
            if self.state != 'COUNTDOWN':
                return
            n = self.counts['next']
            self.ep_dir = os.path.join(self.root, f'ep_{n:03d}')
            os.makedirs(self.ep_dir, exist_ok=True)
            self.glove_buf = []
            self.gate.record = self.glove_buf
            self.zed.start_rec(os.path.join(self.ep_dir, 'zed.svo2'))   # SVO start stalls ~0.3 s: do it first
            self.ros.start()
            self.t_rec = time.monotonic()
            self.t_rec_wall = dt.datetime.now().isoformat(timespec='seconds')
            self.state, self.t_state = 'RECORDING', time.monotonic()
            self.msg = f'Recording episode {n}.'

    def finish(self, outcome):
        with self.lock:
            if self.state == 'COUNTDOWN':
                self.state = 'IDLE'; self.gate.open = False
                threading.Thread(target=self._ramp_to_reset, daemon=True).start()
                return 'Cancelled.'
            if self.state != 'RECORDING':
                return 'Not recording.'
            self.state = 'SAVING'
        t_end = time.monotonic()
        self.gate.open = False
        self.gate.record = None
        streams = self.ros.stop()                       # stop streams before the (stalling) SVO close
        zts = self.zed.stop_rec()
        threading.Thread(target=self._ramp_to_reset, daemon=True).start()
        d, n = self.ep_dir, self.counts['next']
        dur = t_end - self.t_rec
        if outcome == 'discard':
            shutil.rmtree(d, ignore_errors=True)
            self.msg = f'Episode {n} discarded.'
        else:
            np.savez(os.path.join(d, 'zed_frames.npz'), t=np.array(zts, np.float64))
            cnt = write_streams(d, streams)
            with gzip.open(os.path.join(d, 'glove.jsonl.gz'), 'wt') as f:
                for t, data in self.glove_buf:
                    f.write(f'{t:.6f}\t{data.decode("utf-8", "replace")}\n')
            meta = {**(self.zed.calib or {}), 'resolution': 'HD720', 'fps': 30, 'serial0': ZED_SERIAL,
                    'serial1': None, 'cam1': None, 'camera_format': 'svo2 (run export_demos.py for frame_*.npz)',
                    'tactile_era': 'norm', 'tactile_zero_on_start': True,
                    'episode': n, 'outcome': outcome, 'task': self.task, 'session': self.session,
                    'start_wall': self.t_rec_wall, 't_start_mono': self.t_rec, 't_end_mono': t_end,
                    'duration_s': round(dur, 2), 'n_zed_frames': len(zts), 'n_glove_packets': len(self.glove_buf),
                    'counts': cnt, 'reset_pose': self.reset_pose, 'arm_action': 'cartesian_velocity.npz',
                    'hand_action': 'joint_commands.npz'}
            try:
                sys.path.insert(0, os.path.expanduser('~/Handcontrol/hand_control/src/hands'))
                from hands.robot_profiles import snapshot_calibration
                meta['calibration_snapshot'] = snapshot_calibration(d)
            except Exception as e:      # noqa: BLE001
                meta['calibration_snapshot'] = f'failed: {e}'
            json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=2)
            idx = os.path.join(self.root, 'index.csv')
            new = not os.path.exists(idx)
            with open(idx, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['episode', 'dir', 'outcome', 'start', 'duration_s', 'zed_frames', 'joint_msgs',
                                'tactile_msgs', 'glove_packets'])
                w.writerow([n, os.path.basename(d), outcome, self.t_rec_wall, f'{dur:.2f}', len(zts),
                            cnt['joints'], cnt['tac'], len(self.glove_buf)])
            self.counts[outcome] += 1
            self.counts['next'] = n + 1
            warn = '' if len(zts) > 10 * dur else '  WARNING: few camera frames!'
            self.msg = f'Episode {n} saved as {outcome.upper()} ({dur:.1f} s, {len(zts)} frames).{warn}'
        self.glove_buf = []
        with self.lock:
            self.state, self.t_state = 'IDLE', time.monotonic()
        return self.msg

    def status(self):
        now = time.monotonic()
        lr = self.ros.last_rx
        def age(k):
            return round(now - lr[k], 1) if k in lr else None
        kin = None
        if self.ros.last_arm is not None:
            try:
                kin = kin_check(np.degrees(self.ros.last_arm))
            except Exception as e:      # noqa: BLE001
                kin = {'level': 0, 'text': f'kin check failed: {e}'}
        st = {'state': self.state, 'kin': kin, 'msg': self.msg, 'session': self.session, 'root': self.root,
              'task': self.task, 'target': self.target, 'counts': self.counts,
              'elapsed': round(now - self.t_state, 1),
              'countdown': max(0.0, round(COUNTDOWN_S - (now - self.t_state), 1)) if self.state == 'COUNTDOWN' else None,
              'reset_pose': self.reset_pose is not None, 'glove_live': self.gate.open, 'arm': self.arm.status(),
              'health': {
                  'glove_rx': round(now - self.gate.last_rx, 1) if self.gate.last_rx else None,
                  'glove_actor': self.gate.last_has_actor,
                  'zed': 'ok %.0f fps' % self.zed.fps if self.zed.ok else (self.zed.error or 'opening'),
                  'arm_pose': age('end_effector'), 'joint_states': age('joint_states'),
                  'hand_cmd': age('joint_commands'), 'tactile': age('tactile'),
                  'spacemouse': age('cartesian_velocity')}}
        return st


# ─────────────────────────── web UI ───────────────────────────
PAGE = r'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Demo recorder</title>
<style>
:root{--bg:#0d0f12;--panel:#15181d;--line:#262b33;--text:#e8e6e1;--mute:#7d838d;
 --green:#3fb68b;--amber:#e2a93b;--red:#e5484d;--blue:#5b8def;--violet:#8e7cc3}
*{box-sizing:border-box;border-radius:0!important}
body{font-family:'Ubuntu','DejaVu Sans',sans-serif;margin:0;background:var(--bg);color:var(--text);letter-spacing:.01em}
.mono{font-family:'Ubuntu Mono','DejaVu Sans Mono',monospace}
header{display:flex;justify-content:space-between;align-items:baseline;padding:14px 22px;border-bottom:1px solid var(--line)}
header h1{font-size:15px;font-weight:500;margin:0;text-transform:uppercase;letter-spacing:.18em;color:var(--mute)}
header .sess{font-size:13px;color:var(--mute)}
.wrap{display:grid;grid-template-columns:640px 1fr;gap:22px;padding:22px}
.panel{background:var(--panel);border:1px solid var(--line);padding:14px 16px;margin-bottom:14px}
.label{font-size:11px;text-transform:uppercase;letter-spacing:.16em;color:var(--mute);margin-bottom:8px}
img{width:640px;height:360px;background:#000;display:block;border:1px solid var(--line)}
#msg{font-size:15px;min-height:22px;color:var(--amber);margin:12px 0 6px}
.keys{font-size:12px;color:var(--mute)}kbd{font-family:'Ubuntu Mono',monospace;border:1px solid var(--line);padding:0 6px;color:var(--text)}
#state{font-size:40px;font-weight:700;padding:16px 18px;letter-spacing:.04em;border-left:6px solid var(--mute);background:var(--panel)}
#state.COUNTDOWN{border-color:var(--amber);color:var(--amber)}#state.RECORDING{border-color:var(--red);color:var(--red)}
#state.SAVING{border-color:var(--blue);color:var(--blue)}
#kin{font-size:15px;font-weight:500;padding:11px 14px;margin:10px 0 14px;border-left:6px solid var(--green);background:var(--panel)}
#kin.k1{border-color:var(--amber);color:var(--amber)}#kin.k2{border-color:var(--red);background:var(--red);color:#fff;animation:fl .35s infinite alternate}
@keyframes fl{from{opacity:1}to{opacity:.6}}
.count{display:flex;gap:26px;align-items:baseline}.big{font-size:44px;font-weight:700}.of{font-size:18px;color:var(--mute)}
.stat{font-size:14px;color:var(--mute)}.stat b{color:var(--text);font-weight:500}
.bar{height:6px;background:var(--line);margin-top:10px}.bar>div{height:100%;background:var(--green);transition:width .3s}
button{font-family:inherit;font-size:16px;font-weight:500;letter-spacing:.08em;text-transform:uppercase;padding:15px 18px;
 border:1px solid transparent;cursor:pointer;color:#0d0f12;background:var(--text)}
button:hover:not(:disabled){filter:brightness(1.12)}button:disabled{opacity:.22;cursor:default}
.row{display:grid;gap:8px}.r3{grid-template-columns:1fr 1fr 1fr}.r2{grid-template-columns:1fr 1fr}
#start{width:100%;font-size:24px;padding:20px;background:var(--green);margin-bottom:8px}
#success{background:var(--green)}#fail{background:var(--red);color:#fff}#discard{background:transparent;color:var(--text);border-color:var(--line)}
.ghost{background:transparent;color:var(--text);border-color:var(--line);font-size:13px;padding:11px}
.ghost.on{border-color:var(--blue);color:var(--blue)}
#fd{background:transparent;border-color:var(--violet);color:var(--violet)}#fd.on{background:var(--violet);color:#0d0f12}
#rst{width:100%;background:var(--amber);font-size:17px;padding:17px;user-select:none;touch-action:none}
#rst.held{background:#fff;color:#0d0f12;outline:3px solid var(--amber)}
#tm{background:transparent;border-color:var(--green);color:var(--green)}
#armline{font-size:13px;margin-top:8px;color:var(--mute)}#armline b{color:var(--text);font-weight:500}#armline .err{color:var(--red)}
table{border-collapse:collapse;width:100%;font-size:13px}td{padding:4px 0;border-bottom:1px solid var(--line)}
td:last-child{text-align:right}.ok{color:var(--green)}.bad{color:var(--red)}
</style></head><body>
<header><h1>Teleop demo recorder</h1><div class="sess mono" id="root"></div></header>
<div class="wrap">
<div>
 <img id="cam" src="/preview.jpg">
 <div id="msg"></div>
 <div class="keys"><kbd>Space</kbd> start &nbsp; <kbd>S</kbd> success &nbsp; <kbd>F</kbd> fail &nbsp; <kbd>D</kbd> discard</div>
 <div class="panel" style="margin-top:16px"><div class="label">Health</div><table id="health" class="mono"></table></div>
</div>
<div>
 <div id="state">IDLE</div>
 <div id="kin">ARM · waiting for joints</div>
 <div class="panel"><div class="label">Progress</div>
  <div class="count"><div><span class="big mono" id="succ">0</span><span class="of mono" id="tgt"> / 40</span></div>
  <div class="stat">fails <b class="mono" id="fails">0</b></div><div class="stat">next episode <b class="mono" id="next">1</b></div></div>
  <div class="bar"><div id="bar" style="width:0"></div></div></div>
 <button id="start" onclick="post('start')">Start</button>
 <div class="row r3"><button id="success" onclick="post('success')">Success</button>
  <button id="fail" onclick="post('fail')">Fail</button><button id="discard" onclick="post('discard')">Discard</button></div>
 <div class="panel" style="margin-top:14px"><div class="label">Arm</div>
  <button id="rst">Hold to reset arm to safe pose</button>
  <div class="row r3" style="margin-top:8px"><button id="fd" onclick="post('freedrive')">Freedrive</button><button id="tm" onclick="post('arm_teleop')">Back to teleop</button>
  <button class="ghost" id="ssp" onclick="post('save_safe_pose')">Save safe pose</button></div>
  <div id="armline" class="mono">–</div></div>
 <div class="panel"><div class="label">Hand reset pose</div>
  <div class="row r2"><button class="ghost" id="glove" onclick="post(gl?'glove_off':'glove_on')">Glove live</button>
  <button class="ghost" id="setpose" onclick="post('set_reset_pose')">Save reset pose</button></div></div>
</div></div>
<script>
let gl=false,S={},lastMsg='';
const $=id=>document.getElementById(id);
async function post(a){const r=await fetch('/'+a,{method:'POST'});lastMsg=await r.text();$('msg').textContent=lastMsg;tick();}
function fmt(k,v){if(k=='zed')return [v,String(v).startsWith('ok')];if(k=='glove_actor')return [v?'actor in stream':'no actor: assign glove, no character',v];
 if(v===null)return ['never',false];return [v.toFixed(1)+' s',v<1.0];}
const MODES={0:'position',1:'servo',2:'freedrive',4:'joint vel',5:'cart vel'};
async function tick(){try{const s=await (await fetch('/status')).json();S=s;gl=s.glove_live;
 const e=$('state');e.className=s.state;
 e.textContent=s.state=='COUNTDOWN'?('Get ready · '+Math.ceil(s.countdown)):s.state=='RECORDING'?('● Rec  '+s.elapsed.toFixed(0)+' s'):s.state;
 const c=s.counts;$('succ').textContent=c.success;$('tgt').textContent=' / '+s.target;$('fails').textContent=c.fail;$('next').textContent=c.next;
 $('bar').style.width=Math.min(100,100*c.success/s.target)+'%';
 const idle=s.state=='IDLE',rec=s.state=='RECORDING'||s.state=='COUNTDOWN';
 $('start').disabled=!idle||!s.reset_pose;$('success').disabled=s.state!='RECORDING';$('fail').disabled=s.state!='RECORDING';$('discard').disabled=!rec;
 $('glove').disabled=!idle;$('glove').textContent=gl?'Glove live · on':'Glove live · off';$('glove').className='ghost'+(gl?' on':'');
 $('setpose').disabled=!(idle&&gl);
 const a=s.arm||{};$('fd').className=a.mode==2?'on':'';$('fd').disabled=!a.connected||s.state=='RECORDING';$('tm').disabled=!a.connected||s.state=='RECORDING';
 $('rst').disabled=!a.connected||s.state!='IDLE';$('ssp').disabled=!a.connected||!s.kin||s.kin.level!=0||a.resetting;
 if(a.resetting)$('rst').textContent='Moving… keep holding';else $('rst').textContent='Hold to reset arm to safe pose';
 if(a.note&&(a.resetting||!lastMsg||lastMsg.startsWith('Moving')))lastMsg=a.note;
 $('armline').innerHTML=a.connected?`mode <b>${MODES[a.mode]??a.mode}</b> · state <b>${a.state}</b> · `+(a.error?`<span class="err">error ${a.error}: ${a.error_text}</span>`:'<b>no error</b>'):('not connected'+(a.note?': '+a.note:''));
 let m=lastMsg||s.msg;if(!s.reset_pose&&idle)m='First time: Glove live → hold your hand open → Save reset pose.';if(!idle)m=s.msg;$('msg').textContent=m;
 $('root').textContent=s.session+'  ·  '+s.task;
 let h='';for(const[k,v]of Object.entries(s.health)){const[t,ok]=fmt(k,v);h+=`<tr><td>${k.replace('_',' ')}</td><td class="${ok?'ok':'bad'}">${t}</td></tr>`;}
 $('health').innerHTML=h;}catch(e){$('state').textContent='recorder offline';}}
let hbT=null;
function rstDown(ev){ev.preventDefault();if($('rst').disabled)return;$('rst').classList.add('held');post('arm_reset_start');
 clearInterval(hbT);hbT=setInterval(()=>fetch('/arm_reset_hb',{method:'POST'}),100);}
function rstUp(){if(!hbT)return;clearInterval(hbT);hbT=null;$('rst').classList.remove('held');fetch('/arm_reset_stop',{method:'POST'});}
$('rst').addEventListener('pointerdown',rstDown);['pointerup','pointerleave','pointercancel'].forEach(e=>$('rst').addEventListener(e,rstUp));
window.addEventListener('blur',rstUp);
let actx=null,lastBeep=0;
function beep(){try{actx=actx||new (window.AudioContext||window.webkitAudioContext)();const o=actx.createOscillator(),g=actx.createGain();
 o.frequency.value=880;o.connect(g);g.connect(actx.destination);g.gain.value=0.2;o.start();o.stop(actx.currentTime+0.15);}catch(e){}}
function kinShow(k){const e=$('kin');if(!k){e.className='';e.textContent='ARM · waiting for joints';return;}
 e.className='k'+k.level;
 e.textContent=(k.level==2?'⚠ Danger · back off — ':k.level==1?'Caution — ':'Arm OK — ')+k.text+
   (k.joint_speed_dps!==undefined?`   ${k.joint_speed_dps.toFixed(0)}°/s · ${k.min_margin_joint} ${k.min_margin_deg.toFixed(0)}°`:'');
 if(k.level==2&&Date.now()-lastBeep>400){beep();lastBeep=Date.now();}}
setInterval(async()=>{try{kinShow((await (await fetch('/status')).json()).kin);}catch(e){}},100);
setInterval(tick,250);tick();
setInterval(()=>{$('cam').src='/preview.jpg?'+Date.now();},120);
document.addEventListener('keydown',ev=>{if(ev.repeat)return;const k=ev.key.toLowerCase();
 if(k==' '){ev.preventDefault();if(S.state=='IDLE')post('start');}
 else if(k=='s')post('success');else if(k=='f')post('fail');else if(k=='d')post('discard');});
</script></body></html>'''


def make_handler(rec: Recorder):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='text/plain; charset=utf-8'):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split('?')[0]
            if p == '/':
                self._send(200, PAGE, 'text/html; charset=utf-8')
            elif p == '/status':
                self._send(200, json.dumps(rec.status()), 'application/json')
            elif p == '/preview.jpg':
                j = rec.zed.preview_jpg
                self._send(200, j, 'image/jpeg') if j else self._send(503, 'no frame')
            else:
                self._send(404, 'not found')

        def do_POST(self):
            a = self.path.strip('/')
            acts = {'start': rec.start, 'success': lambda: rec.finish('success'),
                    'fail': lambda: rec.finish('fail'), 'discard': lambda: rec.finish('discard'),
                    'glove_on': lambda: rec.glove_live(True), 'glove_off': lambda: rec.glove_live(False),
                    'set_reset_pose': rec.set_reset_pose,
                    'freedrive': lambda: rec.arm.freedrive() if rec.state != 'RECORDING' else 'Not while recording.',
                    'arm_teleop': lambda: rec.arm.teleop() if rec.state != 'RECORDING' else 'Not while recording.',
                    'arm_reset_start': lambda: rec.arm.reset_start() if rec.state == 'IDLE' else 'Only between episodes.',
                    'arm_reset_hb': rec.arm.reset_hb, 'arm_reset_stop': rec.arm.reset_stop,
                    'save_safe_pose': lambda: rec.arm.save_safe_pose(rec.status().get('kin'))}
            if a not in acts:
                return self._send(404, 'unknown action')
            try:
                self._send(200, acts[a]())
            except Exception as e:      # noqa: BLE001
                self._send(500, f'error: {e}')
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='', help='session folder name (default: session_<time>); reuse one to continue it')
    ap.add_argument('--task', default='teleop_demo')
    ap.add_argument('--target', type=int, default=40)
    ap.add_argument('--http-port', type=int, default=8090)
    ap.add_argument('--glove-port', type=int, default=14043, help='where Rokoko Studio streams to')
    ap.add_argument('--listener-port', type=int, default=14044, help='where rokoko_listener listens (teleop_record.sh)')
    ap.add_argument('--xarm-ip', default='192.168.1.235')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()
    rec = Recorder(args)
    srv = ThreadingHTTPServer(('0.0.0.0', args.http_port), make_handler(rec))
    url = f'http://localhost:{args.http_port}'
    print(f'Demo recorder: {url}   saving to {rec.root}', flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if rec.state == 'RECORDING':
            rec.finish('discard')
        rec.zed.running = False
        time.sleep(0.5)


if __name__ == '__main__':
    main()
