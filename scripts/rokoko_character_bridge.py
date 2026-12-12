#!/usr/bin/env python3
"""Rokoko Studio *character* stream -> *actor* stream bridge for the existing rokoko_listener.

Studio (on the laptop) streams Custom JSON v3 with the glove driving a character ("Bruno"):
    scene.characters[0].joints = [{name: "LeftFinger2Proximal", position, rotation}, ...]
but ~/Handcontrol/.../hands/rokoko_listener.py (and orca_retargeting.py) read the actor format:
    scene.actors[0].body = {"leftIndexProximal": {position, rotation}, ..., "leftIndexTip": {...}}

This script receives the character stream on --in-port, rewrites each frame into the actor format and
sends it as plain UTF-8 JSON to --out (default 127.0.0.1:14043, where rokoko_listener listens). Nothing
in ~/Handcontrol is modified. Pure standard library.

Mapping
- Fingers 2-5 (index, middle, ring, little): Proximal/Medial/Distal map by name; Metacarpal is dropped.
- Thumb (Finger1): character Metacarpal/Proximal/Distal = actor Thumb Proximal/Medial/Distal.
- Tips (not in the character): Distal + k * (Distal - previous joint), k measured from earlier recorded
  actor data (rokoko_correction/data/raw): 1.0 for fingers, 1.14 for the thumb.
- Rotations: character joint rotations carry each bone's rest-pose offset, while actor rotations are
  world rotations that are equal for every bone of a flat hand. A calibration captures the character
  rotations in the calibration pose (arm out to the side, palm down, fingers flat and together, thumb
  alongside the index) and the bridge sends  q_actor = q_char * inverse(q_char_calibration).

Usage
    python3 rokoko_character_bridge.py --calibrate     # first time (or after Studio recalibration)
    python3 rokoko_character_bridge.py                 # uses the saved calibration
Then run the teleop / rokoko_listener as usual (it listens on 14043). In Studio's Livestream target use
this PC's IP and port 14045 (the bridge's --in-port), not 14043, so the two don't collide.
"""
import argparse
import json
import math
import os
import socket
import struct
import sys
import time

CALIB_PATH = os.path.expanduser('~/failure_correction_ws/config/rokoko_character_calib.json')

FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Little']
TIP_RATIO = {'Thumb': 1.14, 'Index': 1.0, 'Middle': 1.0, 'Ring': 1.0, 'Little': 1.0}


def bone_map(side):
    """actor bone name -> character joint name, for one side ('left' / 'right')."""
    S = side.capitalize()
    m = {f'{side}Hand': f'{S}Hand',
         f'{side}ForeArm': f'{S}ForeArm',
         f'{side}Thumb' + 'Proximal': f'{S}Finger1Metacarpal',
         f'{side}Thumb' + 'Medial': f'{S}Finger1Proximal',
         f'{side}Thumb' + 'Distal': f'{S}Finger1Distal'}
    for i, f in enumerate(FINGERS[1:], start=2):
        for seg in ('Proximal', 'Medial', 'Distal'):
            m[f'{side}{f}{seg}'] = f'{S}Finger{i}{seg}'
    return m


MAP = {**bone_map('left'), **bone_map('right')}


# ---------------------------------------------------------------- quaternions (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def qinv(q):
    x, y, z, w = q
    return (-x, -y, -z, w)


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def qavg(qs):
    """Sign-aligned mean, fine for the small spread of a held pose."""
    ref = qs[0]
    acc = [0.0] * 4
    for q in qs:
        s = 1.0 if sum(a * b for a, b in zip(q, ref)) >= 0 else -1.0
        for i in range(4):
            acc[i] += s * q[i]
    return qnorm(acc)


# ---------------------------------------------------------------- decoding (plain JSON or LZ4 frame)
def _lz4_block(src):
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        tok = src[i]; i += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[i]; i += 1; lit += b
                if b != 255:
                    break
        out += src[i:i + lit]; i += lit
        if i >= n:
            break
        off = src[i] | (src[i + 1] << 8); i += 2
        ml = tok & 15
        if ml == 15:
            while True:
                b = src[i]; i += 1; ml += b
                if b != 255:
                    break
        ml += 4
        start = len(out) - off
        for k in range(ml):
            out.append(out[start + k])
    return bytes(out)


def _lz4_frame(d):
    flg = d[4]
    i = 6 + (8 if flg & 0x08 else 0) + (4 if flg & 0x01 else 0) + 1
    out = b''
    while True:
        sz = struct.unpack_from('<I', d, i)[0]; i += 4
        if sz == 0:
            break
        raw = sz & 0x80000000
        sz &= 0x7fffffff
        blk = d[i:i + sz]; i += sz
        out += blk if raw else _lz4_block(blk)
        if flg & 0x10:
            i += 4
    return out


def decode(d):
    try:
        if d[:4] == b'\x04"M\x18':
            d = _lz4_frame(d)
        return json.loads(d)
    except Exception:
        return None


def character_joints(j):
    """frame -> {joint name: (pos tuple, quat tuple)} of the first character, or None."""
    chars = (j or {}).get('scene', {}).get('characters') or []
    if not chars:
        return None
    out = {}
    for jt in chars[0].get('joints', []):
        p, r = jt['position'], jt['rotation']
        out[jt['name']] = ((p['x'], p['y'], p['z']), (r['x'], r['y'], r['z'], r['w']))
    return out


# ---------------------------------------------------------------- conversion
def to_actor(j, cj, calib):
    body = {}
    for actor_name, char_name in MAP.items():
        if char_name not in cj:
            continue
        pos, q = cj[char_name]
        c = calib.get(char_name)
        if c is not None:
            q = qnorm(qmul(q, qinv(c)))
        body[actor_name] = {'position': dict(zip('xyz', pos)), 'rotation': dict(zip('xyzw', q))}
    for side in ('left', 'right'):
        for f in FINGERS:
            prev = f'{side}{f}Medial'  # thumb: Medial = character Finger1Proximal (MCP)
            dist = f'{side}{f}Distal'
            if prev in body and dist in body:
                pd = body[dist]['position']; pp = body[prev]['position']
                k = TIP_RATIO[f]
                tip = {a: pd[a] + k * (pd[a] - pp[a]) for a in 'xyz'}
                body[f'{side}{f}Tip'] = {'position': tip, 'rotation': dict(body[dist]['rotation'])}
    scene = j.get('scene', {})
    return {'version': j.get('version', '3,0'), 'fps': j.get('fps', 30.0),
            'scene': {'timestamp': scene.get('timestamp', 0.0),
                      'actors': [{'name': 'bridge', 'body': body}],
                      'newtons': [], 'props': [], 'characters': []}}


def calibrate(sock, seconds_wait=5.0, seconds_hold=1.5):
    print('\nCALIBRATION: hold the gloved arm out to the side, palm DOWN, fingers straight and together,')
    print('thumb alongside the index finger (Rokoko T-pose hand). Keep still.')
    t_end = time.time() + seconds_wait
    while time.time() < t_end:
        print(f'  capturing in {math.ceil(t_end - time.time())} s ...', end='\r', flush=True)
        try:
            sock.recvfrom(400000)
        except socket.timeout:
            pass
    print('\n  capturing - hold still')
    samples = {}
    t_end = time.time() + seconds_hold
    while time.time() < t_end:
        try:
            d, _ = sock.recvfrom(400000)
        except socket.timeout:
            continue
        cj = character_joints(decode(d))
        if not cj:
            continue
        for name in set(MAP.values()):
            if name in cj:
                samples.setdefault(name, []).append(cj[name][1])
    if not samples:
        sys.exit('No character frames received during calibration: is Studio streaming here?')
    calib = {n: qavg(qs) for n, qs in samples.items()}
    os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)
    with open(CALIB_PATH, 'w') as fh:
        json.dump({'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'rest_quat_xyzw': calib}, fh, indent=1)
    print(f'  saved calibration ({len(calib)} joints) -> {CALIB_PATH}\n')
    return calib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in-port', type=int, default=14045, help='port Studio streams to (default 14045)')
    ap.add_argument('--out', default='127.0.0.1:14043', help='where rokoko_listener listens')
    ap.add_argument('--calibrate', action='store_true', help='capture a new calibration pose first')
    ap.add_argument('--no-calib', action='store_true', help='send raw character rotations (debug only)')
    args = ap.parse_args()

    out_host, out_port = args.out.rsplit(':', 1)
    out_addr = (out_host, int(out_port))
    if out_addr[1] == args.in_port:
        sys.exit('--in-port and --out port must differ')

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0', args.in_port))
    sock.settimeout(1.0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f'Listening for Studio on :{args.in_port}, sending actor frames to {out_addr[0]}:{out_addr[1]}')

    calib = {}
    if args.no_calib:
        print('WARNING: --no-calib, rotations are NOT in the actor convention')
    elif args.calibrate or not os.path.exists(CALIB_PATH):
        calib = calibrate(sock)
    else:
        with open(CALIB_PATH) as fh:
            c = json.load(fh)
        calib = {k: tuple(v) for k, v in c['rest_quat_xyzw'].items()}
        print(f'Loaded calibration from {c.get("saved")} ({CALIB_PATH}); use --calibrate to redo it')

    n_in = n_out = n_empty = 0
    t_log = time.time()
    while True:
        try:
            d, src = sock.recvfrom(400000)
        except socket.timeout:
            d = None
        except KeyboardInterrupt:
            break
        if d is not None:
            n_in += 1
            j = decode(d)
            if j is not None and j.get('scene', {}).get('actors'):
                tx.sendto(json.dumps(j).encode(), out_addr)  # Studio already sends actors: pass through
                n_out += 1
            else:
                cj = character_joints(j)
                if cj:
                    tx.sendto(json.dumps(to_actor(j, cj, calib)).encode(), out_addr)
                    n_out += 1
                else:
                    n_empty += 1
        if time.time() - t_log >= 2.0:
            dt = time.time() - t_log
            msg = f'in {n_in / dt:5.1f} Hz | out {n_out / dt:5.1f} Hz'
            if n_empty:
                msg += f' | {n_empty} frames with no character (is the glove on an actor in Studio?)'
            if n_in == 0:
                msg += ' | nothing received from Studio'
            print(msg, flush=True)
            n_in = n_out = n_empty = 0
            t_log = time.time()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
