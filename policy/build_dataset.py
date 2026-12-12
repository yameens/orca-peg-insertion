#!/usr/bin/env python3
"""Build the training dataset (10 Hz) from demo_recorder episodes.

    python policy/build_dataset.py data/demos/session_20261211_151845 --out data/processed/peg_insert_v1.zarr

Per step (10 Hz, on a uniform clock from episode start to end):
  obs/image        (N,144,256,3) uint8   ZED left, full frame resized (nearest recorded frame)
  obs/ee_pos       (N,3)   m, base_link (xArm flange)          obs/ee_rot6d (N,6)  first two rotation-matrix columns
  obs/arm_q        (N,7)   rad                                  obs/hand_q   (N,17) rad, measured (/joint_states)
  obs/tactile      (N,363) per-taxel |force| (from /tactile_taxels 363x3)   obs/tactile_sum (N,3) summed taxel force
  action/arm_vel   (N,6)   SpaceMouse cartesian velocity [mm/s x3, deg/s x3], mean over the 100 ms bin
  action/hand      (N,17)  commanded hand joints (rad), latest in the bin
  label/phase      (N,)    0 pre-grasp, 1 grasped (carry/search), 2 INSERTING (1.5 s before the seated point), 3 after
  label/tti        (N,)    time to insertion (s), clipped to [0, 5]  (0 after insertion)
  meta/episode_ends (E,)   cumulative step counts;  meta/episode_names
Insertion point (heuristic): lowest flange z while the hand is closed, i.e. the weight seated in the hole.
Grasp state: mean index/middle/ring MCP command above the midpoint of that episode's 5th/95th percentile.
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
import zarr
from numcodecs import Blosc
from scipy.spatial.transform import Rotation

HZ = 10.0
IMG_H, IMG_W = 144, 256
INSERT_WIN = 1.5
TTI_CLIP = 5.0


def nearest(ts, t):
    i = np.searchsorted(ts, t).clip(1, len(ts) - 1)
    return np.where(np.abs(ts[i - 1] - t) <= np.abs(ts[i] - t), i - 1, i)


def load_svo_frames(ep, idx_needed):
    import pyzed.sl as sl
    z = sl.Camera(); ip = sl.InitParameters()
    ip.set_from_svo_file(os.path.join(ep, 'zed.svo2')); ip.svo_real_time_mode = False
    ip.depth_mode = sl.DEPTH_MODE.NONE
    assert z.open(ip) == sl.ERROR_CODE.SUCCESS, ep
    m = sl.Mat(); out = {}
    want = set(int(i) for i in idx_needed)
    for i in range(max(want) + 1):
        if z.grab() != sl.ERROR_CODE.SUCCESS:
            break
        if i in want:
            z.retrieve_image(m, sl.VIEW.LEFT)
            img = cv2.cvtColor(m.get_data()[:, :, :3], cv2.COLOR_BGR2RGB)
            out[i] = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    z.close()
    last = out[max(out)]
    return np.stack([out.get(int(i), last) for i in idx_needed])


def split_joints(ep):
    J = np.load(os.path.join(ep, 'joints.npz'), allow_pickle=True)
    arm_t, arm_q, hand_t, hand_q = [], [], [], []
    for t, n, p in zip(J['ts'], J['names'], J['positions']):
        n = list(n)
        if n[:1] == ['joint1']:
            arm_t.append(t); arm_q.append(list(p)[:7])
        elif n[:1] == ['left_wrist']:
            hand_t.append(t); hand_q.append(list(p))
    return np.array(arm_t), np.array(arm_q), np.array(hand_t), np.array(hand_q)


LIFT_M = 0.02


def make_labels(grid, z, held, grip=None):
    """Insertion point = end of the last descent before the RELEASE (last sustained >=2.5 deg drop of the
    commanded grip below its held level, i.e. the operator opening the hand once the weight is seated).
    Falls back to the lowest point after a 2 cm lift when no release is found."""
    n = len(grid)
    g0 = int(np.where(held)[0][0]) if held.any() else 0
    rel = None
    if grip is not None and n > 20:
        gs = np.convolve(grip, np.ones(5) / 5, mode='same')
        level = np.median(gs[g0:]) if n - g0 > 10 else np.median(gs)
        below = gs < level - 2.5
        for k in range(n - 6, g0 + 10, -1):            # last onset of a >=0.5 s below-level stretch
            if below[k] and below[k:k + 5].all() and not below[k - 1]:
                rel = k; break
    if rel is not None:
        w0 = max(g0, rel - 40)                          # look back 4 s for the seated (lowest) point
        ins = w0 + int(np.argmin(z[w0:rel + 1]))
    else:
        up = np.where(z[g0:] > z[g0] + LIFT_M)[0]
        s0 = g0 + int(up[0]) if len(up) else g0
        ins = s0 + int(np.argmin(z[s0:]))
    t_ins = grid[ins]
    phase = np.ones(n, np.int64)
    phase[:g0] = 0
    phase[(grid >= t_ins - INSERT_WIN) & (grid <= t_ins)] = 2
    phase[grid > t_ins] = 3
    tti = np.clip(t_ins - grid, 0, TTI_CLIP).astype(np.float32)
    return phase, tti, g0, ins


def build_episode(ep):
    meta = json.load(open(os.path.join(ep, 'meta.json')))
    E = np.load(os.path.join(ep, 'end_effector.npz')); et, ep_pose = E['ts'], E['pose']
    at, aq, ht, hq = split_joints(ep)
    C = np.load(os.path.join(ep, 'joint_commands.npz'), allow_pickle=True)
    ct = C['ts']; cq = np.array([list(p) for p in C['positions']], np.float64)
    V = np.load(os.path.join(ep, 'cartesian_velocity.npz')); vt, vv = V['ts'], V['vel']
    T = np.load(os.path.join(ep, 'tactile.npz')); tt = T['ts']; tf = T['forces'].reshape(len(tt), -1, 3)
    zt = np.load(os.path.join(ep, 'zed_frames.npz'))['t']
    t0 = max(et[0], at[0], ht[0], ct[0], tt[0], zt[0]); t1 = min(et[-1], at[-1], ht[-1], ct[-1], tt[-1], zt[-1])
    grid = np.arange(t0 + 0.05, t1, 1.0 / HZ)
    n = len(grid)
    ee = ep_pose[nearest(et, grid)]
    rot = Rotation.from_quat(ee[:, 3:7]).as_matrix()
    rot6d = np.concatenate([rot[:, :, 0], rot[:, :, 1]], 1)
    tac = tf[nearest(tt, grid)]
    # arm action: mean SpaceMouse command over each bin (0 if none in the bin)
    vel = np.zeros((n, 6), np.float32)
    for i, g in enumerate(grid):
        w = (vt >= g - 0.1) & (vt < g)
        if w.any():
            vel[i] = vv[w].mean(0)
    hand_cmd = cq[nearest(ct, grid)]
    # labels
    grip = np.degrees(cq[:, [6, 9, 12]].mean(1))
    lo, hi = np.percentile(grip, 5), np.percentile(grip, 95)
    held_c = grip > (lo + hi) / 2 if hi - lo > 2.0 else np.ones_like(grip, bool)
    held = held_c[nearest(ct, grid)]
    phase, tti, g0, ins = make_labels(grid, ee[:, 2], held, np.degrees(hand_cmd[:, [6, 9, 12]].mean(1)))
    imgs = load_svo_frames(ep, nearest(zt, grid))
    return {
        'obs/image': imgs,
        'obs/ee_pos': ee[:, :3].astype(np.float32), 'obs/ee_rot6d': rot6d.astype(np.float32),
        'obs/arm_q': aq[nearest(at, grid)].astype(np.float32), 'obs/hand_q': hq[nearest(ht, grid)].astype(np.float32),
        'obs/tactile': np.linalg.norm(tac, axis=2).astype(np.float32), 'obs/tactile_sum': tac.sum(1).astype(np.float32),
        'action/arm_vel': vel, 'action/hand': hand_cmd.astype(np.float32),
        'label/phase': phase, 'label/tti': tti,
    }, {'episode': os.path.basename(ep), 'steps': n, 'insert_step': int(ins), 'grasp_step': int(g0),
        'insert_z_mm': round(float(ee[ins, 2] * 1000), 1), 'duration_s': meta['duration_s']}


def relabel(path):
    root = zarr.open(path, mode='r+')
    ends = root['meta/episode_ends'][:]; starts = np.r_[0, ends[:-1]]
    z_all = root['obs/ee_pos'][:, 2]; hand = root['action/hand'][:]
    ph_all = root['label/phase'][:]; tti_all = root['label/tti'][:]
    infos = root.attrs['episodes']
    for k, (s0, e0) in enumerate(zip(starts, ends)):
        grip = np.degrees(hand[s0:e0][:, [6, 9, 12]].mean(1))
        lo, hi = np.percentile(grip, 5), np.percentile(grip, 95)
        held = grip > (lo + hi) / 2 if hi - lo > 2.0 else np.ones_like(grip, bool)
        grid = np.arange(e0 - s0) / HZ
        ph, tti, g0, ins = make_labels(grid, z_all[s0:e0], held, grip)
        ph_all[s0:e0], tti_all[s0:e0] = ph, tti
        infos[k].update(insert_step=int(ins), grasp_step=int(g0), insert_z_mm=round(float(z_all[s0 + ins] * 1000), 1))
        print(infos[k])
    root['label/phase'][:] = ph_all; root['label/tti'][:] = tti_all
    root.attrs['episodes'] = infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sessions', nargs='+')
    ap.add_argument('--out', default='data/processed/peg_insert_v1.zarr')
    ap.add_argument('--include-fail', action='store_true')
    ap.add_argument('--relabel', action='store_true', help='only recompute labels in an existing --out zarr')
    a = ap.parse_args()
    if a.relabel:
        return relabel(a.out)
    eps = []
    for s in a.sessions:
        for r in csv.DictReader(open(os.path.join(s, 'index.csv'))):
            if r['outcome'] == 'success' or a.include_fail:
                eps.append(os.path.join(s, r['dir']))
    root = zarr.open(a.out, mode='w')
    comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.BITSHUFFLE)
    arrays, ends, infos, total = {}, [], [], 0
    for k, ep in enumerate(eps):
        d, info = build_episode(ep)
        for key, v in d.items():
            if key not in arrays:
                chunks = (32,) + v.shape[1:] if key == 'obs/image' else (1024,) + v.shape[1:]
                arrays[key] = root.zeros(key, shape=(0,) + v.shape[1:], chunks=chunks, dtype=v.dtype, compressor=comp)
            arrays[key].append(v)
        total += info['steps']; ends.append(total); infos.append(info)
        print(f'[{k + 1}/{len(eps)}] {info}', flush=True)
    root.array('meta/episode_ends', np.array(ends, np.int64), overwrite=True)
    root.attrs['episodes'] = infos
    root.attrs['hz'] = HZ
    root.attrs['notes'] = __doc__
    print(f'done: {len(eps)} episodes, {total} steps -> {a.out}')


if __name__ == '__main__':
    main()
