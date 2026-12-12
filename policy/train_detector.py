#!/usr/bin/env python3
"""Dedicated insertion detector: "is the weight going into the hole right now?" from touch + proprioception only.

A small temporal conv net over the last 2 s (20 steps @ 10 Hz) of tactile (363 taxel magnitudes + summed force)
and/or proprio (flange pose, arm joints, hand joints, plus their 1-step deltas). Predicts p(INSERTING) and the
time to insertion. Evaluated with k-fold cross-validation over episodes (every labeled episode is tested once,
never seen in training), for three input sets: tactile only, proprio only, both.

    python policy/train_detector.py --gpu 0
Writes policy/runs/detector/{results.json, results.md, detector_<inputs>.pt (trained on all episodes)}.

Metrics
  frame:  precision / recall / F1 of the INSERTING class (label/phase == 2, only label/valid episodes)
  event:  per episode, the first time the smoothed p crosses 0.5 after grasp: hit if within [-3 s, +0.5 s] of the
          labeled insertion; 'early' / 'late' / 'miss' otherwise; plus false alarms (crossings > 3 s before)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import prop_features, tac_features  # noqa: E402

WIN = 20


class Det(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.2))
        self.conv = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(), nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
        self.out = nn.Linear(128, 2)

    def forward(self, x):                        # x (B,WIN,d)
        h = self.conv(self.inp(x).transpose(1, 2)).mean(-1)
        o = self.out(h)
        return o[:, 0], o[:, 1]                   # logit(inserting), tti


def windows(feat, starts, ends, idx):
    ep = np.searchsorted(ends, idx, side='right')
    off = np.arange(-WIN + 1, 1)
    j = np.clip(idx[:, None] + off[None], starts[ep][:, None], idx[:, None])
    return feat[j]


def run_fold(feat, y, tti, starts, ends, train_steps, test_eps, device, iters, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = feat[train_steps].mean(0), feat[train_steps].std(0) + 1e-3
    f = ((feat - mu) / sd).astype(np.float32)
    m = Det(f.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    pos = train_steps[y[train_steps] == 1]; neg = train_steps[y[train_steps] == 0]
    for it in range(iters):
        idx = np.r_[rng.choice(pos, 32), rng.choice(neg, 96)]           # balanced-ish batches
        x = torch.from_numpy(windows(f, starts, ends, idx)).to(device)
        x = x + 0.05 * torch.randn_like(x)                               # noise augmentation
        lg, tp = m(x)
        loss = F.binary_cross_entropy_with_logits(lg, torch.from_numpy(y[idx]).float().to(device)) + \
            0.1 * F.smooth_l1_loss(tp, torch.from_numpy(tti[idx]).to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); out = {}
    with torch.no_grad():
        for k in test_eps:
            idx = np.arange(starts[k], ends[k])
            p = torch.sigmoid(m(torch.from_numpy(windows(f, starts, ends, idx)).to(device))[0]).cpu().numpy()
            out[k] = p
    return out, m, (mu, sd)


def event_eval(p, y_ep, grasp, hz=10):
    ps = np.convolve(p, np.ones(3) / 3, mode='same')
    true = np.where(y_ep == 1)[0]
    t_ins = true[-1] if len(true) else None
    above = np.where(ps[grasp:] > 0.5)[0] + grasp
    if t_ins is None:
        return 'nolabel', 0
    false_alarms = int(((np.diff(np.r_[0, (ps > 0.5).astype(int)]) == 1) & (np.arange(len(ps)) < t_ins - 3 * hz)).sum())
    if not len(above):
        return 'miss', false_alarms
    d = (above[0] - t_ins) / hz
    if -3.0 <= d <= 0.5:
        return 'hit', false_alarms
    return ('early' if d < 0 else 'late'), false_alarms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(os.path.dirname(HERE), 'data/processed/peg_insert_v1.zarr'))
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--iters', type=int, default=3000)
    a = ap.parse_args()
    device = torch.device(f'cuda:{a.gpu}' if torch.cuda.is_available() else 'cpu')
    r = zarr.open(a.data, 'r')
    ends = r['meta/episode_ends'][:]; starts = np.r_[0, ends[:-1]]
    info = r.attrs['episodes']; valid = r['label/valid'][:]
    y = (r['label/phase'][:] == 2).astype(np.int64); tti = r['label/tti'][:].astype(np.float32)
    prop = prop_features(r); tac = tac_features(r)
    dprop = np.zeros_like(prop); dprop[1:] = prop[1:] - prop[:-1]
    dtac = np.zeros_like(tac); dtac[1:] = tac[1:] - tac[:-1]
    for k in range(len(starts)):                  # no deltas across episode boundaries
        dprop[starts[k]] = 0; dtac[starts[k]] = 0
    variants = {'tactile': np.c_[tac, dtac], 'proprio': np.c_[prop, dprop], 'both': np.c_[tac, dtac, prop, dprop]}
    eps = [k for k in range(len(starts)) if info[k].get('label_valid', True)]
    rng = np.random.default_rng(0); perm = rng.permutation(eps); folds = np.array_split(perm, a.folds)
    out_dir = os.path.join(HERE, 'runs', 'detector'); os.makedirs(out_dir, exist_ok=True)
    results = {}
    for name, feat in variants.items():
        feat = feat.astype(np.float32)
        preds = {}
        for fi, test in enumerate(folds):
            tr = np.concatenate([np.arange(starts[k], ends[k]) for k in eps if k not in set(test)])
            p, _, _ = run_fold(feat, y, tti, starts, ends, tr, list(test), device, a.iters, fi)
            preds.update(p)
            print(f'[{name}] fold {fi + 1}/{a.folds} done', flush=True)
        P = np.concatenate([preds[k] for k in eps]); Y = np.concatenate([y[starts[k]:ends[k]] for k in eps])
        tp = ((P > 0.5) & (Y == 1)).sum(); prec = tp / max((P > 0.5).sum(), 1); rec = tp / max(Y.sum(), 1)
        ev = [event_eval(preds[k], y[starts[k]:ends[k]], info[k]['grasp_step']) for k in eps]
        kinds = [e[0] for e in ev]
        results[name] = {'frame_precision': round(float(prec), 3), 'frame_recall': round(float(rec), 3),
                         'frame_f1': round(float(2 * prec * rec / max(prec + rec, 1e-9)), 3),
                         'event_hit': kinds.count('hit'), 'event_early': kinds.count('early'),
                         'event_late': kinds.count('late'), 'event_miss': kinds.count('miss'),
                         'episodes_with_false_alarms': int(sum(e[1] > 0 for e in ev)), 'n_episodes': len(eps)}
        print(name, results[name], flush=True)
        # final model on all labeled episodes, for deployment
        tr = np.concatenate([np.arange(starts[k], ends[k]) for k in eps])
        _, m, (mu, sd) = run_fold(feat, y, tti, starts, ends, tr, [], device, a.iters, 99)
        torch.save({'model': m.state_dict(), 'mu': mu, 'sd': sd, 'inputs': name, 'win': WIN, 'dim': feat.shape[1]},
                   os.path.join(out_dir, f'detector_{name}.pt'))
    json.dump(results, open(os.path.join(out_dir, 'results.json'), 'w'), indent=2)
    with open(os.path.join(out_dir, 'results.md'), 'w') as f:
        f.write(f'# Insertion detector, {a.folds}-fold cross-validation over {len(eps)} labeled episodes\n\n')
        f.write('| inputs | frame P | frame R | frame F1 | event hit | early | late | miss | eps w/ false alarm |\n|---|---|---|---|---|---|---|---|---|\n')
        for n, v in results.items():
            f.write(f"| {n} | {v['frame_precision']} | {v['frame_recall']} | {v['frame_f1']} | {v['event_hit']} | "
                    f"{v['event_early']} | {v['event_late']} | {v['event_miss']} | {v['episodes_with_false_alarms']} |\n")
        f.write('\nEvent hit = first confident detection after grasp lands within 3 s before .. 0.5 s after the labeled '
                'seated point. False alarm = a detection more than 3 s before it.\n')
    print(open(os.path.join(out_dir, 'results.md')).read())


if __name__ == '__main__':
    main()
