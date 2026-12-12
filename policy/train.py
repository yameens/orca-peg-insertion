#!/usr/bin/env python3
"""Train the visuo-tactile action-chunk policy (flow matching or DDPM) + insertion classifier.

    python policy/train.py --method flow --gpu 0 --name flow_v1
    python policy/train.py --method ddpm --gpu 1 --name ddpm_v1

Writes policy/runs/<name>/{config.json, stats.npz, log.csv, best.pt, last.pt}.
Validation (every --eval-every steps, on held-out episodes): sampled-chunk action MSE (normalized), arm-velocity
error in mm/s, insertion-phase accuracy + INSERTING recall/precision, time-to-insertion MAE.
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import zarr

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Policy  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
ARM_SCALE = np.array([80, 80, 80, 20, 20, 20], np.float32)      # SpaceMouse full-scale: mm/s, deg/s


def prop_features(r):
    q = r['obs/arm_q'][:]
    return np.concatenate([r['obs/ee_pos'][:], r['obs/ee_rot6d'][:], np.sin(q), np.cos(q), r['obs/hand_q'][:]], 1)


def tac_features(r):
    return np.concatenate([np.log1p(r['obs/tactile'][:] * 10), r['obs/tactile_sum'][:]], 1)


class Data:
    def __init__(self, path, To, Ta, val_eps):
        r = zarr.open(path, 'r')
        self.ends = r['meta/episode_ends'][:]
        self.starts = np.r_[0, self.ends[:-1]]
        self.names = [e['episode'] for e in r.attrs['episodes']]
        print('loading images into RAM...', flush=True)
        self.img = r['obs/image'][:]                                  # (N,H,W,3) uint8
        prop, tac = prop_features(r), tac_features(r)
        hand = r['action/hand'][:]
        arm = r['action/arm_vel'][:] / ARM_SCALE
        self.phase = r['label/phase'][:]; self.tti = r['label/tti'][:]; self.valid = r['label/valid'][:]
        train_mask = np.ones(len(prop), bool)
        for k in val_eps:
            train_mask[self.starts[k]:self.ends[k]] = False
        self.stats = {'prop_mean': prop[train_mask].mean(0), 'prop_std': prop[train_mask].std(0) + 1e-3,
                      'tac_mean': tac[train_mask].mean(0), 'tac_std': tac[train_mask].std(0) + 1e-3,
                      'hand_min': hand[train_mask].min(0), 'hand_max': hand[train_mask].max(0),
                      'arm_scale': ARM_SCALE}
        s = self.stats
        self.prop = ((prop - s['prop_mean']) / s['prop_std']).astype(np.float32)
        self.tac = ((tac - s['tac_mean']) / s['tac_std']).astype(np.float32)
        hn = 2 * (hand - s['hand_min']) / np.maximum(s['hand_max'] - s['hand_min'], 1e-3) - 1
        self.act = np.concatenate([np.clip(arm, -1.5, 1.5), hn], 1).astype(np.float32)
        self.To, self.Ta = To, Ta
        ep_of = np.zeros(len(prop), int)
        for k, (a, b) in enumerate(zip(self.starts, self.ends)):
            ep_of[a:b] = k
        self.ep_of = ep_of
        self.train_idx = np.where(train_mask)[0]
        self.val_idx = np.where(~train_mask)[0]

    def batch(self, idx, device):
        To, Ta = self.To, self.Ta
        ep = self.ep_of[idx]; s, e = self.starts[ep], self.ends[ep]
        oi = np.clip(idx[:, None] + np.arange(-To + 1, 1)[None], s[:, None], e[:, None] - 1)
        ai = np.clip(idx[:, None] + np.arange(Ta)[None], s[:, None], e[:, None] - 1)
        img = torch.from_numpy(self.img[oi]).to(device, non_blocking=True)      # B,To,H,W,3
        return (img, torch.from_numpy(self.prop[oi]).to(device), torch.from_numpy(self.tac[oi]).to(device),
                torch.from_numpy(self.act[ai]).to(device), torch.from_numpy(self.phase[idx]).to(device),
                torch.from_numpy(self.tti[idx]).to(device), torch.from_numpy(self.valid[idx]).to(device))


def prep_img(img, train, crop=(128, 232)):
    """uint8 (B,To,H,W,3) -> float (B,To,3,h,w); random crop + brightness/contrast jitter when training."""
    B, To, H, W, _ = img.shape
    x = img.permute(0, 1, 4, 2, 3).float() / 255.0
    ch, cw = crop
    if train:
        ys = torch.randint(0, H - ch + 1, (B,)); xs = torch.randint(0, W - cw + 1, (B,))
        x = torch.stack([x[b, :, :, ys[b]:ys[b] + ch, xs[b]:xs[b] + cw] for b in range(B)])
        g = 1 + 0.2 * (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5)
        o = 0.1 * (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5)
        x = (x * g + o).clamp(0, 1)
    else:
        y0, x0 = (H - ch) // 2, (W - cw) // 2
        x = x[:, :, :, y0:y0 + ch, x0:x0 + cw]
    return x


@torch.no_grad()
def evaluate(model, data, device, n=512, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    idx = rng.choice(data.val_idx, size=min(n, len(data.val_idx)), replace=False)
    se, arm_err, P, Y, V, T, Tp = [], [], [], [], [], [], []
    for i in range(0, len(idx), 128):
        img, prop, tac, act, ph, tti, val = data.batch(idx[i:i + 128], device)
        pred, php, ttp = model.sample(prep_img(img, False), prop, tac)
        se.append(((pred[:, :8] - act[:, :8]) ** 2).mean((1, 2)).cpu())
        arm_err.append(((pred[:, :8, :6] - act[:, :8, :6]).abs() * torch.tensor(ARM_SCALE, device=device)).mean((1, 2)).cpu())
        P.append(php.argmax(-1).cpu()); Y.append(ph.cpu()); V.append(val.cpu()); T.append(tti.cpu()); Tp.append(ttp.cpu())
    P, Y, V, T, Tp = map(torch.cat, (P, Y, V, T, Tp))
    Pv, Yv = P[V], Y[V]
    tp = ((Pv == 2) & (Yv == 2)).sum().item()
    rec = tp / max((Yv == 2).sum().item(), 1); prec = tp / max((Pv == 2).sum().item(), 1)
    model.train()
    return {'val_act_mse': torch.cat(se).mean().item(), 'val_arm_err_mm_s': torch.cat(arm_err).mean().item(),
            'val_phase_acc': (Pv == Yv).float().mean().item(), 'val_insert_recall': rec, 'val_insert_precision': prec,
            'val_tti_mae_s': (Tp[V] - T[V]).abs().mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(WS, 'data/processed/peg_insert_v1.zarr'))
    ap.add_argument('--method', choices=['flow', 'ddpm'], default='flow')
    ap.add_argument('--name', default=None)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--steps', type=int, default=60000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--To', type=int, default=2)
    ap.add_argument('--Ta', type=int, default=16)
    ap.add_argument('--aux-w', type=float, default=0.2, help='weight of the phase + time-to-insertion losses')
    ap.add_argument('--n-val', type=int, default=4, help='held-out episodes')
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    name = a.name or f'{a.method}_{time.strftime("%m%d_%H%M")}'
    out = os.path.join(HERE, 'runs', name); os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device(f'cuda:{a.gpu}')
    r = zarr.open(a.data, 'r'); n_eps = len(r['meta/episode_ends'])
    val_eps = sorted(np.random.default_rng(123).choice(n_eps, a.n_val, replace=False).tolist())
    data = Data(a.data, a.To, a.Ta, val_eps)
    print(f'{len(data.train_idx)} train steps, {len(data.val_idx)} val steps; val episodes {[data.names[k] for k in val_eps]}')
    np.savez(os.path.join(out, 'stats.npz'), **data.stats)
    cfg = {**vars(a), 'name': name, 'val_episodes': [data.names[k] for k in val_eps],
           'prop_dim': data.prop.shape[1], 'tac_dim': data.tac.shape[1], 'act_dim': data.act.shape[1],
           'act_layout': 'arm_vel[6] (x/ARM_SCALE) + hand[17] (minmax->[-1,1])', 'img_crop': [128, 232], 'hz': 10}
    json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=2)
    model = Policy(cfg['prop_dim'], cfg['tac_dim'], cfg['act_dim'], a.To, a.Ta, a.method).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f'params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M')
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    # class weights for the phase head (inserting is rare)
    cnt = np.bincount(data.phase[data.train_idx][data.valid[data.train_idx]], minlength=4).astype(np.float32)
    cw = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, device=device); cw /= cw.mean()
    log = open(os.path.join(out, 'log.csv'), 'a', newline=''); w = None
    best, t0, run = 1e9, time.time(), {}
    for step in range(1, a.steps + 1):
        idx = np.random.choice(data.train_idx, a.bs)
        img, prop, tac, act, ph, tti, val = data.batch(idx, device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            l_act, cond = model.loss(prep_img(img, True), prop, tac, act)
            php, ttp = model.heads(cond)
        php, ttp = php.float(), ttp.float()
        if val.any():
            l_ph = F.cross_entropy(php[val], ph[val], weight=cw)
            l_tti = F.smooth_l1_loss(ttp[val], tti[val])
        else:
            l_ph = l_tti = torch.zeros((), device=device)
        loss = l_act + a.aux_w * (l_ph + 0.2 * l_tti)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        for k, v in (('loss', loss), ('act', l_act), ('phase', l_ph), ('tti', l_tti)):
            run[k] = 0.98 * run.get(k, v.item()) + 0.02 * v.item()
        if step % 200 == 0:
            print(f'[{name}] step {step} ' + ' '.join(f'{k} {v:.4f}' for k, v in run.items()) +
                  f'  {step / (time.time() - t0):.1f} it/s', flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            m = evaluate(ema, data, device)
            row = {'step': step, 'time_min': round((time.time() - t0) / 60, 1), **{k: round(v, 5) for k, v in run.items()},
                   **{k: round(v, 5) for k, v in m.items()}}
            if w is None:
                w = csv.DictWriter(log, fieldnames=list(row)); w.writeheader() if log.tell() == 0 else None
            w.writerow(row); log.flush()
            print(f'[{name}] EVAL {row}', flush=True)
            ck = {'model': ema.state_dict(), 'config': cfg, 'stats': data.stats, 'step': step, 'metrics': m}
            torch.save(ck, os.path.join(out, 'last.pt'))
            if m['val_act_mse'] < best:
                best = m['val_act_mse']; torch.save(ck, os.path.join(out, 'best.pt'))
    print(f'[{name}] done. best val_act_mse {best:.4f}  -> {out}')


if __name__ == '__main__':
    main()
