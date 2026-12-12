#!/usr/bin/env python3
"""Offline analysis of trained policies on the held-out episodes (for the results review).

    python policy/analyze.py --runs flow_v1 ddpm_v1 --gpu 1 --out policy/runs/analysis

Per run (best.pt):
  * per-dimension errors over every held-out step (first 8 actions of each sampled chunk, as executed at deploy)
  * sampling-steps sweep (1/2/4/10/20 steps): action error + latency
  * sample spread: std across 8 samples of the same observation (multi-modality / stochasticity)
  * inference latency (batch 1, bf16 off) for the deployed setting
  * plots: predicted vs demonstrated arm velocity + grip over each held-out episode, learning curves
"""
import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Policy  # noqa: E402
from train import ARM_SCALE, Data, prep_img  # noqa: E402

ARM_NAMES = ['vx', 'vy', 'vz', 'wx', 'wy', 'wz']


def load(run, device):
    ck = torch.load(os.path.join(HERE, 'runs', run, 'best.pt'), map_location=device, weights_only=False)
    c = ck['config']
    m = Policy(c['prop_dim'], c['tac_dim'], c['act_dim'], c['To'], c['Ta'], c['method']).to(device)
    m.load_state_dict(ck['model']); m.eval()
    return m, c, ck


@torch.no_grad()
def predict_all(m, data, idx, device, steps=10, bs=128):
    P = []
    for i in range(0, len(idx), bs):
        img, prop, tac, act, *_ = data.batch(idx[i:i + bs], device)
        p, ph, tti = m.sample(prep_img(img, False), prop, tac, steps=steps)
        P.append(p.cpu())
    return torch.cat(P).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['flow_v1', 'ddpm_v1'])
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'runs', 'analysis'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device(f'cuda:{a.gpu}')
    torch.manual_seed(0)
    res = {}
    _, c0, _ = load(a.runs[0], device)
    names_all = None
    data = None
    for run in a.runs:
        m, c, ck = load(run, device)
        if data is None:
            import zarr
            r = zarr.open(c['data'], 'r'); names_all = [e['episode'] for e in r.attrs['episodes']]
            val_eps = [names_all.index(n) for n in c['val_episodes']]
            data = Data(c['data'], c['To'], c['Ta'], val_eps)
            act_gt = data.act
        out = {'best_step': ck['step'], 'train_metrics_at_best': ck['metrics']}
        vi = data.val_idx
        # executed-horizon errors, every held-out step
        pred = predict_all(m, data, vi, device)
        ai = np.clip(vi[:, None] + np.arange(8)[None], data.starts[data.ep_of[vi]][:, None], data.ends[data.ep_of[vi]][:, None] - 1)
        gt = act_gt[ai]; pr = pred[:, :8]
        arm_mae = (np.abs(pr[..., :6] - gt[..., :6]) * ARM_SCALE).mean((0, 1))
        hand_mae_deg = np.degrees(np.abs(pr[..., 6:] - gt[..., 6:]).mean() *
                                  ((data.stats['hand_max'] - data.stats['hand_min']) / 2).mean())
        # direction agreement on arm motion when the operator was actually moving
        mv = np.linalg.norm(gt[:, 0, :3], axis=1) > 0.1
        cos = (pr[mv, 0, :3] * gt[mv, 0, :3]).sum(1) / (np.linalg.norm(pr[mv, 0, :3], axis=1) * np.linalg.norm(gt[mv, 0, :3], axis=1) + 1e-6)
        still = ~mv
        out.update({'arm_mae_per_axis': dict(zip(ARM_NAMES, np.round(arm_mae, 2).tolist())),
                    'arm_units': 'mm/s (vx,vy,vz), deg/s (wx,wy,wz)', 'hand_mae_deg_approx': round(float(hand_mae_deg), 2),
                    'translation_direction_cosine_when_moving': round(float(np.median(cos)), 3),
                    'frac_moving_steps': round(float(mv.mean()), 3),
                    'predicted_speed_when_operator_still_mm_s': round(float(np.linalg.norm(pr[still, 0, :3] * 80, axis=1).mean()), 2)})
        # sampling steps sweep + latency
        sub = np.random.default_rng(0).choice(vi, 256, replace=False)
        img, prop, tac, act, *_ = data.batch(sub[:1], device)
        sweep = {}
        for st in (1, 2, 4, 10, 20):
            p = predict_all(m, data, sub, device, steps=st)
            ai2 = np.clip(sub[:, None] + np.arange(8)[None], data.starts[data.ep_of[sub]][:, None], data.ends[data.ep_of[sub]][:, None] - 1)
            e = float(((p[:, :8] - act_gt[ai2]) ** 2).mean())
            torch.cuda.synchronize(); t = time.time()
            for _ in range(20):
                m.sample(prep_img(img, False), prop, tac, steps=st)
            torch.cuda.synchronize()
            sweep[st] = {'act_mse': round(e, 4), 'latency_ms_b1': round((time.time() - t) / 20 * 1000, 1)}
        out['sampling_steps_sweep'] = sweep
        # sample spread
        img, prop, tac, act, *_ = data.batch(sub[:64], device)
        xs = torch.stack([m.sample(prep_img(img, False), prop, tac)[0] for _ in range(8)])
        out['sample_std_norm'] = round(float(xs.std(0).mean()), 4)
        res[run] = out
        # plots per held-out episode
        for k in val_eps:
            s, e = data.starts[k], data.ends[k]
            sel = (vi >= s) & (vi < e)
            t = (vi[sel] - s) / 10
            fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
            for j, nm in enumerate(['vx', 'vy', 'vz']):
                ax[j].plot(t, act_gt[vi[sel], j] * 80, 'k', lw=1.2, label='demo')
                ax[j].plot(t, pred[sel, 0, j] * 80, 'C1', lw=1, label=run)
                ax[j].set_ylabel(f'{nm} mm/s'); ax[j].grid(alpha=.3)
            g_gt = act_gt[vi[sel]][:, 6 + np.array([6, 9, 12])].mean(1); g_pr = pred[sel, 0][:, 6 + np.array([6, 9, 12])].mean(1)
            ax[3].plot(t, g_gt, 'k', label='demo grip (norm)'); ax[3].plot(t, g_pr, 'C1', label='pred grip')
            ph = data.phase[vi[sel]]
            ax[3].fill_between(t, -1, 1, where=ph == 2, color='C2', alpha=.25, label='labeled INSERTING')
            ax[3].set_ylabel('grip'); ax[3].legend(fontsize=8, ncol=4); ax[0].legend(fontsize=8)
            ax[0].set_title(f'{run} on held-out {names_all[k]} (first action of each chunk vs demo)')
            ax[3].set_xlabel('s'); plt.tight_layout()
            plt.savefig(os.path.join(a.out, f'{run}_{names_all[k]}.png'), dpi=80); plt.close()
        print(run, json.dumps(out, indent=1), flush=True)
    # learning curves
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for run in a.runs:
        rows = list(csv.DictReader(open(os.path.join(HERE, 'runs', run, 'log.csv'))))
        st = [int(r['step']) for r in rows]
        ax[0].plot(st, [float(r['act']) for r in rows], label=f'{run} train')
        ax[0].plot(st, [float(r['val_act_mse']) for r in rows], '--', label=f'{run} val')
        ax[1].plot(st, [float(r['val_arm_err_mm_s']) for r in rows], label=run)
        ax[2].plot(st, [float(r['val_tti_mae_s']) for r in rows], label=run)
    for x, t in zip(ax, ['action loss (train) / MSE (val)', 'val arm velocity error (mm/s)', 'val time-to-insert MAE (s)']):
        x.set_title(t); x.set_xlabel('step'); x.grid(alpha=.3); x.legend(fontsize=8)
    ax[0].set_yscale('log'); plt.tight_layout(); plt.savefig(os.path.join(a.out, 'learning_curves.png'), dpi=80)
    json.dump(res, open(os.path.join(a.out, 'analysis.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
