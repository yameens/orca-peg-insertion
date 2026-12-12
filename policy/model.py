"""Visuo-tactile action-chunk policy: flow matching or DDPM over a 1D conditional U-Net, plus an insertion-phase
classifier head (pre-grasp / grasped / INSERTING / after) and a time-to-insertion regressor on the same features.

Inputs per obs step (history To): ZED left image, proprio (ee pose, arm q sin/cos, hand q), tactile (363 taxel
magnitudes + summed force). Output: Ta-step chunk of [arm cartesian velocity (6), hand joint targets (17)].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# ───────────────────────── encoders ─────────────────────────
def resnet18_gn(out_dim=256):
    m = torchvision.models.resnet18(weights=None)

    def bn_to_gn(mod):
        for name, ch in mod.named_children():
            if isinstance(ch, nn.BatchNorm2d):
                setattr(mod, name, nn.GroupNorm(ch.num_features // 16, ch.num_features))
            else:
                bn_to_gn(ch)
    bn_to_gn(m)
    m.fc = nn.Linear(512, out_dim)
    return m


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.Mish()]; d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ObsEncoder(nn.Module):
    def __init__(self, prop_dim, tac_dim, img_dim=256, prop_out=128, tac_out=128):
        super().__init__()
        self.img = resnet18_gn(img_dim)
        self.prop = mlp(prop_dim, 256, prop_out)
        self.tac = mlp(tac_dim, 256, tac_out, n=3)
        self.out_dim = img_dim + prop_out + tac_out
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img, prop, tac):
        """img (B,To,3,H,W) float 0..1, prop (B,To,P), tac (B,To,T) -> (B, To*out_dim)"""
        B, To = prop.shape[:2]
        x = (img.flatten(0, 1) - self.mean) / self.std
        f = torch.cat([self.img(x).view(B, To, -1), self.prop(prop), self.tac(tac)], -1)
        return f.flatten(1)


# ───────────────────────── 1D conditional U-Net (Chi et al. style) ─────────────────────────
class SinEmb(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        a = t[:, None].float() * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


class Conv1dBlock(nn.Module):
    def __init__(self, i, o, k=5, g=8):
        super().__init__()
        self.b = nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(g, o), nn.Mish())

    def forward(self, x):
        return self.b(x)


class ResBlock(nn.Module):
    def __init__(self, i, o, cond_dim):
        super().__init__()
        self.b1, self.b2 = Conv1dBlock(i, o), Conv1dBlock(o, o)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * o))
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, c):
        h = self.b1(x)
        s, b = self.film(c).unsqueeze(-1).chunk(2, 1)
        h = self.b2(h * (1 + s) + b)
        return h + self.skip(x)


class CondUnet1D(nn.Module):
    def __init__(self, act_dim, cond_dim, dims=(256, 512, 1024), t_dim=128):
        super().__init__()
        self.temb = nn.Sequential(SinEmb(t_dim), nn.Linear(t_dim, 4 * t_dim), nn.Mish(), nn.Linear(4 * t_dim, t_dim))
        c = cond_dim + t_dim
        ch = [act_dim] + list(dims)
        self.down = nn.ModuleList()
        for k, (i, o) in enumerate(zip(ch[:-1], ch[1:])):
            last = k == len(dims) - 1
            self.down.append(nn.ModuleList([ResBlock(i, o, c), ResBlock(o, o, c),
                                            nn.Conv1d(o, o, 3, 2, 1) if not last else nn.Identity()]))
        self.mid = nn.ModuleList([ResBlock(dims[-1], dims[-1], c), ResBlock(dims[-1], dims[-1], c)])
        self.up = nn.ModuleList()
        rev = list(reversed(dims))
        for k, (i, o) in enumerate(zip(rev[:-1], rev[1:])):
            self.up.append(nn.ModuleList([ResBlock(2 * i, o, c), ResBlock(o, o, c), nn.ConvTranspose1d(o, o, 4, 2, 1)]))
        self.final = nn.Sequential(Conv1dBlock(dims[0], dims[0]), nn.Conv1d(dims[0], act_dim, 1))

    def forward(self, x, t, cond):
        """x (B,Ta,A), t (B,) in [0,1000) or [0,1]*1000, cond (B,C) -> (B,Ta,A)"""
        c = torch.cat([cond, self.temb(t)], -1)
        x = x.transpose(1, 2)
        hs = []
        for r1, r2, dn in self.down:
            x = r2(r1(x, c), c); hs.append(x); x = dn(x)
        for r in self.mid:
            x = r(x, c)
        for r1, r2, upm in self.up:
            x = torch.cat([x, hs.pop()], 1)
            x = upm(r2(r1(x, c), c))
        return self.final(x).transpose(1, 2)


# ───────────────────────── policy ─────────────────────────
class Policy(nn.Module):
    def __init__(self, prop_dim, tac_dim, act_dim, To=2, Ta=16, method='flow', n_phase=4):
        super().__init__()
        self.To, self.Ta, self.act_dim, self.method = To, Ta, act_dim, method
        self.enc = ObsEncoder(prop_dim, tac_dim)
        cond = self.enc.out_dim * To
        self.net = CondUnet1D(act_dim, cond)
        self.phase_head = mlp(cond, 512, n_phase)
        self.tti_head = mlp(cond, 512, 1)
        if method == 'ddpm':
            from diffusers import DDIMScheduler, DDPMScheduler
            kw = dict(num_train_timesteps=100, beta_schedule='squaredcos_cap_v2', clip_sample=True,
                      prediction_type='epsilon')
            self.train_sched = DDPMScheduler(**kw)
            self.infer_sched = DDIMScheduler(**kw)

    def heads(self, cond):
        return self.phase_head(cond), self.tti_head(cond).squeeze(-1)

    def loss(self, img, prop, tac, act):
        cond = self.enc(img, prop, tac)
        B = act.shape[0]
        noise = torch.randn_like(act)
        if self.method == 'flow':
            t = torch.sigmoid(torch.randn(B, device=act.device))           # logit-normal time
            xt = (1 - t)[:, None, None] * noise + t[:, None, None] * act
            pred = self.net(xt, t * 1000, cond)
            l_act = F.mse_loss(pred, act - noise)
        else:
            k = torch.randint(0, self.train_sched.config.num_train_timesteps, (B,), device=act.device)
            xt = self.train_sched.add_noise(act, noise, k)
            pred = self.net(xt, k.float(), cond)
            l_act = F.mse_loss(pred, noise)
        return l_act, cond

    @torch.no_grad()
    def sample(self, img, prop, tac, steps=10):
        cond = self.enc(img, prop, tac)
        B = cond.shape[0]
        x = torch.randn(B, self.Ta, self.act_dim, device=cond.device)
        if self.method == 'flow':
            for i in range(steps):
                t = torch.full((B,), i / steps, device=cond.device)
                x = x + self.net(x, t * 1000, cond) / steps
        else:
            self.infer_sched.set_timesteps(steps)
            for k in self.infer_sched.timesteps:
                eps = self.net(x, torch.full((B,), float(k), device=cond.device), cond)
                x = self.infer_sched.step(eps, k, x).prev_sample
        ph, tti = self.heads(cond)
        return x, ph.softmax(-1), tti
