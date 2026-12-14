"""Image perturbations (robustness study) and the temporal model (Algorithm 5): a GRU that aggregates the
per-frame age distributions of one tracked face, compared with single-frame, mean-pooling and EMA.

Real labelled videos of elderly people are not available, so each test face is turned into a synthetic
16-frame "video" whose frames are degraded the way a webcam degrades them (lighting drift, blur bursts,
partial occlusion, low resolution, head-roll jitter, sensor noise)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.v2.functional import gaussian_blur

from . import config as C
from .data import _MEAN, _STD
from .models import dex_outputs, predict_probs

T_FRAMES = 16


# ---------------------------------------------------------------- perturbations on (B,3,224,224) in [0,1]
def rotate(x, deg):
    """Rotate every image by its own angle (deg: tensor (B,))."""
    a = deg.to(x.device).float().deg2rad()
    theta = torch.stack([torch.stack([a.cos(), -a.sin(), torch.zeros_like(a)], 1),
                         torch.stack([a.sin(), a.cos(), torch.zeros_like(a)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def downscale(x, size):
    small = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return F.interpolate(small, size=x.shape[-2:], mode="bilinear", align_corners=False)


def perturb(x, kind, level):
    """Single, fixed-strength perturbation used for the robustness table."""
    if kind == "none":
        return x
    if kind == "brightness":                       # level = multiplicative factor (0.4 = dark room)
        return (x * level).clamp(0, 1)
    if kind == "gamma":                            # level > 1 darkens shadows, < 1 brightens
        return x.clamp(1e-6, 1) ** level
    if kind == "blur":                             # level = Gaussian sigma in pixels
        k = 2 * math.ceil(3 * level) + 1
        return gaussian_blur(x, [k, k], [level, level])
    if kind == "rotation":                         # level = in-plane head roll in degrees
        return rotate(x, torch.full((x.shape[0],), float(level)))
    if kind == "resolution":                       # level = side length of the low-res face
        return downscale(x, int(level))
    if kind == "occlusion":                        # level = fraction of the lower face covered (mask / hand)
        y = x.clone(); h = x.shape[-2]
        y[..., int(h * (1 - level)):, :] = 0.5
        return y
    raise ValueError(kind)


def normalize(x):
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def to_unit(x_uint8):
    """(B,200,200,3) uint8 -> (B,3,224,224) float in [0,1]."""
    x = x_uint8.permute(0, 3, 1, 2).float().div(255)
    return F.interpolate(x, size=(C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", antialias=True, align_corners=False)


def video_frames(x, gen):
    """Make a T-frame synthetic webcam sequence from each clean face x (B,3,224,224) in [0,1].
    Yields T tensors (B,3,224,224). Per sequence: a resolution level and a brightness random walk;
    per frame: blur bursts, occlusion bursts, roll jitter and noise."""
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, generator=gen).to(dev)
    res = torch.tensor([224, 112, 72, 48])[torch.randint(0, 4, (B,), generator=gen)]
    log_b = (r(B) - 0.5) * 0.8                                         # start brightness 0.67x .. 1.5x
    for _ in range(T_FRAMES):
        log_b = (log_b + (r(B) - 0.5) * 0.3).clamp(math.log(0.3), math.log(1.6))
        f = (x * log_b.exp().view(B, 1, 1, 1)).clamp(0, 1)
        f = rotate(f, (r(B) - 0.5) * 20)                               # +-10 deg roll
        for s in res.unique():
            m = (res == s).to(dev)
            if s < 224 and m.any():
                f[m] = downscale(f[m], int(s))
        blur = r(B) < 0.25
        if blur.any():
            f[blur] = gaussian_blur(f[blur], [9, 9], [2.0, 2.0])
        occ = r(B) < 0.2                                                # hand / object in front of the face
        if occ.any():
            f[occ, :, 112:, :] = 0.5
        f = (f + torch.randn(f.shape, generator=gen).to(dev) * 0.03).clamp(0, 1)
        yield f


@torch.no_grad()
def sequence_probs(model, cache, rows, n_rep=1, seed=0, batch=96, device="cuda"):
    """-> (len(rows)*n_rep, T, 101) per-frame softmax outputs of the frozen age CNN (flip-TTA off for speed)."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    model.eval()
    for _ in range(n_rep):
        for i in range(0, len(rows), batch):
            idx = np.sort(rows[i:i + batch])
            x = to_unit(torch.from_numpy(cache[idx]).to(device))
            seq = []
            for f in video_frames(x, gen):
                with torch.autocast("cuda", dtype=torch.float16):
                    seq.append(predict_probs(model, normalize(f), tta=False).cpu())
            out.append(torch.stack(seq, 1))
    return torch.cat(out)


# ---------------------------------------------------------------- aggregators
def agg_single(P):
    return P[:, 0]


def agg_mean(P):
    return P.mean(1)


def agg_ema(P, alpha=0.6):
    h = P[:, 0]
    for t in range(1, P.shape[1]):
        h = alpha * h + (1 - alpha) * P[:, t]
    return h


class TemporalGRU(nn.Module):
    """h_t = GRU(log p_t, h_{t-1});  q = softmax(W h_T + b)  (age distribution of the tracked face)."""

    def __init__(self, k=C.NUM_AGE_CLASSES, hidden=64):
        super().__init__()
        self.gru = nn.GRU(k, hidden, batch_first=True)
        self.out = nn.Linear(hidden, k)

    def forward(self, P):
        h, _ = self.gru(P.clamp_min(1e-6).log())
        # residual: start from the mean prediction and let the GRU correct it
        return self.out(h[:, -1]) + agg_mean(P).clamp_min(1e-6).log()


def train_gru(P, ages, epochs=30, lr=3e-3, seed=0, sigma=2.0, l1=0.1):
    from .models import age_loss
    torch.manual_seed(seed)
    net = TemporalGRU()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(P)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            loss = age_loss(net(P[b]), ages[b], sigma, l1)
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def agg_gru(net, P):
    return net(P).softmax(1)
