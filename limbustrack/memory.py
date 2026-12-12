"""What the tracker remembers of the video: the running average on a canvas a little larger than the frame, how much
every pixel flickers, and the newest frames one by one.

The canvas has the coordinates of the first frame kept, moved by the margin. All brightness is the natural logarithm of
the camera's counts, so that differences are optical densities.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .settings import StabiliserSettings

_kernels = {}


def gauss_kernel(sigma, device):
    key = (float(sigma), str(device))
    if key not in _kernels:
        r = max(1, int(np.ceil(3 * sigma)))
        x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        _kernels[key] = k / k.sum()
    return _kernels[key]


def blur(a, sigma):
    """Gaussian blur of (..., H, W), mirrored at the border"""
    if sigma <= 0:
        return a
    shape = a.shape
    H, W = shape[-2:]
    a = a.reshape(-1, 1, H, W)
    n = a.shape[0]
    k = gauss_kernel(sigma, a.device)
    r = len(k) // 2
    ry, rx = min(r, H - 1), min(r, W - 1)
    if rx == r and ry == r:
        k1 = k[None, None]
        x = F.conv1d(F.pad(a.reshape(n * H, 1, W), (r, r), mode="reflect"), k1).reshape(n, H, W)
        y = F.conv1d(F.pad(x.transpose(1, 2).reshape(n * W, 1, H), (r, r), mode="reflect"), k1)
        return y.reshape(n, W, H).transpose(1, 2).reshape(shape)
    kx, ky = k[r - rx:r + rx + 1], k[r - ry:r + ry + 1]          # a picture smaller than the kernel
    a = F.conv2d(F.pad(a, (rx, rx, 0, 0), mode="reflect"), (kx / kx.sum())[None, None, None, :])
    a = F.conv2d(F.pad(a, (0, 0, ry, ry), mode="reflect"), (ky / ky.sum())[None, None, :, None])
    return a.reshape(shape)


def blur_masked(a, mask, sigma):
    """blur of `a` inside `mask` only: what lies outside does not bleed in"""
    return blur(a * mask, sigma) / blur(mask, sigma).clamp(min=1e-3)


class Memory:
    """The running average and what goes with it, on a canvas of height Hc and width Wc."""

    def __init__(self, height, width, settings=None, device="cpu"):
        self.s = s = settings or StabiliserSettings()
        self.device = device
        self.H, self.W = height, width
        self.My, self.Mx = s.margin
        self.Hc, self.Wc = height + 2 * self.My, width + 2 * self.Mx
        zero = lambda *shape: torch.zeros(*shape, device=device)
        size, K = (self.Hc, self.Wc), s.keep_last
        self.sum, self.weight, self.count = zero(*size), zero(*size), zero(*size)      # of the log frames
        self.sum_flicker, self.count_flicker = zero(*size), zero(*size)                # squared differences from the moving average
        self.last_frames, self.last_changes = zero(K, *size), zero(K, *size)           # the newest K frames, as a ring
        self.last_index = [-1] * K                                                     # which frame sits in each place of the ring
        self.next_place = 0
        self.kept = 0
        self.background = None
        self.level = 0.0
        self._maps = None

    def mean(self):
        return self.sum / self.weight.clamp(min=1e-6)

    # ---------------------------------------------------------------- handing over
    def pack(self, frame_index):
        """a copy small enough to pass on many times a second (half precision where that is enough)"""
        mean = self.mean()
        flicker = torch.log(self.sum_flicker / self.count_flicker.clamp(min=1) + 1e-9)
        flicker = torch.where(self.count_flicker >= 2, flicker, torch.full_like(mean, float("nan")))
        half = torch.float16
        return dict(mean=mean.clone(), count=self.count.clamp(max=32000).to(torch.int16), flicker=flicker.to(half),
                    last_frames=(self.last_frames - mean[None]).to(half), last_changes=self.last_changes.to(half),
                    last_index=list(self.last_index), next_place=self.next_place, kept=self.kept, frame=frame_index)

    def unpack(self, packed):
        """take over what another Memory packed"""
        at = lambda name: packed[name].to(self.device, non_blocking=True)
        mean, flicker = at("mean"), at("flicker").float()
        known = torch.isfinite(flicker)
        self.sum.copy_(mean)
        self.weight.fill_(1.0)
        self.count.copy_(at("count").float())
        self.count_flicker.copy_(known.float() * 2)
        self.sum_flicker.copy_(torch.where(known, torch.exp(flicker), torch.zeros_like(flicker)) * 2)
        self.last_frames.copy_(mean[None] + at("last_frames").float())
        self.last_changes.copy_(at("last_changes").float())
        self.last_index, self.next_place, self.kept = list(packed["last_index"]), packed["next_place"], packed["kept"]
        self._maps = None
        return packed["frame"]

    # ---------------------------------------------------------------- what is read from it
    @torch.no_grad()
    def maps(self):
        """(darkness, motion, seen), each (Hc, Wc): the optical density of the average against the background fitted to
        it; how much each pixel flickers, in robust standard deviations of the picture; and where enough frames were
        averaged."""
        if self._maps is not None:
            return self._maps
        s = self.s
        need = min(self.kept, s.min_count)
        if self.kept >= 2 * s.min_count:
            need = min(max(s.min_count, 0.5 * self.kept), s.enough)
        seen = self.count >= need
        inside = seen.float()
        mean = self.mean()
        self.background = self._fit_background(mean, inside)
        darkness = (self.background - mean) * inside
        if seen.any():
            self.level = float(mean[seen][::11].median())
        flicker = torch.log(self.sum_flicker / self.count_flicker.clamp(min=1) + 1e-9)
        known = seen & (self.count_flicker >= 2)
        if known.any():
            sample = flicker[known][::11]
            middle = sample.median()
            spread = 1.4826 * (sample - middle).abs().median() + 1e-6
            motion = ((flicker - middle) / spread) * known.float()
        else:
            motion = torch.zeros_like(flicker)
        self._maps = (darkness, motion, seen)
        return self._maps

    def _fit_background(self, mean, inside):
        """the brightness the tissue would have without vessels: first an upper envelope of the average at quarter size
        (a grey closing), then the local mean over the pixels that are hardly darker than it"""
        s, q, big = self.s, 4, 1e3
        known = F.avg_pool2d(inside[None, None], q)
        small = F.avg_pool2d((mean * inside)[None, None], q) / known.clamp(min=1e-3)
        known = (known > 0.5).float()
        small = blur_masked(small[0, 0], known[0, 0], 1.0)[None, None]
        up = F.max_pool2d(small * known - big * (1 - known), s.close, stride=1, padding=s.close // 2)
        up = torch.where(up < -big / 2, small, up)
        envelope = -F.max_pool2d(-(up * known) - big * (1 - known), s.close, stride=1, padding=s.close // 2)
        envelope = torch.where(envelope > big / 2, small, envelope)
        dark = (envelope - small)[0, 0]
        mask = known[0, 0] > 0
        if mask.any():
            sample = dark[mask]
            middle = sample.median()
            spread = 1.4826 * (sample - middle).abs().median() + 1e-6
            tissue = ((dark < middle + s.background_cut * spread) & mask).float()
            near = blur(tissue, s.background_blur)
            fit = blur(small[0, 0] * tissue, s.background_blur) / near.clamp(min=1e-3)
            far = (near < 0.03).float()                                        # no tissue nearby: the envelope
            fit = fit * (1 - far) + blur_masked(envelope[0, 0], known[0, 0], s.background_blur) * far
        else:
            fit = envelope[0, 0]
        return F.interpolate(fit[None, None], size=(self.Hc, self.Wc), mode="bilinear", align_corners=False)[0, 0]

    @torch.no_grad()
    def planes(self):
        """what the tracer's network reads, (3 + 2 K, Hc, Wc), and `seen`: darkness, motion, the background's shape, the
        newest K frames and how each of them differs from the moving average (oldest first)"""
        darkness, motion, seen = self.maps()
        K = self.s.keep_last
        order = [(self.next_place + i) % K for i in range(K)]
        have = torch.tensor([self.last_index[i] >= 0 for i in order], device=self.device).float()[:, None, None]
        inside = seen.float()
        frames = (self.last_frames[order] - self.level) * inside[None] * have
        changes = self.last_changes[order] * inside[None] * have
        fixed = [darkness[None], motion.clamp(-8, 30)[None], ((self.background - self.level) * inside)[None]]
        return torch.cat(fixed + [frames, changes]), seen

    def to_frame(self, x, y, placement):
        """canvas position -> position in the raw frame with this placement (the dict Stabiliser.push returned)"""
        cx, cy = self.W / 2, self.H / 2
        c, s = math.cos(placement["rot"]), math.sin(placement["rot"])
        ux, uy = x - self.Mx - placement["dx"] - cx, y - self.My - placement["dy"] - cy
        return c * ux + s * uy + cx, -s * ux + c * uy + cy
