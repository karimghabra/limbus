"""Holding the eye still, frame by frame: every frame is placed on the running average with what came before it.

    stabiliser = Stabiliser(height, width)
    placement = stabiliser.push(frame)      # dict(kept, placed, dx, dy, rot, match, sharp, why, ...)
    stabiliser.memory                       # the running average (memory.Memory)

A frame is matched on its vessels: the detail between two blur widths is cross-correlated with the same detail of the
average over the whole canvas, so a blink or a jump of the eye needs no special case. The match is then repeated in
2 x 6 parts of the frame, through which a shift and a small rotation are fitted. A frame that fits nowhere, was taken
while the eye moved fast, or is blurred is left out; `why` says so ("no match", "moving", "blurred").
"""
import numpy as np
import torch
import torch.nn.functional as F

from .memory import Memory, blur, blur_masked


def _peaks(corr, extra=None):
    """the highest point of each correlation surface (n, H, W), which wraps around, to a fraction of a pixel (a parabola
    through its neighbours): rows of x, y, value, and `extra` (n, m) copied along so that the device is read once"""
    n, H, W = corr.shape
    i = torch.argmax(corr.reshape(n, -1), 1)
    py, px = i // W, i % W
    ys = torch.stack([(py - 1) % H, py, (py + 1) % H], 1)
    xs = torch.stack([(px - 1) % W, px, (px + 1) % W], 1)
    v = corr[torch.arange(n, device=corr.device)[:, None, None], ys[:, :, None], xs[:, None, :]].double()
    off = lambda a, b, c: (0.5 * (a - c) / (a - 2 * b + c - 1e-12)).clamp(-0.5, 0.5)
    y = py + off(v[:, 0, 1], v[:, 1, 1], v[:, 2, 1])
    x = px + off(v[:, 1, 0], v[:, 1, 1], v[:, 1, 2])
    y = torch.where(y > H / 2, y - H, y)
    x = torch.where(x > W / 2, x - W, x)
    out = torch.stack([x, y, v[:, 1, 1]], 1)
    if extra is not None:
        out = torch.cat([out, extra.double()], 1)
    return out.cpu().numpy()


class Stabiliser:
    def __init__(self, height, width, settings=None, device="cpu"):
        self.memory = m = Memory(height, width, settings, device)
        self.s = s = m.s
        self.device, self.H, self.W = device, height, width
        self.frames = 0                        # frames pushed
        self.sharpest = 0.0
        self.last_shift = None                 # of the frame before, when it was placed
        self.log = []                          # one placement per frame pushed
        self.moving = torch.zeros(m.Hc, m.Wc, device=device)
        self.ref = None                        # the average's detail, its transform, size and mask
        hann = lambda n: torch.hann_window(n, periodic=False, device=device)
        self.window = (hann(height)[:, None] ** 0.5) * (hann(width)[None, :] ** 0.5)
        ty, tx = s.tiles
        self.th, self.tw = height // ty, width // tx
        self.tile_at = [(i * self.th, j * self.tw) for i in range(ty) for j in range(tx)]
        self.tile_centre = np.array([[(j + 0.5) * self.tw, (i + 0.5) * self.th] for i in range(ty) for j in range(tx)])
        self.tile_window = hann(self.th)[:, None] * hann(self.tw)[None, :]
        self.yy, self.xx = torch.meshgrid(torch.arange(m.Hc, device=device, dtype=torch.float32),
                                          torch.arange(m.Wc, device=device, dtype=torch.float32), indexing="ij")

    # ---------------------------------------------------------------- matching
    def _detail(self, frame):
        a, b = self.s.band
        return blur(frame, a) - blur(frame, b)

    def _sharpness(self, frame):
        a, b = self.s.fine
        return ((blur(frame, a) - blur(frame, b))[8:-8, 8:-8] ** 2).mean()

    def _match_whole(self, detail, sharp):
        """(shift x, shift y, correlation there, sharpness) of a frame against the average"""
        m = self.memory
        on_canvas = torch.zeros(m.Hc, m.Wc, device=self.device)
        on_canvas[m.My:m.My + self.H, m.Mx:m.Mx + self.W] = detail * self.window
        corr = torch.fft.irfft2(self.ref["fft"] * torch.conj(torch.fft.rfft2(on_canvas)), s=(m.Hc, m.Wc))
        norm = self.ref["norm"] * torch.linalg.vector_norm(on_canvas)
        x, y, peak, norm, sharp = _peaks(corr[None], torch.stack([norm, sharp])[None])[0]
        return float(x), float(y), float(peak) / (float(norm) + 1e-12), float(sharp)

    def _match_tiles(self, detail, sx, sy):
        """(n, 2) shifts and (n,) correlations of the parts of the frame, around the shift of the whole"""
        m, th, tw = self.memory, self.th, self.tw
        ix, iy = int(round(sx)), int(round(sy))
        zero = torch.zeros(th, tw, device=self.device)
        A, B, cover = [], [], []
        for y0, x0 in self.tile_at:
            cy, cx = m.My + iy + y0, m.Mx + ix + x0
            if cy < 0 or cx < 0 or cy + th > m.Hc or cx + tw > m.Wc:
                A.append(zero), B.append(zero), cover.append(None)
                continue
            cover.append(self.ref["mask"][cy:cy + th, cx:cx + tw].mean())
            A.append(self.ref["detail"][cy:cy + th, cx:cx + tw] * self.tile_window)
            B.append(detail[y0:y0 + th, x0:x0 + tw] * self.tile_window)
        A, B = torch.stack(A), torch.stack(B)
        corr = torch.fft.irfft2(torch.fft.rfft2(A) * torch.conj(torch.fft.rfft2(B)), s=(th, tw))
        norm = torch.linalg.vector_norm(A, dim=(1, 2)) * torch.linalg.vector_norm(B, dim=(1, 2))
        covered = torch.stack([c if c is not None else zero[0, 0] for c in cover])
        peak = _peaks(corr, torch.stack([norm, covered], 1))
        good = np.array([c is not None for c in cover]) & (peak[:, 4] > 0.9)
        return np.c_[ix + peak[:, 0], iy + peak[:, 1]], np.where(good, peak[:, 2] / (peak[:, 3] + 1e-12), 0.0)

    def _fit_rigid(self, shifts, match, sx, sy):
        """shift and rotation through the shifts of the parts that agree with the whole"""
        s = self.s
        ok = (match >= s.tile_match) & (np.hypot(shifts[:, 0] - sx, shifts[:, 1] - sy) <= s.tile_max)
        if ok.sum() < 4:
            return sx, sy, 0.0
        q = self.tile_centre[ok] - np.array([self.W / 2, self.H / 2])
        A, b = np.zeros((2 * len(q), 3)), np.zeros(2 * len(q))
        A[0::2, 0], A[0::2, 2], b[0::2] = 1, -q[:, 1], shifts[ok, 0]
        A[1::2, 1], A[1::2, 2], b[1::2] = 1, q[:, 0], shifts[ok, 1]
        w = np.repeat(np.sqrt(match[ok]), 2)
        fit = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
        return float(fit[0]), float(fit[1]), float(fit[2])

    def _warp(self, frame, sx, sy, rot):
        """the frame on the canvas, and where it covers it"""
        m, cx, cy = self.memory, self.W / 2, self.H / 2
        c, s = np.cos(rot), np.sin(rot)
        ux, uy = self.xx - m.Mx - sx - cx, self.yy - m.My - sy - cy
        fx, fy = c * ux + s * uy + cx, -s * ux + c * uy + cy
        grid = torch.stack([2 * fx / (self.W - 1) - 1, 2 * fy / (self.H - 1) - 1], -1)[None]
        out = F.grid_sample(frame[None, None], grid, mode="bicubic", padding_mode="zeros", align_corners=True)[0, 0]
        return out, (fx >= 1) & (fx <= self.W - 2) & (fy >= 1) & (fy <= self.H - 2)

    def _renew_reference(self):
        m = self.memory
        mask = (m.count > 0).float()
        mean = m.mean()
        a, b = self.s.band
        detail = (blur_masked(mean, mask, a) - blur_masked(mean, mask, b)) * mask
        self.ref = dict(detail=detail, mask=mask, fft=torch.fft.rfft2(detail), norm=torch.linalg.vector_norm(detail))

    # ---------------------------------------------------------------- one frame
    @torch.no_grad()
    def push(self, frame):
        s, m = self.s, self.memory
        t = self.frames
        self.frames += 1
        if not isinstance(frame, torch.Tensor):
            frame = torch.as_tensor(np.asarray(frame, np.float32))
        frame = torch.log(frame.to(self.device, non_blocking=True).float().clamp(min=1.0))
        place = dict(t=t, kept=False, placed=False, dx=np.nan, dy=np.nan, rot=0.0, match=np.nan, sharp=np.nan,
                     moved=0.0, weight=0.0, for_flow=False, why="")
        self.log.append(place)
        sharp = self._sharpness(frame)
        if self.ref is None:
            sharp, sx, sy, rot = float(sharp), 0.0, 0.0, 0.0
            place.update(dx=0.0, dy=0.0, match=1.0, sharp=sharp, placed=True)
        else:
            detail = self._detail(frame)
            sx, sy, match, sharp = self._match_whole(detail, sharp)
            place.update(match=match, sharp=sharp)
            if match < s.match_min:
                place["why"] = "no match"
                self.last_shift = None
                return place
            sx, sy, rot = self._fit_rigid(*self._match_tiles(detail, sx, sy), sx, sy)
            moved = np.hypot(sx - self.last_shift[0], sy - self.last_shift[1]) if self.last_shift else 0.0
            self.last_shift = (sx, sy)
            place.update(dx=sx, dy=sy, rot=rot, placed=True, moved=float(moved))
            if moved > s.move_max:
                place["why"] = "moving"
                return place
            if sharp < s.sharp_min * self.sharpest:
                place["why"] = "blurred"
                self.sharpest = max(self.sharpest * 0.999, sharp)
                return place
        self.sharpest = max(self.sharpest * 0.999, sharp)
        if self.last_shift is None:
            self.last_shift = (sx, sy)
        first = m.kept == 0
        weight = 1.0 if first else float(min(1.0, (s.move_soft / max(place["moved"], 1e-6)) ** 2))
        for_flow = first or place["moved"] <= s.move_flow
        self._add(*self._warp(frame, sx, sy, rot), t, weight, for_flow)
        self._renew_reference()
        place.update(kept=True, weight=weight, for_flow=for_flow)
        return place

    def _add(self, frame, covered, t, weight, for_flow):
        """a placed frame into the memory"""
        s, m = self.s, self.memory
        cover = covered.float()
        if m.kept == 0:
            level = 0.0
            change = torch.zeros_like(frame)
            shown = frame * cover
            self.moving = shown.clone()
        else:
            mean = m.mean()
            both = covered & (m.count > 0)
            level = torch.where(both, frame - mean, torch.full_like(frame, float("nan")))[::7, ::7]
            level = torch.nan_to_num(torch.nanmedian(level), nan=0.0)          # the lamp's flicker leaves with it
            if for_flow:
                shown = torch.where(covered, frame - level, mean)
                known = both.float()
                change = (self.moving - shown) * known                         # positive where this frame is darker
                change = (change - blur_masked(change, known, s.highpass)) * known
                m.sum_flicker += change * change
                m.count_flicker += known
                rate = torch.maximum(1.0 / (m.count + 1.0), torch.full_like(m.count, 1.0 / s.forget))
                self.moving = torch.where(both, self.moving + rate * (shown - self.moving),
                                          torch.where(covered, shown, self.moving))
            else:                                                              # a pixel this frame shows first starts here, not at 0
                self.moving = torch.where(covered & (m.count == 0), frame - level, self.moving)
        if for_flow:
            i = m.next_place
            m.last_frames[i], m.last_changes[i], m.last_index[i] = shown, change, t
            m.next_place = (i + 1) % s.keep_last
        m.sum += weight * (frame - level) * cover
        m.weight += weight * cover
        m.count += cover
        m.kept += 1
        m._maps = None
