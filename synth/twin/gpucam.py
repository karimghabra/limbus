"""The twin's frame renderer in torch (synth.twin.video.SmearRenderer's computation, step for step), on the graphics
card when there is one and on the processor otherwise.

synth.camera.Renderer.transmission splats the red cells onto a 2x supersampled grid per depth slab, blurs each slab
(the cell footprint, then the optical blur of the slab's depth at four levels of the globe's sagitta) and composites
the slabs from the surface down. On a strip of the full sensor width that is about 20 s per frame on three processor
threads, nearly all of it in the blurs. Here the splat, the blurs, the exponentials and the compositing run in
torch; the texture and glints and the sensor stay as they are; the cells' projection, culling and layer slip
(video.run's cells_at) also run on the device (prepare), in single precision. The Gaussian kernels are cut at 4
sigma with reflected borders, as OpenCV's float blur.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn.functional as F
from . import video as _twin


def _kernel(sigma, dev):
    r = max(1, int(math.ceil(4.0 * sigma)))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


# Sigma (px) from which a blur is made on a coarser grid. Off unless a parameter set asks for it
# (render["coarse_blur_from"], set by video.run), so that the earlier sets render as they did.
COARSE_FROM = float("inf")


def gaussian(t, sigma):
    """Separable Gaussian blur of a (H, W) tensor, reflected borders (as cv2.GaussianBlur with ksize from sigma).
    A wide blur (a slab far from the focal plane: tens of fine pixels, every slab of every sub-exposure) is made on a
    grid coarser by a power of two on which its sigma is 3-6 px: block means, the rest of the blur there, bilinear back.
    The means and the interpolation are a blur of f^2 / 4 px^2 themselves, taken off the sigma; the result is within
    a few 1e-3 of the full-grid blur, at a hundredth of its cost."""
    if sigma >= COARSE_FROM:
        f = 2 ** int(math.floor(math.log2(sigma / 3.0)))
        H, W = t.shape
        ph, pw = (-H) % f, (-W) % f
        x = F.pad(t[None, None], (0, pw, 0, ph), mode="reflect") if (ph or pw) else t[None, None]
        small = gaussian(F.avg_pool2d(x, f)[0, 0], math.sqrt(sigma * sigma - 0.25 * f * f) / f)
        return F.interpolate(small[None, None], scale_factor=f, mode="bilinear", align_corners=False)[0, 0, :H, :W]
    k, r = _kernel(sigma, t.device)
    H, W = t.shape
    x = t[None, None]
    rw, rh = min(r, W - 1), min(r, H - 1)
    if rw < r or rh < r:                                # a kernel wider than the image: cut it (tiny previews only)
        k = k[r - min(rw, rh):r + min(rw, rh) + 1]; k = k / k.sum(); r = rw = rh = min(rw, rh)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k[None, None, None, :])
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k[None, None, :, None])
    return x[0, 0]


class TorchRenderer(_twin.SmearRenderer):
    def __init__(self, scene, network, rng, motion, supersample=2, device=None):
        super().__init__(scene, network, rng, motion, supersample)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._surface = torch.as_tensor(self.surface_depth, device=self.dev)
        lv = self.sag_levels
        self._flat = bool(lv[-1] - lv[0] < 2.0)
        if not self._flat:
            pos = torch.clamp((self._surface - float(lv[0])) / float(lv[1] - lv[0]), 0, len(lv) - 1 - 1e-6)
            self._k = pos.floor().long()
            self._w = (pos - self._k).float()
        self._wts = [float(w) for w in self.weights]
        self._tau = [float(-self.scene.optics.double_pass * t) for t in self.tau_per_cell]

    def _blur_across_field_t(self, t, depth, focus):
        lv = self.sag_levels
        if self._flat:
            sigma = self.blur_sigma(depth + lv[0], focus)
            return gaussian(t, sigma) if sigma > 0.3 else t
        blurred = []
        for sag in lv:
            sigma = self.blur_sigma(depth + sag, focus, scatter_depth=depth)
            blurred.append(gaussian(t, sigma) if sigma > 0.3 else t)
        st = torch.stack(blurred)                                           # (4, H, W)
        a = torch.gather(st, 0, self._k[None])[0]
        b = torch.gather(st, 0, (self._k + 1)[None])[0]
        return (1 - self._w) * a + self._w * b

    def project_t(self, x, frame_time):
        """synth's Renderer.project on the device: (N, 3) float32 tissue points -> (N, 2) fine-grid pixel coordinates."""
        dx, dy, rotation, _ = self.motion.at(frame_time)
        Rg = float(self.scene.optics.eye_radius_um)
        u = x[:, 0] - float(self.centre_um[0]); v = x[:, 1] - float(self.centre_um[1])
        r = torch.hypot(u, v)
        scale = torch.where(r > 1e-9, (Rg - x[:, 2]) * torch.sin(r / Rg) / torch.clamp(r, min=1e-9), torch.ones_like(r))
        h, w = self.shape
        um = float(self.scene.anatomy.um_per_px)
        qx = u * scale / um; qy = v * scale / um                              # relative to the frame's centre
        c, s_ = math.cos(rotation), math.sin(rotation)
        px = c * qx - s_ * qy + w / 2 + float(dx); py = s_ * qx + c * qy + h / 2 + float(dy)
        return torch.stack([px, py], 1) * self.ss + (self.ss - 1) / 2.0

    def positions_t(self, rc, stretch=None, lanes=None):
        """twin.cell_positions on the device: the cells to draw, (N, 3) float32 (flattened lumens, aggregates in
        lanes, the stretches hidden at junctions)."""
        dev = self.dev
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=dev)
        i64 = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.int64), device=dev)
        G = getattr(self, "_geo", None)
        if G is None or G["rc"] is not rc:
            g = rc.geo
            E = len(rc.length)
            G = self._geo = dict(rc=rc, centre=f32(g.centre), normal=f32(g.normal), binormal=f32(g.binormal), width=f32(g.width), start=i64(g.start),
                                 count=i64(g.count), core=f32(rc.core), length=f32(rc.length), tu=f32(rc.trim_u), tv=f32(rc.trim_v),
                                 k=f32(np.ones(E) if stretch is None else stretch),
                                 sq=f32(np.zeros(E) if getattr(rc, "soft_q", None) is None else rc.soft_q),
                                 sk=f32(np.ones(E) if getattr(rc, "soft_k", None) is None else rc.soft_k),
                                 ln=i64(np.ones(E) if lanes is None else lanes.n), lz=i64(np.ones(E) if lanes is None else lanes.nz), loff=f32(np.zeros((E, 1)) if lanes is None else lanes.offset),
                                 zoff=None if getattr(rc, "zoff", None) is None else f32(rc.zoff))
            vol = None if lanes is None else getattr(lanes, "vol", None)
            if vol is not None:                               # lane offsets along the blood's volume (twin.VolumeTable)
                G.update(vcn=f32(vol.cn), vkey=torch.as_tensor(np.ascontiguousarray(vol.sorted_key), device=dev, dtype=torch.float64),
                         vidx=i64(vol.sorted_idx), voff=torch.as_tensor(vol.off, device=dev, dtype=torch.float64))
        e, s, rf, th = i64(rc.edge), f32(rc.s), f32(rc.rfrac), f32(rc.theta)
        cos = torch.cos(th)
        n = G["ln"][e]
        lane = torch.minimum(torch.clamp((0.5 * (rf * cos + 1.0) * n + torch.remainder(rf * 977.0, 1.0) - 0.5).long(), min=0), n - 1)
        nz = G["lz"][e]                                       # lanes through the depth as well (twin.Lanes.lane)
        lane = lane + n * torch.minimum(torch.clamp((0.5 * (rf * torch.sin(th) + 1.0) * nz + torch.remainder(rf * 431.0, 1.0) - 0.5).long(), min=0), nz - 1)
        L = G["length"][e]
        if "vcn" in G:                                        # twin.VolumeTable.shift on the device
            st, last = G["start"][e], G["start"][e] + G["count"][e] - 1
            i0 = torch.minimum(torch.clamp(st + torch.round(s).long(), min=0), last)
            v = torch.remainder(G["vcn"][i0] + G["loff"][e, lane], torch.clamp(L, min=1e-9))
            k = torch.searchsorted(G["vkey"], (G["voff"][e] + v.double()).contiguous())
            idx = torch.minimum(torch.maximum(G["vidx"][torch.clamp(k, max=len(G["vidx"]) - 1)], st), last)
            sd = (idx - st).float()
        else:
            sd = torch.remainder(s + G["loff"][e, lane], torch.clamp(L, min=1e-9)) if lanes is not None else s
            idx = G["start"][e] + torch.minimum(torch.clamp(torch.round(sd).long(), min=0), G["count"][e] - 1)
        if lanes is not None:                                 # the soft end of the hidden stretch (twin.Lanes.drawn)
            tu, tv = G["tu"][e], G["tv"][e]
            u = torch.remainder(rf * 613.0, 1.0)
            a = torch.where(tu > 0, torch.clamp((sd - 0.75 * tu) / (0.5 * tu + 1e-9), 0.0, 1.0), torch.ones_like(sd))
            b = torch.where(tv > 0, torch.clamp((L - 0.75 * tv - sd) / (0.5 * tv + 1e-9), 0.0, 1.0), torch.ones_like(sd))
            shown = (u < a) & (u < b)
        else:
            shown = (sd >= G["tu"][e]) & (sd <= L - G["tv"][e])
        # soft column edges (twin.soften_lumen): the radial position, not the lane or the speed, changes
        rs = G["sk"][e] * torch.sqrt(torch.clamp(1.0 - torch.clamp(1.0 - rf * rf, min=0.0) ** (1.0 / (G["sq"][e] + 1.0)), min=0.0))
        r = rs * G["core"][e] * G["width"][idx]
        k = G["k"][e]
        sin = torch.sin(th)
        pos = G["centre"][idx] + (r * cos * k)[:, None] * G["normal"][idx] + (r * sin / k)[:, None] * G["binormal"][idx]
        if G["zoff"] is not None:                             # drawn at the optical depth (twin.dip_offsets)
            pos[:, 2] += G["zoff"][idx]
        J = getattr(rc, "junctions", None)
        if J is None:
            return pos[shown]
        # lumens merged at junctions by position (junctions.Junctions.hidden_np, on the device)
        if "jt" not in G:
            G.update(jt=torch.as_tensor(J.table, device=dev), joff=i64(J.off), jrows=i64(J.rows), jds=f32(J.ds),
                     jcaps=[f32(c) for c in J.cap_sets])
        NA = 16
        ai = torch.clamp(((rs * cos + 1.0) * 0.5 * NA).long(), 0, NA - 1)
        bi = torch.clamp(((rs * sin + 1.0) * 0.5 * NA).long(), 0, NA - 1)
        hid = torch.zeros_like(shown)
        for end in (0, 1):
            off = G["joff"][e, end]
            dist = sd if end == 0 else L - sd
            row = torch.floor(dist / G["jds"][e, end]).long()
            m = (off >= 0) & (row >= 0) & (row < G["jrows"][e, end])
            at = torch.where(m, off + (row * NA + ai) * NA + bi, torch.zeros_like(off))
            hid |= m & (G["jt"][at] > 0)
        pos = pos[shown & ~hid]
        if G["jcaps"]:
            pos = torch.cat([pos, G["jcaps"][int(math.floor(rc.t / max(J.dt, 1e-9))) % len(G["jcaps"])]])
        return pos

    def prepare(self, xyz, t, slip, W, H, cull_px):
        """What video.run does with the cells' positions before a sub-exposure, on the device: drop the cells that
        cannot reach the frame, add the layer slip. xyz: (N, 3) numpy or tensor; returns a float32 tensor."""
        x = xyz if torch.is_tensor(xyz) else torch.as_tensor(np.ascontiguousarray(xyz, dtype=np.float32), device=self.dev)
        q = self.project_t(x, t * self.scene.optics.fps) / self.ss
        x = x[(q[:, 0] > -cull_px) & (q[:, 0] < W + cull_px) & (q[:, 1] > -cull_px) & (q[:, 1] < H + cull_px)].clone()
        z = x[:, 2]
        w1 = torch.clamp((260.0 - z) / 30.0, 0, 1); w0 = torch.clamp((120.0 - z) / 20.0, 0, 1)
        d = torch.zeros((len(x), 2), device=self.dev)
        for part, wgt in ((slip.parts[0], w1), (slip.parts[1], w0)):
            T = np.array([f(t) for f in part["ft"]]) - part["mean"]
            for c in range(2):
                kx, ky, ph = (torch.as_tensor(a, device=self.dev, dtype=torch.float32) for a in part["fx"][c])
                phi = math.sqrt(2 / 12) * torch.cos(x[:, 0:1] * kx[None] + x[:, 1:2] * ky[None] + ph[None]).sum(1)
                d[:, c] += wgt * float(part["scale"] * T[c]) * (1.0 + 0.35 * phi)
        x[:, :2] += d
        return x

    def transmission_t(self, xyz, frame_time, weights=None):
        h, w = self.fine
        dev = self.dev
        nl = len(self.slab_depth)
        x = xyz if torch.is_tensor(xyz) else torch.as_tensor(np.ascontiguousarray(xyz, dtype=np.float32), device=dev)
        q = self.project_t(x, frame_time)
        inside = (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
        q, z = q[inside], x[inside, 2]
        if not hasattr(self, "_edges_t") or len(self._edges_t) != nl + 1:
            self._edges_t = torch.as_tensor(np.asarray(self.slab_edges, np.float32), device=dev)
        unit = torch.ones(len(q), device=dev) if weights is None else torch.as_tensor(np.asarray(weights, np.float32), device=dev)[inside]
        if self.SOFT_SLABS:                                   # shared between two slabs (twin.slab_split)
            if not hasattr(self, "_mid_t") or len(self._mid_t) != nl:
                self._mid_t = torch.as_tensor(np.asarray(self.slab_depth, np.float32), device=dev)
            c = self._mid_t
            j = torch.clamp(torch.searchsorted(c, z.contiguous()) - 1, 0, nl - 2)
            f = torch.clamp((z - c[j]) / torch.clamp(c[j + 1] - c[j], min=1e-9), 0.0, 1.0)
            slab = torch.cat([j, j + 1]); q = torch.cat([q, q]); unit = torch.cat([unit * (1 - f), unit * f])
        else:
            slab = torch.clamp(torch.searchsorted(self._edges_t, z.contiguous()) - 1, 0, nl - 1)       # as np.searchsorted (side left)
        _, _, _, focus = self.motion.at(frame_time)
        x0 = q[:, 0].floor(); y0 = q[:, 1].floor()
        fx = q[:, 0] - x0; fy = q[:, 1] - y0
        base = slab * (h * w) + y0.long() * w + x0.long()
        grid = torch.zeros(nl * h * w, device=dev)
        grid.index_add_(0, base, (1 - fx) * (1 - fy) * unit)
        grid.index_add_(0, base + 1, fx * (1 - fy) * unit)
        grid.index_add_(0, base + w, (1 - fx) * fy * unit)
        grid.index_add_(0, base + w + 1, fx * fy * unit)
        grid = grid.view(nl, h, w)
        occupied = (torch.bincount(slab[unit > 0], minlength=nl) > 0).cpu().numpy()
        detected = torch.full((h, w), float(1 - self.returning[0]), device=dev)
        through = torch.ones((h, w), device=dev)
        od = torch.zeros((h, w), device=dev) if self.OD_BLUR else None
        for b in range(nl):
            share = float(self.returning[b] - self.returning[b + 1])
            if occupied[b]:
                counts = gaussian(grid[b], self.footprint_sigma)
                absorbed = torch.zeros_like(counts)
                for wt, tau in zip(self._wts, self._tau):
                    absorbed += wt * (1.0 - torch.exp(tau * counts))
                t = torch.where(counts > 1e-4, 1.0 - absorbed, torch.ones_like(counts))
                if od is not None:                        # OD_BLUR: the slab's density blurred, the densities summed
                    od = od + self._blur_across_field_t(-torch.log(torch.clamp(t, min=1e-6)), float(self.slab_depth[b]), focus)
                    through = torch.exp(-od)
                else:
                    through = through * self._blur_across_field_t(t, float(self.slab_depth[b]), focus)
            detected = detected + share * through
        return detected + float(self.returning[-1]) * through

    def transmission(self, xyz, frame_time, weights=None):
        return self.transmission_t(xyz, frame_time, weights).cpu().numpy()

    def line_smear(self, t, Kn):
        """Correlation of t with the line kernel Kn (numpy, odd square). A short line as a convolution; a long one (a
        large gaze shift moves the image hundreds of pixels in an exposure) as the sum of shifted copies over the
        kernel's few non-zero taps: the convolution library takes gigabytes of workspace for a kernel 100+ px wide."""
        r = Kn.shape[0] // 2
        x = F.pad(t[None, None], (r, r, r, r), mode="reflect")
        if r <= 8:
            return F.conv2d(x, torch.as_tensor(Kn, device=self.dev)[None, None])[0, 0]
        x = x[0, 0]
        H, W = t.shape
        out = torch.zeros_like(t)
        for i, j in np.argwhere(Kn > 1e-7):
            out += float(Kn[i, j]) * x[i:i + H, j:j + W]
        return out

    def expose(self, frame_index, cells_at):
        o = self.scene.optics
        period = 1.0 / o.fps
        frac = o.exposure_s / period
        h, w = self.shape
        smear = self.path_length(frame_index, frac)
        n_sub = int(np.clip(math.ceil(smear / self.SMEAR_STEP_PX), 3, self.MAX_SUB))
        total = torch.zeros(self.fine, device=self.dev)
        texture = np.zeros(self.shape, np.float32)
        glint = np.zeros(self.shape, np.float32)
        for j in range(n_sub):
            t_rel = (j + 0.5) / n_sub * o.exposure_s
            got = cells_at(frame_index * period + t_rel)
            xyz, weights = got if isinstance(got, tuple) else (got, None)
            tr = self.transmission_t(xyz, frame_index + t_rel / period, weights)
            tx, gl = self.tissue_maps(frame_index + t_rel / period)
            # the stretch of the path this sub-exposure stands for (twin.SmearRenderer.SMEAR_LINE)
            ends = self.motion.at(frame_index + frac * j / n_sub), self.motion.at(frame_index + frac * (j + 1) / n_sub)
            K = self.smear_kernel(*ends)
            if K is not None:
                import cv2
                tr = self.line_smear(tr, self.smear_kernel(*ends, scale=self.ss))
                tx = cv2.filter2D(tx, -1, K, borderType=cv2.BORDER_REFLECT); gl = cv2.filter2D(gl, -1, K, borderType=cv2.BORDER_REFLECT)
            total += tr; texture += tx; glint += gl
        texture /= n_sub; glint /= n_sub
        self.last_texture, self.last_n_sub = texture, n_sub
        detected = self.halo(F.avg_pool2d((total / n_sub)[None, None], self.ss)[0, 0].cpu().numpy())        # as cv2 INTER_AREA at an integer factor
        t = frame_index * period
        flicker = 1.0 + o.flicker_amplitude * np.sin(2 * np.pi * o.flicker_hz * t + self.flicker_phase) \
            + o.flicker_white * self.rng.standard_normal()
        return detected * texture * self.light * flicker, glint * flicker
