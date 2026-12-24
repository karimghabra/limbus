"""How a vessel at depth z darkens the image: the fitted light law of the one-eye renderer, and V4.1's as an option.

    from synth.oneeye import light
    light.Light()                          # the fitted law with its in-pass halo (the default)
    light.Light(vessels="v41")             # V4.1's law: double pass, a veil of the depth, the scatter blur
    light.contrast(z_um=220, d_um=80)      # the law's peak contrast of one straight vessel (no camera, no texture)

The law (Light.vessels = "mc"), per depth slab z, with T1 the slab's single-pass transmission (the cells' absorption at
mu_scale x the literature's whole-blood absorption, light_params.json's "blood_mua_hct45", no double pass):

    out = 1 - Ao(z) [1 - ((1 - f) G(s1) + f G(s2)) * T1]           the light's way out, camera side
    in  = 1 - Ai(z) [1 - shift_D(z) G(si) * T1]                     the light's way in, lamp side (the halo)
    detected = product over slabs of out x in                       (no separate veil: Ao carries it)

G(s) also carries the camera's point spread and each pixel's defocus (sigma in quadrature). The transmission is blurred,
not its optical density: each detected path crosses the vessel once on its way out, at one place. The parameters, at
the depths of light_params.json (interpolated linearly in depth, the blurs log-linearly), were fitted to a Monte Carlo
reference of the eye wall (layers, scattering and absorption from the literature: docs/synthetic_conjunctiva_anatomy.md
§13.4) for a lamp 45° from the camera's axis; D runs along the beam's direction on the image, scaled by the tangent of
the refracted beam angle. The beam's footprint, its spread in the tissue and the glare of the tear film are not
modelled (synth's random glints, fixed to the tissue, stand for the glare).

The detected spectrum and mu_scale are not separable from recordings: both set the absorption seen in each band, and
the contrast by calibre of the recordings fixes only their product. Telling them apart takes a bench measurement of the
lamp and filter's spectrum through the camera. mu_scale here is calibrated against the recordings' contrast by calibre
with V4.1's spectrum (light_params.json's "calibration").
"""
from __future__ import annotations

import dataclasses
import json
import math
import os

import numpy as np

PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "light_params.json")


def load_params(path=PARAMS):
    with open(path) as f:
        return json.load(f)


@dataclasses.dataclass
class Light:
    vessels: str = "mc"                   # "mc" (the fitted law) or "v41" (V4.1's law, as the V4.1 set was rendered)
    mu_scale: float | None = None         # blood absorption / the literature's; None: light_params.json's calibration
    in_pass: bool = True                  # the halo of the light's way in (one wide blur per sub-exposure)
    glints: str = "v41"                   # "v41": synth's random tissue-fixed spots; "none": none

    def resolved_mu_scale(self):
        return float(load_params()["calibration"]["mu_scale"]) if self.mu_scale is None else float(self.mu_scale)


def tan_t(theta_deg, n=1.38):
    """Tangent of the refracted angle in the tissue (refractive index n) of a beam theta_deg from the normal."""
    s = math.sin(math.radians(theta_deg)) / n
    return s / math.sqrt(1 - s * s)


class DepthParams:
    """The fitted parameters at any depth (linear in depth; the blurs log-linear), D scaled to the beam angle."""
    NAMES = ["Ao", "s1", "s2", "f", "Ai", "si", "D"]

    def __init__(self, path=PARAMS):
        P = load_params(path)
        t = P["depths"]
        z = sorted(t, key=float)
        self.z = np.array([float(k) for k in z])
        self.t = {k: np.array([t[q][k] for q in z], float) for k in self.NAMES}
        self.k_fit = tan_t(float(P["fit"]["beam_deg"]))

    def __call__(self, z, theta_deg):
        out = {}
        for k in self.NAMES:
            v = self.t[k]
            if k in ("s1", "s2", "si"):
                out[k] = float(np.exp(np.interp(z, self.z, np.log(np.maximum(v, 1e-3)))))
            else:
                out[k] = float(np.interp(z, self.z, v))
        out["D"] *= tan_t(theta_deg) / self.k_fit
        return out


# ------------------------------------------------------------------------------------- the law in one dimension

def _blur1d(a, s_um, dx):
    """Gaussian blur along axis 0 by FFT; beyond the ends the field is 1 (no vessel)."""
    s = abs(s_um) / dx
    if s < 0.3:
        return a
    n = a.shape[0]
    m = 1 << int(math.ceil(math.log2(n + 8 * s + 8)))
    pad = np.ones((m, a.shape[1]))
    pad[:n] = a
    k = np.fft.rfftfreq(m)
    g = np.exp(-2 * (math.pi * k * s) ** 2)
    return np.fft.irfft(np.fft.rfft(pad, axis=0) * g[:, None], n=m, axis=0)[:n]


def _shift1d(a, d_um, dx):
    n = a.shape[0]
    src = np.arange(n) - d_um / dx
    i0 = np.clip(np.floor(src).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    f = np.clip(src - np.floor(src), 0, 1)[:, None]
    return (1 - f) * a[i0] + f * a[i1]


def profile(z_um, d_um, mu_scale=1.0, beam_deg=45.0, in_pass=True, weights=None, background=None, haematocrit=None, half_width_um=1500.0):
    """The law's contrast profile across one straight vessel (calibre d_um, centre z_um deep, along y), lit as the
    Monte Carlo reference was: x (µm), contrast 1 - detected / background, summed over the bands with the detected
    spectrum's weights times the tissue's background in each band (light_params.json's "fit"). No camera blur."""
    P = load_params()
    fit = P["fit"]
    w = np.asarray(weights if weights is not None else fit["spectrum_weights"], float)
    b = np.asarray(background if background is not None else fit["background"], float)
    ht = float(fit["haematocrit"] if haematocrit is None else haematocrit)
    mua = np.asarray(P["blood_mua_hct45"], float) * ht / 0.45 * mu_scale
    p = DepthParams()(z_um, beam_deg)
    dx = 3.0 if d_um >= 15 else 1.5
    x = np.arange(-half_width_um, half_width_um + dx, dx)
    r = 0.5 * d_um
    chord = 2 * np.sqrt(np.clip(r * r - x * x, 0, None)) * 1e-3
    T = np.exp(-mua[None, :] * chord[:, None])
    K = (1 - p["f"]) * _blur1d(T, p["s1"], dx) + p["f"] * _blur1d(T, p["s2"], dx)
    I = 1 - p["Ao"] * (1 - K)
    if in_pass:
        I = I * (1 - p["Ai"] * (1 - _shift1d(_blur1d(T, p["si"], dx), p["D"], dx)))
    wb = w * b
    return x, 1 - (I @ wb) / wb.sum()


def contrast(z_um, d_um, **kw):
    """The law's peak contrast of one straight vessel (profile's maximum)."""
    return float(profile(z_um, d_um, **kw)[1].max())


def fwhm(x, c):
    """Full width at half the peak of a profile (µm, linear interpolation)."""
    m = c.max()
    above = np.flatnonzero(c >= 0.5 * m)
    if len(above) == 0:
        return float("nan")
    i0, i1 = above[0], above[-1]
    xl = np.interp(0.5 * m, [c[i0 - 1], c[i0]], [x[i0 - 1], x[i0]]) if i0 > 0 else x[i0]
    xr = np.interp(0.5 * m, [c[i1 + 1], c[i1]], [x[i1 + 1], x[i1]]) if i1 < len(c) - 1 else x[i1]
    return float(xr - xl)


# ------------------------------------------------------------------------------------- the law in the renderer

def wide_blur(t, sigma_px):
    """Gaussian blur of a smooth (H, W) tensor with a large sigma: on a grid coarser by f (block means), bilinear back."""
    import torch.nn.functional as F
    from ..twin.gpucam import gaussian
    if sigma_px < 6:
        return gaussian(t, sigma_px) if sigma_px > 0.3 else t
    f = 2 ** int(math.floor(math.log2(sigma_px / 3.0)))
    H, W = t.shape
    ph, pw = (-H) % f, (-W) % f
    x = F.pad(t[None, None], (0, pw, 0, ph), mode="replicate") if (ph or pw) else t[None, None]
    small = gaussian(F.avg_pool2d(x, f)[0, 0], math.sqrt(max(sigma_px ** 2 - 0.25 * f * f, 0.25)) / f)
    return F.interpolate(small[None, None], scale_factor=f, mode="bilinear", align_corners=False)[0, 0, :H, :W]


def shift_img(t, dx_px, dy_px):
    """t moved by (dx, dy) px (bilinear, edges repeated)."""
    import torch
    import torch.nn.functional as F
    H, W = t.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=t.device, dtype=torch.float32), torch.arange(W, device=t.device, dtype=torch.float32), indexing="ij")
    gx = (xx - dx_px) / (W - 1) * 2 - 1
    gy = (yy - dy_px) / (H - 1) * 2 - 1
    return F.grid_sample(t[None, None], torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0]


def light_class(Base, light: Light):
    """A subclass of scope's renderer class Base (scope.renderer_class(...)) drawing vessels by `light`."""
    import time as _t
    import torch
    from .. import lamp as L
    from ..twin.gpucam import gaussian
    rig = Base.RIG
    optics = Base.OPT
    params = DepthParams() if light.vessels == "mc" else None
    if light.vessels not in ("mc", "v41"):
        raise ValueError(f"vessels must be 'mc' or 'v41', not {light.vessels!r}")
    mu_scale = light.resolved_mu_scale()
    table = np.asarray(load_params()["blood_mua_hct45"], float)

    class LightRenderer(Base):
        LIGHT = light

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            o = self.scene.optics
            # the cells' single-pass optical depth at mu_scale x the literature's blood absorption: o.spectrum's
            # absorption carries the patient's own mu_scale (vsnet bakes it in), taken off here against the table
            mus = np.array([m for _, m in o.spectrum], float)
            self.set_mu_scale = float(np.median(mus / table)) if len(mus) == len(table) else 1.0
            self._tau1 = [float(-mu_scale * t / self.set_mu_scale) for t in self.tau_per_cell]
            self._geom = None
            self.timing = dict(transmission=0.0, n=0, set_mu_scale=self.set_mu_scale, mu_scale=mu_scale)
            if light.glints == "none":
                self.glints = []

        def geom(self):
            """The beam's incidence on the tissue under the camera's axis and its direction in the image."""
            if self._geom is None:
                p0 = self.pose(0.0)
                b, _, _ = L.beam_axes(rig.state)
                hit = L.ray_sphere(p0.C[None], p0.a[None], p0.h, rig.R)[0]
                n = (hit - p0.h) / rig.R
                theta = math.degrees(math.acos(float(np.clip(-(b @ n), -1, 1))))
                bt = b - (b @ n) * n
                img = np.array([bt @ p0.r, bt @ p0.d])
                nrm = np.linalg.norm(img)
                img = img / nrm if nrm > 1e-9 else np.zeros(2)
                self._geom = dict(theta=theta, img=img)
            return self._geom

        def sigma_fine(self, D_um, path_um):
            fn = getattr(self, "_tissue_fn", None)
            if fn is None:
                return super().sigma_fine(D_um, path_um)
            psf = self.scene.optics.psf_sigma_px * self.ss
            de = optics.defocus_um_per_um * abs(D_um) / self.fine_um
            sc = fn(path_um) / self.fine_um
            return float(math.sqrt(psf ** 2 + de ** 2 + sc ** 2))

        def _sync(self):
            if self.dev.type == "cuda":
                torch.cuda.synchronize()

        def transmission_t(self, xyz, frame_time, weights=None):
            t0 = _t.time()
            if params is None:
                r_ = super().transmission_t(xyz, frame_time, weights)
                self._sync()
                self.timing["transmission"] += _t.time() - t0
                return r_
            self._now = frame_time
            h, w = self.fine
            dev = self.dev
            nl = len(self.slab_depth)
            x = xyz if torch.is_tensor(xyz) else torch.as_tensor(np.ascontiguousarray(xyz, dtype=np.float32), device=dev)
            q = self.project_t(x, frame_time)
            inside = (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
            q, z = q[inside], x[inside, 2]
            unit = torch.ones(len(q), device=dev) if weights is None else torch.as_tensor(np.asarray(weights, np.float32), device=dev)[inside]
            if not hasattr(self, "_mid_t") or len(self._mid_t) != nl:
                self._mid_t = torch.as_tensor(np.asarray(self.slab_depth, np.float32), device=dev)
            if self.SOFT_SLABS:
                c = self._mid_t
                j = torch.clamp(torch.searchsorted(c, z.contiguous()) - 1, 0, nl - 2)
                f_ = torch.clamp((z - c[j]) / torch.clamp(c[j + 1] - c[j], min=1e-9), 0.0, 1.0)
                slab = torch.cat([j, j + 1]); q = torch.cat([q, q]); unit = torch.cat([unit * (1 - f_), unit * f_])
            else:
                edges = torch.as_tensor(np.asarray(self.slab_edges, np.float32), device=dev)
                slab = torch.clamp(torch.searchsorted(edges, z.contiguous()) - 1, 0, nl - 1)
            x0 = q[:, 0].floor(); y0 = q[:, 1].floor()
            fx = q[:, 0] - x0; fy = q[:, 1] - y0
            base = slab * (h * w) + y0.long() * w + x0.long()
            grid = torch.zeros(nl * h * w, device=dev)
            grid.index_add_(0, base, (1 - fx) * (1 - fy) * unit)
            grid.index_add_(0, base + 1, fx * (1 - fy) * unit)
            grid.index_add_(0, base + w, (1 - fx) * fy * unit)
            grid.index_add_(0, base + w + 1, fx * fy * unit)
            grid = grid.view(nl, h, w)
            occ_n = torch.bincount(slab[unit > 0], minlength=nl).cpu().numpy()
            g = self.geom()
            focus = self.motion.at(frame_time)[3]
            detected = torch.ones((h, w), device=dev)
            acc_in = None; d_in = 0.0; a_in = 0.0; si = 0.0
            sf_ = self.surface(self._now, fine=True)
            key = round(float(frame_time), 6)
            if getattr(self, "_fm_key", None) != key:
                self._fm = (float(sf_["Zs"].mean() - sf_["Zf"]), float(sf_["cos_i"].mean()))
                self._fm_key = key
            zs_mean, cos_mean = self._fm
            for b in range(nl):
                if occ_n[b] == 0:
                    continue
                zb = float(self.slab_depth[b])
                p = params(zb, g["theta"])
                counts = gaussian(grid[b], self.footprint_sigma)
                absorbed = torch.zeros_like(counts)
                for wt, tau in zip(self._wts, self._tau1):
                    absorbed += wt * (1.0 - torch.exp(tau * counts))
                T = torch.where(counts > 1e-4, 1.0 - absorbed, torch.ones_like(counts))
                # the way out: two Gaussians of the tissue, each with the camera's blur (defocus per pixel)
                self._tissue_fn = lambda path: params(path, g["theta"])["s1"]
                K1 = self._blur_across_field_t(T, zb, focus)
                self._tissue_fn = None
                if p["f"] > 1e-3:                                  # the wide part: one coarse blur, the field's mean defocus
                    Dm = abs(zs_mean + zb / cos_mean)
                    s2 = math.sqrt((self.scene.optics.psf_sigma_px * self.ss) ** 2 + (optics.defocus_um_per_um * Dm / self.fine_um) ** 2
                                   + (params(zb / cos_mean if optics.slant_scatter else zb, g["theta"])["s2"] / self.fine_um) ** 2)
                    K = (1 - p["f"]) * K1 + p["f"] * wide_blur(T, s2)
                else:
                    K = K1
                detected = detected * torch.clamp(1.0 - p["Ao"] * (1.0 - K), min=0.0)
                if light.in_pass and p["Ai"] > 1e-3:
                    part = p["Ai"] * (1.0 - T)
                    acc_in = part if acc_in is None else acc_in + part
                    wgt = p["Ai"] * float(occ_n[b])                # weight of the slab's shift: its cells x Ai
                    d_in += wgt * -p["D"]; a_in += wgt             # fitted D < 0: along the beam's propagation
                    si = p["si"]
            if acc_in is not None and a_in > 0:
                # the in-pass blurs (sigma 550-700 µm) and shifts (45-135 µm) differ little between depths: the slabs'
                # absorbed shares, weighted by Ai, blurred once with the deepest occupied slab's si, shifted by their mean D
                Ti = wide_blur(acc_in, si / self.fine_um)
                d_px = d_in / a_in / self.fine_um
                Ti = shift_img(Ti, g["img"][0] * d_px, g["img"][1] * d_px)
                detected = detected * torch.clamp(1.0 - Ti, min=0.0)
            self._sync()
            self.timing["transmission"] += _t.time() - t0
            return detected

        def expose(self, frame_index, cells_at):
            irr, glint = super().expose(frame_index, cells_at)
            if light.glints == "none":
                glint = np.zeros_like(glint)
            self.timing["n"] += 1
            return irr, glint

    return LightRenderer
