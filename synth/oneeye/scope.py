"""The slit lamp recording one eye: V4.1's renderer, red cells, look and acquisition (synth.twin), drawn through the
lamp's true camera (synth.lamp).

    from synth import lamp
    from synth.oneeye import OneEye, fit_scale, Fixation, record
    st = lamp.autofocus(lamp.State(seed=564, gaze_deg=(-35.0, 0.0), lamp_yaw_deg=10.0), 150.0, oe.eye.R)
    record(oe, Fixation(state=st, seconds=0.5), OUT, "burst_f1")

What moves: only the patient and the lamp.
- The eye turns about its centre: the state's gaze (Listing's law), and on it the fixational movements as V4.1
  measured them on the recordings (synth.twin.acq.camera_path: tremor, drift, microsaccades and small gaze shifts,
  roll). A measured image displacement (dx, dy) px of the tissue under the axis is taken as a rotation of the eye about
  the lab axes through its centre that moves the surface point under a straight-on camera by that much (angles
  -dx um / R about the image's down axis, dy um / R about its right axis, the measured roll about the camera's axis).
  Deeper tissue therefore moves less (parallax within a burst), and an oblique view foreshortens it.
- The head carries the eye along the camera's axis: V4.1's measured focal path (synth.twin.acq.focus_path, the focal
  plane's depth below the surface over time) becomes the eye's axial position against a lamp whose focal plane stays.
- The lamp (synth.lamp.State: its axis, joystick, projection and focal plane) is fixed during a fixation.
Nothing else moves the image; the frames are never warped after rendering.

The renderer is V4.1's (synth.twin.gpucam.TorchRenderer, on the graphics card or the processor) with four things
replaced: the projection of the cells (the lamp's camera through the pose at each sub-exposure); the blur of each depth
slab (by every pixel's distance from the focal plane along the axis, from a ray cast of the globe at that instant);
the scleral texture (looked up where each pixel's ray meets the tissue); the lids (where each pixel's ray meets the
globe, in head coordinates, the upper lid following the gaze: synth.gaze's lid geometry). The light on the tissue is
V4.1's (its fall-off over the sensor); the slit's footprint and glare are not modelled. The vessels' light law is
synth.oneeye.light's.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import time

import numpy as np

from .. import lamp as L
from ..anatomy import OneEyeOptics
from ..lamp import Pose, rot_axis

# The recorder's strip as the V4.1 set was recorded (the reference recordings' camera at 59 frames/s, re-timed to
# 100 frames/s below): every motion strength at 1, gamma 1.0.
STRIP = dict(level=1, fps=59.0, exposure_ms=16.1, gain_db=20.6, gamma=1.0, illumination=0.645, centre_um=[0.0, 0.0],
             drift=1.0, tremor=1.0, microsaccades=1.0, saccades=1.0, head=1.0, blinks=1.0, focus_drift=1.0, slip=1.0,
             acquisition="measured")


def _default_state():
    return L.State(gaze_deg=(-35.0, 0.0))


@dataclasses.dataclass
class Fixation:
    """One recording: the lamp's state (its gaze and head offset are where the eye rests; the measured fixational
    motion adds to them) and the recording's length, rate and random streams."""
    state: L.State = dataclasses.field(default_factory=_default_state)
    seconds: float = 0.5
    fps: float = 100.0
    session: int = 1                    # the random streams of this recording (motion, focus, cells, noise)
    focus_offset_um: float = 0.0        # the operator's focus against the patient's nominal one
    motion: bool = True                 # fixational movements on (off: a still eye)
    focus_drift: bool = True
    focus_out: float | None = 0.0       # share of focus holds away from the vessels (None: V4.1's own draw)


@dataclasses.dataclass
class Optics3D:
    """The optics of the full geometry: depth of field (blur sigma per µm along the axis off the focal plane) and the
    tissue's scatter (sigma = um_at_500 (path / 500 µm) ^ power, path the slant path through the tissue above), fitted
    on the in-focus reference recordings (docs/synthetic_conjunctiva_anatomy.md §13.3)."""
    defocus_um_per_um: float = OneEyeOptics.defocus_um_per_um
    scatter_um_at_500: float = OneEyeOptics.scatter_um_at_500
    scatter_power: float = OneEyeOptics.scatter_power
    slant_scatter: bool = True
    max_levels: int = 6
    level_step_px: float = 0.6          # fine px of blur sigma between blur levels across the field


class PatientShim:
    """What synth.twin.engine.Session reads of a patient, from a OneEye."""

    def __init__(self, oe):
        self.seed, self.params = oe.seed, "V41-one-eye"
        self.scene, self.net, self.E, self.info, self.flow = oe.scene, oe.net, oe.E, oe.info, oe.flow
        self.domain = oe.net.domain
        self.bbox = np.array([[e.points[:, 0].min(), e.points[:, 0].max(), e.points[:, 1].min(), e.points[:, 1].max()] for e in oe.net.edges])
        self._texture = None

    def texture(self):
        from ..twin import engine
        return engine.Patient.texture(self)


class Rig:
    """The fixed geometry of one fixation: the patch on the globe, the lamp, the gaze and the eye's start."""

    def __init__(self, oe, fix: Fixation, focus0_um, W, H, um):
        self.oe, self.fix = oe, fix
        self.R = float(oe.eye.R)
        self.frame = oe.frame
        self.cam = L.Camera(um, W, H)
        self.um, self.W, self.H = float(um), int(W), int(H)
        self.focus0 = float(focus0_um)
        st = self.state = fix.state
        if abs(st.um_per_px / self.um - 1) > 5e-3 or tuple(st.sensor_px) != (self.W, self.H):
            raise ValueError(f"the state's sensor ({st.sensor_px}, {st.um_per_px:.3f} µm/px) is not the renderer's ({W}x{H}, {um} µm/px)")
        p = L.pose(st, self.R)
        self.a, self.r, self.d, self.C, self.G0, self.h0 = p.a, p.r, p.d, p.C, p.G, p.h
        self.Zf, self.Z0, self.telecentric = p.Zf, p.Z0, p.telecentric
        hit = L.axis_hit(p, self.R)
        if hit is None:
            raise ValueError("the camera's axis misses the globe")
        self.hit = hit
        self.cos_i0 = float(-self.a @ ((hit - self.h0) / self.R))
        self.incidence_deg = math.degrees(math.acos(min(1.0, self.cos_i0)))
        self.gaze = tuple(st.gaze_deg)
        # where the axis meets the tissue at the start: patch coordinates
        self.hit_patch = oe.frame.to_patch((self.G0.T @ (hit - self.h0))[None])[0]
        # the globe's nearest point to the camera, in pixels at rest (telecentric: the eye centre along the axis)
        p0 = self.pose_of(0.0, 0.0, 0.0, self.focus0)
        cam_c = p0.M()[1]                                  # the eye centre in camera coordinates
        self.nearest_px = self.cam.pixels(cam_c[None], p0)[0] if self.telecentric else None

    def pose_of(self, dx_px, dy_px, rot_rad, focus_um):
        G = rot_axis(self.r, dy_px * self.um / self.R) @ rot_axis(self.d, -dx_px * self.um / self.R) @ rot_axis(self.a, rot_rad) @ self.G0
        h = self.h0 - (focus_um - self.focus0) * self.a       # the head along the axis: the tissue's depth at the focal plane
        return Pose(G=G, h=h, C=self.C, a=self.a, r=self.r, d=self.d, Zf=self.Zf, Z0=self.Z0, telecentric=self.telecentric)

    def describe(self):
        return dict(gaze_deg=list(self.gaze), state=self.state.to_dict(), incidence_deg=round(self.incidence_deg, 3),
                    axis_hit_patch_um=[round(float(v), 2) for v in self.hit_patch[:2]],
                    nearest_point_px=None if self.nearest_px is None else [round(float(v), 1) for v in self.nearest_px],
                    focal_plane_axial_um=self.Zf, focus0_um=self.focus0, radius_um=self.R)


def renderer_class(base, rig: Rig, optics: Optics3D, texture_full, texture_origin, texture_um, lids_meta, skin):
    """A subclass of V4.1's renderer (synth.twin.gpucam.TorchRenderer) drawing through the rig's true camera."""
    import torch
    import torch.nn.functional as F
    from ..twin.gpucam import gaussian

    class OneEyeRenderer(base):
        RIG, OPT = rig, optics

        def camera_depth(self, xyz):                      # synth's __init__ asks for the surface's sagitta map: unused
            return np.asarray(xyz)[:, 2]

        def __init__(self, scene, network, rng, motion, supersample=2, device=None):
            super().__init__(scene, network, rng, motion, supersample, device)
            self._cache = {}
            self.tex_t = torch.as_tensor(np.ascontiguousarray(texture_full, np.float32), device=self.dev)[None, None]
            self.tex_origin, self.tex_um = texture_origin, texture_um
            self.skin_t = torch.as_tensor(np.ascontiguousarray(skin, np.float32), device=self.dev)
            self.lid_share = []
            self.focus_log = []

        # ------------------------------------------------------------ geometry at an instant
        def pose(self, frame_time):
            dx, dy, rot, focus = self.motion.at(frame_time)
            return rig.pose_of(dx, dy, rot, focus)

        def project_t(self, x, frame_time):
            px, _ = self._tcam().project(x, self.pose(frame_time))
            return px * self.ss + (self.ss - 1) / 2.0

        def project(self, xyz, frame_time):
            px, _, _ = rig.cam.project_patch(np.asarray(xyz, float), rig.frame, self.pose(frame_time))
            return px * self.ss + (self.ss - 1) / 2.0

        def _tcam(self):
            if not hasattr(self, "_tc"):
                self._tc = L.TorchCamera(rig.frame, rig.um, rig.W, rig.H, self.dev)
            return self._tc

        def surface(self, frame_time, fine=True):
            """Per pixel (fine grid or camera pixels): axial distance of the globe's surface Zs (from the focal plane),
            cos of incidence, patch (x, y) of the tissue there, head-coordinate (x, y) mm, hit mask. Torch, cached
            per instant."""
            key = (round(float(frame_time), 6), fine)
            if key in self._cache:
                return self._cache[key]
            if len(self._cache) > 6:
                self._cache.clear()
            if fine:                                        # smooth maps: ray-cast at camera pixels, then bilinear to the fine grid
                c_ = self.surface(frame_time, fine=False)
                up = lambda m: F.interpolate(m[None, None], size=self.fine, mode="bilinear", align_corners=False)[0, 0]
                out = dict(Zs=up(c_["Zs"]), cos_i=up(c_["cos_i"]), Zf=c_["Zf"])
                self._cache[key] = out
                return out
            p = self.pose(frame_time)
            dev = self.dev
            h, w = self.shape
            f64 = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=dev)
            yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float64), torch.arange(w, device=dev, dtype=torch.float64), indexing="ij")
            X = (xx - rig.W / 2.0) * rig.um
            Y = (yy - rig.H / 2.0) * rig.um
            a, r, d, Cp, hc = f64(p.a), f64(p.r), f64(p.d), f64(p.C), f64(p.h)
            if p.telecentric:
                o = Cp + X[..., None] * r + Y[..., None] * d
                u = a.expand_as(o)
            else:
                u = a + (X / p.Z0)[..., None] * r + (Y / p.Z0)[..., None] * d
                u = u / torch.linalg.norm(u, dim=-1, keepdim=True)
                o = Cp.expand_as(u)
            oc = o - hc
            b = (oc * u).sum(-1)
            q = (oc * oc).sum(-1) - rig.R ** 2
            disc = b * b - q
            hit = disc >= 0
            t = -b - torch.sqrt(torch.clamp(disc, min=0.0))
            S = o + t[..., None] * u
            n = (S - hc) / rig.R
            cos_i = torch.clamp(-(u * n).sum(-1), 1e-3, 1.0)
            Zs = ((S - Cp) * a).sum(-1)
            G = f64(p.G)
            pe = (S - hc) @ G                               # eye coordinates (G^T (S - h)) as rows
            # patch coordinates (synth.lamp.PatchFrame.to_patch)
            fr = rig.frame
            c, e1, e2 = f64(fr.c), f64(fr.e1), f64(fr.e2)
            rr = torch.linalg.norm(pe, dim=-1)
            nn = pe / rr[..., None]
            cosa = torch.clamp((nn * c).sum(-1), -1, 1)
            alpha = torch.arccos(cosa)
            tt = nn - cosa[..., None] * c
            tn = torch.clamp(torch.linalg.norm(tt, dim=-1), min=1e-12)
            rho = fr.R * alpha
            xy = torch.stack([fr.centre_xy[0] + rho * (tt * e1).sum(-1) / tn, fr.centre_xy[1] + rho * (tt * e2).sum(-1) / tn], -1)
            head = (S - hc) * 1e-3                         # head coordinates: the lids are fixed to the head (mm)
            Zs32 = (Zs - p.Zf).float()                      # relative to the focal plane: float32 keeps its precision
            out = dict(Zs=Zs32, cos_i=cos_i.float(), xy=xy.float(), head=head[..., :2].float(), hit=hit, Zf=0.0)
            self._cache[key] = out
            return out

        # ------------------------------------------------------------ optics
        def sigma_fine(self, D_um, path_um):
            """Blur sigma (fine px) at axial distance D off the focal plane, light from a slant depth path_um."""
            o = self.scene.optics
            psf = o.psf_sigma_px * self.ss
            de = optics.defocus_um_per_um * abs(D_um) / self.fine_um
            sc = optics.scatter_um_at_500 * (max(path_um, 0.0) / 500.0) ** optics.scatter_power / self.fine_um
            return float(math.sqrt(psf ** 2 + de ** 2 + sc ** 2))

        def _blur_by_map(self, t, D, path_um):
            """t blurred at every pixel by the sigma of its own axial distance D (map): blurred at a few levels of D
            spanning the field and blended linearly."""
            lo, hi = float(D.min()), float(D.max())
            slo = optics.defocus_um_per_um / self.fine_um
            n = int(np.clip(math.ceil((hi - lo) * slo / optics.level_step_px) + 1, 2, optics.max_levels))
            if hi - lo < 1.0:
                s_ = self.sigma_fine(0.5 * (lo + hi), path_um)
                return gaussian(t, s_) if s_ > 0.3 else t
            lv = np.linspace(lo, hi, n)
            st = torch.stack([gaussian(t, s_) if (s_ := self.sigma_fine(L_, path_um)) > 0.3 else t for L_ in lv])
            pos = torch.clamp((D - lo) / (lv[1] - lv[0]), 0, n - 1 - 1e-6)
            k = pos.floor().long()
            w = pos - k
            a = torch.gather(st, 0, k[None])[0]
            b = torch.gather(st, 0, (k + 1)[None])[0]
            return (1 - w) * a + w * b

        def _blur_across_field_t(self, t, depth, focus):
            sf = self.surface(self._now, fine=True)
            cos_i = sf["cos_i"]
            D = sf["Zs"] + float(depth) / cos_i - sf["Zf"]
            path = float(depth) / float(cos_i.median()) if optics.slant_scatter else float(depth)
            return self._blur_by_map(t, D, path)

        def transmission_t(self, xyz, frame_time, weights=None):
            self._now = frame_time
            return super().transmission_t(xyz, frame_time, weights)

        # ------------------------------------------------------------ the tissue's texture and the lids
        def tissue_maps(self, frame_time):
            sf = self.surface(frame_time, fine=False)
            xy = sf["xy"]
            Ht, Wt = self.tex_t.shape[-2:]
            gx = ((xy[..., 0] - self.tex_origin[0]) / self.tex_um) / (Wt - 1) * 2 - 1
            gy = ((xy[..., 1] - self.tex_origin[1]) / self.tex_um) / (Ht - 1) * 2 - 1
            grid = torch.stack([gx, gy], -1)[None]
            tex = F.grid_sample(self.tex_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            if self.TEXTURE_DEFOCUS:                       # the texture at the nominal focal depth, blurred by its defocus
                f_nom = self.scene.optics.focus_depth_um
                D = sf["Zs"] + f_nom / sf["cos_i"] - sf["Zf"]
                lo, hi = float(D.min()), float(D.max())
                lv = np.linspace(lo, hi, 3) if hi - lo > 1.0 else np.array([0.5 * (lo + hi)] * 2)
                sig = [optics.defocus_um_per_um * abs(L_) / (self.fine_um * self.ss) for L_ in lv]
                st = torch.stack([gaussian(tex, s_) if s_ > 0.5 else tex for s_ in sig])
                pos = torch.clamp((D - lv[0]) / max(lv[1] - lv[0], 1e-6), 0, len(lv) - 1 - 1e-6)
                k = pos.floor().long(); w = pos - k
                tex = (1 - w) * torch.gather(st, 0, k[None])[0] + w * torch.gather(st, 0, (k + 1)[None])[0]
            return torch.exp(tex).cpu().numpy(), np.zeros(self.shape, np.float32)

        def lids(self, frame_time, v_deg):
            sf = self.surface(frame_time, fine=False)
            x_mm, y_mm = sf["head"][..., 0], sf["head"][..., 1]
            upper, lower = L.lid_margins(v_deg, lids_meta["radius_um"], lids_meta["upper_lid_mm"], lids_meta["lower_lid_mm"])
            half = lids_meta["fissure_half_width_mm"]
            shape = torch.sqrt(torch.clamp(1 - (x_mm / half) ** 2, min=0))
            depth = torch.maximum(y_mm - upper * shape, lower * shape - y_mm) * 1000.0
            depth = torch.where((x_mm.abs() > half) | ~sf["hit"], torch.full_like(depth, 1e4), depth)
            mask = torch.clamp(0.5 + depth / 50.0, 0, 1)
            dark = 1.0 - 0.75 * torch.exp(-torch.clamp(depth, min=0) / (0.35 * 600.0))
            return mask, self.skin_t * dark

        def expose(self, frame_index, cells_at):
            irr, glint = super().expose(frame_index, cells_at)
            if frame_index == 0:                           # frame 0's vessels alone (truth: clean0.npy)
                self.clean0 = irr / np.maximum(self.last_texture * self.light, 1e-6)
            frac = self.scene.optics.exposure_s * self.scene.optics.fps
            tm = frame_index + 0.5 * frac
            # the eye's actual vertical gaze for the lids: the gaze plus the fixational rotation about the image's right
            dy = self.motion.at(tm)[1]
            v = rig.gaze[1] + math.degrees(dy * rig.um / rig.R)
            mask, lid = self.lids(tm, v)
            m = mask.cpu().numpy()
            self.lid_share.append(float(m.mean()))
            self.focus_log.append(float(self.motion.at(tm)[3]))
            if m.max() > 0:
                irr = irr * (1 - m) + lid.cpu().numpy() * m * self.light
                glint = glint * (1 - m)
            self.last_mask = m
            return irr, glint

    return OneEyeRenderer


def session_spec(oe, fix: Fixation):
    """synth.twin.engine.Session's settings for this fixation: the V4.1 set's camera (the strip at 100 frames/s: the
    exposure cut to 95 % of the frame and the gain raised by as much), the patient's own camera settings
    (synth.twin.family's draw) and its measured acquisition (motion and focus paths)."""
    from ..twin import engine
    W, H = (int(v) for v in fix.state.sensor_px)
    spec = dict(engine.DEFAULT, **STRIP)
    spec.update({k: v for k, v in oe.spec.items() if k in ("gain_db", "illumination", "focus_offset_um")})
    e0 = float(spec["exposure_ms"]); e1 = min(e0, 950.0 / float(fix.fps))
    spec.update(seed=oe.seed, params="V41-one-eye", roi=[W, H], patient_field_px=[W, H], session=int(fix.session),
                seconds=float(fix.seconds), fps=float(fix.fps), exposure_ms=e1, gain_db=float(spec["gain_db"]) + 20.0 * math.log10(e0 / e1),
                frames_only=True, motion={},
                focus_offset_um=float(spec.get("focus_offset_um", 0.0)) + float(fix.focus_offset_um))
    level = min(range(len(engine.LEVELS)), key=lambda i: abs(engine.LEVELS[i]["um_per_px"] / fix.state.um_per_px - 1))
    spec["level"] = level
    if not fix.motion:
        spec.update(drift=0.0, tremor=0.0, microsaccades=0.0, saccades=0.0, head=0.0)
    if not fix.focus_drift:
        spec.update(focus_drift=0.0)
    if fix.focus_out is not None:
        spec["focus_out"] = float(fix.focus_out)
    spec["blinks"] = 0.0                               # no blinks are drawn
    return spec


def _session(oe, fix: Fixation, optics: Optics3D):
    from ..twin import engine
    spec = session_spec(oe, fix)
    patient = PatientShim(oe)
    patient.scene = dataclasses.replace(patient.scene, optics=dataclasses.replace(patient.scene.optics, defocus_um_per_um=optics.defocus_um_per_um))
    ses = engine.Session(patient, spec, quality=1)
    return ses, spec, patient


def select_edges(rig, ses, patient, margin_px=150.0, samples=9):
    """The patient's edges whose points come within margin_px of the frame at any of a few poses of the path."""
    path = ses.path_full
    NF = len(path["dx"])
    ks = np.unique(np.linspace(0, NF - 1, samples).round().astype(int))
    poses = [rig.pose_of(path["dx"][k], path["dy"][k], path["rotation"][k], ses.focus[k]) for k in ks]
    keep = []
    for i, e in enumerate(patient.net.edges):
        pts = e.points[:: max(1, len(e.points) // 40)]
        for p in poses:
            px, Z, _ = rig.cam.project_patch(pts, rig.frame, p)
            facing = Z < p.Zf + 3000.0                    # not the far side of the globe
            if np.any(facing & (px[:, 0] > -margin_px) & (px[:, 0] < rig.W + margin_px) & (px[:, 1] > -margin_px) & (px[:, 1] < rig.H + margin_px)):
                keep.append(i)
                break
    return np.array(keep, int)


def record(oe, fix: Fixation, out, name, optics: Optics3D | None = None, light=None, write_truth=True, legacy=True, device=None, log=print):
    """Render one fixation as a recorder-format burst OUT/NAME and write its 3D truth to OUT/NAME_truth3d
    (synth.oneeye.truth3d.write) and, with legacy, V4.1's truth layout to OUT/NAME_truth (truth3d.write_legacy: what
    the tracker's data preparation reads). light: synth.oneeye.light.Light (default: the fitted vessel law). device:
    torch's (default: the graphics card when there is one, else the processor). Returns a dict of timings and the rig."""
    from .. import network as snet
    from ..camera import texture_field
    from ..twin import engine, gpucam, video
    from . import light as LM
    optics = optics or Optics3D()
    light = light or LM.Light()
    t0 = time.time()
    ses, spec, patient = _session(oe, fix, optics)
    rig = Rig(oe, fix, ses.focus[0], ses.W, ses.H, ses.um)
    keep = select_edges(rig, ses, patient)
    net, flow = patient.net, patient.flow
    ses.net = snet.Network(net.nodes, [net.edges[i] for i in keep], dict(net.boundary), net.domain, net.field_of_view,
                           dict(net.vessel_names), dict(net.boundary_offset), dict(net.boundary_pressure))
    per_edge = {f.name: getattr(flow, f.name)[keep] for f in dataclasses.fields(flow)
                if f.name in ("flow", "hd", "ht", "viscosity", "velocity", "rbc_velocity", "shear_rate", "length", "diameter")}
    ses.flow = dataclasses.replace(flow, pulse=flow.pulse[:, keep], **per_edge)
    ses.E = [patient.E[i] for i in keep]
    ses.edge_ids = keep
    pre = ses.prebuilt(name)
    pre["texture"] = lambda R_: None                # the texture is looked up on the tissue (OneEyeRenderer.tissue_maps)
    pre["sag_focus_share"] = 1.0
    # the texture over the whole patch, fixed to the tissue; the skin of the lids, fixed to the camera
    tex = patient.texture()
    x0, x1, y0, y1 = patient.domain
    skin = 1.12 * np.exp(0.6 * texture_field((ses.H, ses.W), ses.scene, np.random.default_rng([oe.seed, 77])))
    base = renderer_class(gpucam.TorchRenderer, rig, optics, tex, (x0, y0), engine.REF_UM, oe.eye.lids, skin)
    Rcls = LM.light_class(base, light)
    k = engine.REF_UM / engine.level_of(spec)["um_per_px"]
    t1 = time.time()
    R = video.run(out, oe.seed, ses.W, ses.H, ses.NF, pre, slip_px=1.5 * k * float(spec["slip"]), slip0_px=0.6 * k * float(spec["slip"]),
                  session=int(spec["session"]), sensor_field=engine.SENSOR, renderer=Rcls, device=device)
    t_render = time.time() - t1
    os.makedirs(f"{out}/{name}_truth3d", exist_ok=True)
    meta = dict(name=name, rig=rig.describe(), optics=dataclasses.asdict(optics), light=dataclasses.asdict(light),
                fixation=dict(dataclasses.asdict(fix), state=fix.state.to_dict()),
                frames=int(ses.NF), fps=float(ses.fps), exposure_s=float(ses.scene.optics.exposure_s), um_per_px=float(ses.um), W=ses.W, H=ses.H,
                edges_drawn=int(len(keep)), setup_s=round(t1 - t0, 1), render_s=round(t_render, 1), s_per_frame=round(t_render / ses.NF, 3),
                device=str(R.dev), lid_share=R.lid_share, scale_drop=oe.scale_drop, light_timing_s=dict(R.timing),
                patch_frame=dict(c=oe.frame.c.tolist(), e1=oe.frame.e1.tolist(), e2=oe.frame.e2.tolist(),
                                 centre_xy=list(oe.frame.centre_xy), R=oe.frame.R))
    json.dump(meta, open(f"{out}/{name}_truth3d/meta.json", "w"), indent=1, default=float)
    np.savez_compressed(f"{out}/{name}_truth3d/path.npz", dx_px=ses.path_full["dx"], dy_px=ses.path_full["dy"], rotation_rad=ses.path_full["rotation"],
                        focus_um=np.asarray(ses.focus, float), fine_dx=ses.path_full["fine"]["dx"], fine_dy=ses.path_full["fine"]["dy"],
                        fine_rot=ses.path_full["fine"]["rotation"], oversample=ses.path_full["fine"]["oversample"],
                        saccades=np.asarray(ses.path_full["saccades"]), edge_ids=keep)
    if write_truth:
        from . import truth3d
        truth3d.write(oe, rig, ses, R, keep, f"{out}/{name}_truth3d")
        if legacy:
            os.makedirs(f"{out}/{name}_truth", exist_ok=True)
            meta["legacy"] = truth3d.write_legacy(f"{out}/{name}_truth3d", f"{out}/{name}_truth")
            json.dump(meta, open(f"{out}/{name}_truth3d/meta.json", "w"), indent=1, default=float)
    log(f"{name}: {ses.NF} frames, {len(keep)} edges, setup {t1 - t0:.0f} s, render {t_render:.0f} s ({t_render / ses.NF:.2f} s/frame "
        f"on {R.dev}), incidence {rig.incidence_deg:.1f} deg, nearest point {meta['rig']['nearest_point_px']}")
    return meta
