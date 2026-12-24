"""The slit lamp: a true camera on the eye, and one JSON state that sets everything about the view.

    from synth.lamp import State, autofocus, solve, preview, Scene
    st = State(seed=7, gaze_deg=(-35, 0), lamp_yaw_deg=30)  # or State.load("state.json")
    st = autofocus(st, depth_um=150)                       # the operator's focus: 150 µm below the surface on the axis
    out = solve(st)                                        # camera pose, nearest point, focal surface, defocus map, beam
    img = preview(st, Scene.from_eye(synth.gaze.patient(7)))   # a quick frame on the CPU: vessels, blur, beam, lids
    st.save("state.json")                                  # the same file gives the same view, bit for bit

    python -m synth.lamp STATE.json OUT_PREFIX             # OUT_PREFIX.json (solve) and OUT_PREFIX.png (preview)

The camera's axis is placed by the instrument alone; nothing here looks at the surface normal. Where the globe comes
nearest to the camera follows from the geometry: it can lie anywhere in the field or outside it (a microscope lowered
by the joystick sees the lower globe obliquely, its nearest point beyond the top edge of the image). The focal surface
is a plane across the axis, so a pixel's defocus is its true distance from that plane, the globe's curvature
included. docs/slit_lamp_state.md documents every field of the state, its unit and its axes.

Frames (right-handed, all with +y up; lengths in µm inside this module, mm and degrees in the state):

| frame  | origin                    | +x                         | +y                 | +z                           |
|--------|---------------------------|----------------------------|--------------------|------------------------------|
| lab    | the eye's centre at rest  | the examined eye's temporal side | up           | out of the face, to the lamp |
| eye    | the globe's centre        | temporal                   | superior           | out through the cornea       |
| camera | its reference point C     | image right r (columns)    | image down d (rows) | the axis a, camera to eye   |

- The lab frame is synth.gaze's head frame on the chin rest; the eye frame is synth.eye's. A lab point is
  p_lab = G p_eye + h, G the gaze rotation (Listing's law, then any torsion about the line of sight), h the eye's
  centre (the head's offset).
- Projection: X = r . (p - C), Y = d . (p - C) (telecentric); the same times Z0 / Z (perspective, centre at C),
  Z = a . (p - C) the axial distance. pixel = (X, Y) / um_per_px + (W / 2, H / 2); pixel (0, 0) is the top-left
  corner of the top-left pixel.
- Defocus is Z - Zf: positive behind the focal plane.
- patch: a flat piece of tissue (x, y along the surface, z depth below it) laid on the globe by the azimuthal
  equidistant map about its centre (PatchFrame; synth.eye.Globe.from_local is the same map).
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass

import numpy as np

from .anatomy import Instrument

SCHEMA = "limbus-slitlamp-state/1"
SOLUTION_SCHEMA = "limbus-slitlamp-solution/1"


# ------------------------------------------------------------------------------------------------ rotations

def rot_axis(axis, angle):
    """3 x 3 rotation about an axis by angle (radians), right-handed."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def direction_of(h_deg, v_deg):
    """The unit direction (h, v) degrees from the primary position: h positive temporal, v positive up."""
    h, v = math.radians(h_deg), math.radians(v_deg)
    return np.array([math.sin(h) * math.cos(v), math.sin(v), math.cos(h) * math.cos(v)])


def listing(h_deg, v_deg):
    """The rotation (3 x 3, eye to lab) that turns the eye from the primary position to gaze (h, v) by Listing's law:
    about the axis perpendicular to both the primary and the new direction, so a gaze has no torsion of its own."""
    g = direction_of(h_deg, v_deg)
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(z, g)
    s = np.linalg.norm(ax)
    if s < 1e-12:
        return np.eye(3)
    return rot_axis(ax / s, math.atan2(s, float(z @ g)))


def camera_axes(yaw_deg, pitch_deg, roll_deg=0.0):
    """(a, r, d) in the lab for a microscope standing at yaw (+ on the temporal side) and pitch (+ above), looking
    back at the eye: the axis (camera to eye), the image's right and down; roll turns the sensor about the axis,
    + clockwise in the image."""
    a = -direction_of(yaw_deg, pitch_deg)
    r = np.cross(a, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    d = np.cross(a, r)
    if roll_deg:
        q = math.radians(roll_deg)
        r, d = math.cos(q) * r + math.sin(q) * d, -math.sin(q) * r + math.cos(q) * d
    return a, r, d


def ray_sphere(o, u, c, R):
    """First intersection of rays o + t u (u unit, (N, 3)) with the sphere |p - c| = R; NaN where they miss."""
    oc = o - c
    b = np.einsum("ij,ij->i", oc, u)
    q = np.einsum("ij,ij->i", oc, oc) - R * R
    disc = b * b - q
    t = -b - np.sqrt(np.where(disc >= 0, disc, np.nan))
    return o + t[:, None] * u


# ------------------------------------------------------------------------------------------------ tissue on the globe

@dataclass
class PatchFrame:
    """Where a flat piece of tissue lies on the globe: its centre (patch coordinates centre_xy, µm) sits at the unit
    radius c of a globe of radius R, patch +x along the surface direction e1 and +y along e2 there."""
    R: float
    centre_xy: tuple
    c: np.ndarray
    e1: np.ndarray
    e2: np.ndarray

    @classmethod
    def at(cls, R, theta, clock_deg, centre_xy=(0.0, 0.0), x_along="meridional_out", roll_deg=0.0):
        """The patch centred at polar angle theta (radians from the corneal axis) and clock angle (synth.eye's:
        superior 0, temporal 90); its +x along the meridian away from the limbus ("meridional_out"), towards it
        ("meridional_in") or along the clock ("circumferential"); roll turns the patch about its centre."""
        psi = math.radians(clock_deg)
        c = np.array([math.sin(theta) * math.sin(psi), math.sin(theta) * math.cos(psi), math.cos(theta)])
        e_mer = np.array([math.cos(theta) * math.sin(psi), math.cos(theta) * math.cos(psi), -math.sin(theta)])
        e_circ = np.cross(e_mer, c)
        e_circ /= np.linalg.norm(e_circ)
        e1 = {"meridional_out": e_mer, "meridional_in": -e_mer}.get(x_along, e_circ)
        e2 = np.cross(e1, c)                            # (e1, e2, -c) right-handed: (x, y, depth) as a camera sees it
        if roll_deg:
            r = math.radians(roll_deg)
            e1, e2 = math.cos(r) * e1 + math.sin(r) * e2, -math.sin(r) * e1 + math.cos(r) * e2
        return cls(float(R), tuple(float(v) for v in centre_xy), c, e1, e2)

    @classmethod
    def of_view(cls, globe, s_um, clock_deg, roll_deg=0.0):
        """The frame synth.eye.assemble_view draws a view in: about the surface point (s, clock), x along the limbus
        (towards larger clock angles) and y away from it, turned by roll."""
        c, e1, e2 = globe.frame(s_um, clock_deg)
        if roll_deg:
            r = math.radians(roll_deg)
            e1, e2 = math.cos(r) * e1 + math.sin(r) * e2, -math.sin(r) * e1 + math.cos(r) * e2
        return cls(float(globe.R), (0.0, 0.0), np.asarray(c), np.asarray(e1), np.asarray(e2))

    def to_eye(self, xyz):
        """Patch points (N, 3) -> eye coordinates (N, 3)."""
        xyz = np.asarray(xyz, float)
        x = xyz[:, 0] - self.centre_xy[0]
        y = xyz[:, 1] - self.centre_xy[1]
        rho = np.hypot(x, y)
        alpha = rho / self.R
        safe = np.maximum(rho, 1e-12)
        tx = np.where(rho > 1e-9, x / safe, 0.0)
        ty = np.where(rho > 1e-9, y / safe, 0.0)
        t = tx[:, None] * self.e1 + ty[:, None] * self.e2
        n = np.cos(alpha)[:, None] * self.c + np.sin(alpha)[:, None] * t
        return (self.R - xyz[:, 2])[:, None] * n

    def to_patch(self, p_eye):
        """Inverse of to_eye."""
        p = np.asarray(p_eye, float)
        r = np.linalg.norm(p, axis=-1)
        n = p / r[:, None]
        cosa = np.clip(n @ self.c, -1, 1)
        t = n - cosa[:, None] * self.c
        t = t / np.maximum(np.linalg.norm(t, axis=-1), 1e-12)[:, None]
        rho = self.R * np.arccos(cosa)
        return np.stack([self.centre_xy[0] + rho * (t @ self.e1), self.centre_xy[1] + rho * (t @ self.e2), self.R - r], -1)


# ------------------------------------------------------------------------------------------------ one instant

@dataclass
class Pose:
    """The eye and the camera at one instant (lab coordinates, µm): gaze rotation G (eye -> lab), the eye's centre
    h, the camera's position C and axes (a, r, d), the focal plane's axial distance Zf and the perspective
    reference distance Z0."""
    G: np.ndarray
    h: np.ndarray
    C: np.ndarray
    a: np.ndarray
    r: np.ndarray
    d: np.ndarray
    Zf: float
    Z0: float
    telecentric: bool = True

    def M(self):
        """eye -> camera as (3 x 3, offset): cam = M p_eye + m = (r . (p - C), d . (p - C), a . (p - C))."""
        B = np.stack([self.r, self.d, self.a])
        return B @ self.G, B @ (self.h - self.C)

    def turned(self, G):
        """The same instant with the eye turned to G."""
        return dataclasses.replace(self, G=np.asarray(G, float))


class Camera:
    """Projection through a Pose onto a W x H sensor at um_per_px (at the reference distance Z0 for a perspective
    camera), and the ray cast of the globe at its pixels."""

    def __init__(self, um_per_px, W, H):
        self.um, self.W, self.H = float(um_per_px), int(W), int(H)

    def cam_of_eye(self, p_eye, pose: Pose):
        M, m = pose.M()
        return np.asarray(p_eye, float) @ M.T + m

    def pixels(self, cam, pose: Pose):
        """Camera-frame points (N, 3) -> pixels (N, 2)."""
        X, Y, Z = cam[:, 0], cam[:, 1], cam[:, 2]
        if not pose.telecentric:
            X, Y = X * pose.Z0 / Z, Y * pose.Z0 / Z
        return np.stack([X / self.um + self.W / 2.0, Y / self.um + self.H / 2.0], 1)

    def project_eye(self, p_eye, pose: Pose):
        """Eye points -> (pixel (N, 2), axial distance Z (N,), defocus Z - Zf (N,))."""
        cam = self.cam_of_eye(p_eye, pose)
        return self.pixels(cam, pose), cam[:, 2], cam[:, 2] - pose.Zf

    def project_patch(self, xyz, patch: PatchFrame, pose: Pose):
        """Patch points -> (pixel, Z, defocus)."""
        return self.project_eye(patch.to_eye(xyz), pose)

    def rays(self, px, pose: Pose):
        """(origins, unit directions) of the rays through pixel positions (N, 2)."""
        px = np.asarray(px, float)
        X = (px[:, 0] - self.W / 2.0) * self.um
        Y = (px[:, 1] - self.H / 2.0) * self.um
        if pose.telecentric:
            o = pose.C[None] + X[:, None] * pose.r + Y[:, None] * pose.d
            return o, np.broadcast_to(pose.a, o.shape).copy()
        u = pose.a[None] + (X / pose.Z0)[:, None] * pose.r + (Y / pose.Z0)[:, None] * pose.d
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        return np.broadcast_to(pose.C, u.shape).copy(), u

    def surface_at_pixels(self, px, pose: Pose, R, patch: PatchFrame | None = None):
        """Ray-cast the globe (radius R about the eye's centre) at pixel positions (N, 2). Returns a dict: S (lab
        points), Z (axial distance), cos_i (cosine between the ray and the inward normal), eye (eye points), xy
        (patch coordinates, when a patch is given) and hit (rays that meet the globe)."""
        o, u = self.rays(px, pose)
        S = ray_sphere(o, u, pose.h, R)
        hit = np.isfinite(S).all(1)
        S = np.where(hit[:, None], S, pose.h)
        n = (S - pose.h) / R
        out = dict(S=S, Z=(S - pose.C) @ pose.a, cos_i=-np.einsum("ij,ij->i", u, n), eye=(S - pose.h) @ pose.G, hit=hit)
        if patch is not None:
            out["xy"] = patch.to_patch(out["eye"])[:, :2]
        return out


class TorchCamera:
    """Camera.project_patch on a torch device, for the red cells of a frame (millions of points per sub-exposure).
    torch is imported only here: the rest of this module needs numpy alone."""

    def __init__(self, patch: PatchFrame, um_per_px, W, H, device):
        import torch
        self.torch = torch
        self.patch, self.um, self.W, self.H, self.dev = patch, float(um_per_px), int(W), int(H), device
        f = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=device)
        self.c, self.e1, self.e2 = f(patch.c), f(patch.e1), f(patch.e2)
        self.cx, self.cy, self.R = float(patch.centre_xy[0]), float(patch.centre_xy[1]), float(patch.R)

    def to_eye(self, x):
        """(N, 3) patch points -> (N, 3) float64 eye points."""
        torch = self.torch
        x = x.double()
        u, v = x[:, 0] - self.cx, x[:, 1] - self.cy
        rho = torch.hypot(u, v)
        inv = torch.where(rho > 1e-9, 1.0 / torch.clamp(rho, min=1e-12), torch.zeros_like(rho))
        t = (u * inv)[:, None] * self.e1 + (v * inv)[:, None] * self.e2
        alpha = rho / self.R
        n = torch.cos(alpha)[:, None] * self.c + torch.sin(alpha)[:, None] * t
        return (self.R - x[:, 2])[:, None] * n

    def project(self, x, pose: Pose):
        """Patch points -> (pixel (N, 2) float32, axial distance (N,) float32)."""
        torch = self.torch
        M, m = pose.M()
        cam = self.to_eye(x) @ torch.as_tensor(M, device=self.dev).T + torch.as_tensor(m, device=self.dev)
        X, Y, Z = cam[:, 0], cam[:, 1], cam[:, 2]
        if not pose.telecentric:
            X, Y = X * pose.Z0 / Z, Y * pose.Z0 / Z
        return torch.stack([X / self.um + self.W / 2.0, Y / self.um + self.H / 2.0], 1).float(), Z.float()


# ------------------------------------------------------------------------------------------------ a burst's view

class FieldView:
    """The true camera of a burst for synth.camera.Renderer: the lamp's camera at the burst's first instant (pose),
    the view's network drawn in the frame of the field's centre (patch, PatchFrame.of_view). Lengths in µm.

    synth's frames put their first row at the bottom of the field (show them with origin="lower"), so the image's
    rows here run up, against the camera's d: a renderer row is H - the camera's row."""

    def __init__(self, camera: Camera, pose: Pose, patch: PatchFrame, R):
        self.camera, self.pose, self.patch, self.R = camera, pose, patch, float(R)
        hit = axis_hit(pose, R)
        if hit is None:
            raise ValueError("the camera's axis misses the globe")
        self.hit = hit
        self.Z_hit = float(pose.a @ (hit - pose.C))
        self.cos_i = float(-pose.a @ ((hit - pose.h) / R))

    @property
    def incidence_deg(self):
        return math.degrees(math.acos(min(1.0, self.cos_i)))

    @property
    def focus_um(self):
        """The focal plane's axial distance behind the surface point under the axis."""
        return self.pose.Zf - self.Z_hit

    def project(self, xyz):
        """Patch points -> (X right, Y up) µm in the image about its centre (at the reference distance), and the
        axial distance behind the surface point under the axis (µm)."""
        cam = self.camera.cam_of_eye(self.patch.to_eye(xyz), self.pose)
        X, Y, Z = cam[:, 0], cam[:, 1], cam[:, 2]
        if not self.pose.telecentric:
            X, Y = X * self.pose.Z0 / Z, Y * self.pose.Z0 / Z
        return X, -Y, Z - self.Z_hit

    def surface(self, col, row):
        """The globe under synth pixel positions (column, row from the bottom; arrays of one shape): the surface's
        axial distance behind the point under the axis (µm; NaN where the ray misses), the cosine of incidence, and
        the eye and lab points there."""
        col, row = np.broadcast_arrays(np.asarray(col, float), np.asarray(row, float))
        px = np.c_[col.ravel(), self.camera.H - row.ravel()]
        sf = self.camera.surface_at_pixels(px, self.pose, self.R)
        depth = np.where(sf["hit"], sf["Z"] - self.Z_hit, np.nan).reshape(col.shape)
        return depth, sf["cos_i"].reshape(col.shape), sf["eye"].reshape(col.shape + (3,)), sf["S"].reshape(col.shape + (3,))


# ------------------------------------------------------------------------------------------------ the state

@dataclass
class State:
    """Everything that sets the view, in the units of the JSON file (mm, degrees). docs/slit_lamp_state.md has
    every field's meaning, unit and axes."""
    # the patient
    seed: int = 0                                    # the synthetic patient: synth.gaze.patient(seed)
    gaze_deg: tuple = (0.0, 0.0)                     # (h, v): h + temporal, v + up; Listing's law from the primary position
    torsion_deg: float = 0.0                         # extra roll about the line of sight, + counter-clockwise seen by the microscope
    head_offset_mm: tuple = (0.0, 0.0, 0.0)          # the eye's centre in the lab, from its rest position
    # the microscope and its camera
    lamp_yaw_deg: float = 0.0                        # where the microscope stands: + on the temporal (+x) side
    lamp_pitch_deg: float = 0.0                      # + above the eye, looking down
    joystick_mm: tuple = (0.0, 0.0)                  # the microscope moved across its axis: + image right, + image up
    focus_travel_mm: float = 0.0                     # the microscope moved along its axis, + towards the eye
    working_distance_mm: float = Instrument.working_distance_mm
    magnification: float = 16.0                      # µm per pixel = Instrument.um_per_px_at_1x / magnification
    sensor_px: tuple = (1920, 632)                   # columns, rows (the recorder's strip)
    projection: str = "telecentric"                  # or "perspective" (centre at C)
    image_roll_deg: float = 0.0                      # the camera turned about its axis, + clockwise in the image
    # the light arm: it pivots about the microscope's focal point
    light_yaw_deg: float = -30.0                     # where the lamp housing stands: + temporal
    light_pitch_deg: float = 0.0                     # + above
    beam_width_mm: float = 8.0                       # across the slit
    beam_height_mm: float = 8.0                      # along the slit
    beam_rotation_deg: float = 0.0                   # the slit turned about the beam; 0: its height vertical
    beam_brightness: float = 1.0                     # 1: the recordings' exposure level where the axis meets the tissue
    diffuser: bool = True                            # diffuse light (as recorded): the slit's footprint is ignored
    ambient: float = 0.03                            # light outside the beam, as a share of the beam's

    def to_dict(self):
        d = dataclasses.asdict(self)
        return {"schema": SCHEMA, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_dict(cls, d):
        """A state from its JSON form; an unknown field or another schema is refused."""
        d = dict(d)
        schema = d.pop("schema", SCHEMA)
        if schema != SCHEMA:
            raise ValueError(f"state schema {schema!r}, this code reads {SCHEMA!r}")
        names = {f.name for f in dataclasses.fields(cls)}
        bad = set(d) - names
        if bad:
            raise ValueError(f"unknown state fields: {sorted(bad)}")
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @property
    def um_per_px(self):
        return Instrument.um_per_px_at_1x / float(self.magnification)


def radius_um(seed):
    """The globe's radius of patient `seed` (synth.gaze.patient), without growing its network."""
    from .gaze import patient_anatomy
    return float(patient_anatomy(seed).radius_um)


def gaze_rotation(st: State):
    """G (eye -> lab): Listing's law to the gaze, then the torsion about the line of sight."""
    G = listing(*st.gaze_deg)
    if st.torsion_deg:
        G = rot_axis(G @ np.array([0.0, 0.0, 1.0]), math.radians(st.torsion_deg)) @ G
    return G


def pose(st: State, R=None) -> Pose:
    """The state's instant as a Pose. At rest (joystick and focus travel 0) the axis passes through the eye's rest
    centre and the focal plane touches the globe there: C = -a (R + working distance). The joystick moves the camera
    across its axis, the focus travel along it. Neither follows the surface: moving the joystick off the centre leaves
    the focal plane in front of the tissue by the sphere's sag, as on the instrument."""
    R = radius_um(st.seed) if R is None else float(R)
    a, r, d = camera_axes(st.lamp_yaw_deg, st.lamp_pitch_deg, st.image_roll_deg)
    WD = st.working_distance_mm * 1000.0
    C = -a * (R + WD) + st.joystick_mm[0] * 1000.0 * r - st.joystick_mm[1] * 1000.0 * d + st.focus_travel_mm * 1000.0 * a
    return Pose(G=gaze_rotation(st), h=np.asarray(st.head_offset_mm, float) * 1000.0, C=C, a=a, r=r, d=d, Zf=WD, Z0=WD,
                telecentric=st.projection == "telecentric")


def camera(st: State) -> Camera:
    return Camera(st.um_per_px, *st.sensor_px)


def axis_hit(p: Pose, R):
    """Where the camera's axis first meets the globe (lab), or None."""
    hit = ray_sphere(p.C[None], p.a[None], p.h, R)[0]
    return hit if np.isfinite(hit).all() else None


def autofocus(st: State, depth_um=150.0, R=None) -> State:
    """The state with the focus travel set so that the focal plane lies depth_um below the surface (along its
    normal) where the camera's axis meets the globe: what an operator does to focus on the vessels at the field's
    centre."""
    R = radius_um(st.seed) if R is None else float(R)
    p = pose(dataclasses.replace(st, focus_travel_mm=0.0), R)
    hit = axis_hit(p, R)
    if hit is None:
        raise ValueError("the microscope's axis misses the globe")
    cos_i = float(-p.a @ ((hit - p.h) / R))
    travel_um = float(p.a @ (hit - p.C)) + depth_um / max(cos_i, 1e-3) - p.Zf
    return dataclasses.replace(st, focus_travel_mm=round(travel_um / 1000.0, 6))


def nearest_point(p: Pose, R):
    """The globe's point nearest the camera (lab): telecentric, the point whose normal points along -a; perspective,
    the point on the line from C to the eye's centre."""
    if p.telecentric:
        return p.h - p.a * R
    u = (p.h - p.C) / np.linalg.norm(p.h - p.C)
    return p.h - u * R


def eye_view(st: State, R, edge_points=24):
    """What a 3D page needs to stand where the state's camera stands, in eye coordinates (mm): the point under the
    axis, the axis (into the eye), the image's up, the scale, the field's outline on the globe (the rays through
    the sensor's edge where they meet it) and the globe's nearest point."""
    p, cam = pose(st, R), camera(st)
    to_eye = lambda x: p.G.T @ (np.asarray(x, float) - p.h)
    hit = axis_hit(p, R)
    if hit is None:
        raise ValueError("the camera's axis misses the globe")
    t = np.linspace(0.0, 1.0, edge_points, endpoint=False)
    W, H = cam.W, cam.H
    edge = np.concatenate([np.c_[t * W, 0 * t], np.c_[W + 0 * t, t * H], np.c_[W - t * W, H + 0 * t], np.c_[0 * t, H - t * H]])
    sf = cam.surface_at_pixels(edge, p, R)
    outline = [to_eye(x) * 1e-3 for x, ok in zip(sf["S"], sf["hit"]) if ok]
    return dict(target=(to_eye(hit) * 1e-3).tolist(), axis=(p.G.T @ p.a).tolist(), up=(-(p.G.T @ p.d)).tolist(),
                um_per_px=float(st.um_per_px), outline=np.asarray(outline).tolist(),
                nearest=(to_eye(nearest_point(p, R)) * 1e-3).tolist())


def project_lab(p: Pose, um, W, H, S):
    """Lab points (N, 3) -> pixels (N, 2), axial distance (N,)."""
    q = np.asarray(S, float) - p.C
    X, Y, Z = q @ p.r, q @ p.d, q @ p.a
    if not p.telecentric:
        X, Y = X * p.Z0 / Z, Y * p.Z0 / Z
    return np.stack([X / um + W / 2.0, Y / um + H / 2.0], 1), Z


def beam_axes(st: State):
    """The beam's direction (lamp to eye) and the slit's across (w) and along (v) directions, lab."""
    b = -direction_of(st.light_yaw_deg, st.light_pitch_deg)
    w = np.cross(b, [0.0, 1.0, 0.0])
    w /= np.linalg.norm(w)
    v = np.cross(w, b)
    q = math.radians(st.beam_rotation_deg)
    return b, math.cos(q) * w + math.sin(q) * v, -math.sin(q) * w + math.cos(q) * v


def beam_light(st: State, p: Pose, S, n):
    """Relative light at lab surface points S with outward normals n: Lambert's cosine against the beam times the
    slit's footprint (soft edges, 40 µm; ignored behind a diffuser), 1 x brightness at the beam's centre on a
    surface facing it. Returns (light, beam direction, across, along, pivot)."""
    b, w, v = beam_axes(st)
    P = p.C + p.a * p.Zf                                              # the pivot: the microscope's focal point
    lam = np.clip(-(np.asarray(n) @ b), 0.0, 1.0)
    if st.diffuser:
        inside = np.ones(len(S))
    else:
        soft = 40.0
        sx = np.abs((S - P) @ w) - 500.0 * st.beam_width_mm
        sy = np.abs((S - P) @ v) - 500.0 * st.beam_height_mm
        inside = 1.0 / (1.0 + np.exp(np.clip(sx / soft, -50, 50))) / (1.0 + np.exp(np.clip(sy / soft, -50, 50)))
    return st.beam_brightness * lam * (st.ambient + (1.0 - st.ambient) * inside), b, w, v, P


def lid_margins(v_deg, radius_um, upper_lid_mm, lower_lid_mm, closing=0.0, gain_down=1.0, gain_up=0.8, lower_gain=0.3):
    """Heights (mm, head frame, at the fissure's middle) of the upper and lower lid margins for a vertical gaze: the
    upper lid follows the eye down one to one and up somewhat less, the lower lid less (synth.gaze.Oculomotor holds
    the gains and their sources); a blink closes them (0 open, 1 shut)."""
    R = radius_um * 1e-3
    gain = gain_down if v_deg < 0 else gain_up
    upper = R * math.sin(math.asin(float(np.clip(upper_lid_mm / R, -1, 1))) + math.radians(gain * v_deg))
    lower = R * math.sin(math.asin(float(np.clip(lower_lid_mm / R, -1, 1))) + math.radians(lower_gain * v_deg))
    meet = lower + 0.15 * (upper - lower)
    return upper + closing * (meet - upper), lower + closing * (meet - lower)


def lid_depth_um(x_mm, y_mm, upper_mm, lower_mm, half_width_mm):
    """How far (µm) head-frame points lie under a lid (positive: covered), the fissure an ellipse-like opening of
    half width half_width_mm whose margins are at upper_mm and lower_mm in its middle."""
    shape = np.sqrt(np.clip(1 - (np.asarray(x_mm) / half_width_mm) ** 2, 0, None))
    depth = np.maximum(y_mm - upper_mm * shape, lower_mm * shape - y_mm) * 1000.0
    return np.where(np.abs(x_mm) > half_width_mm, 1e4, depth)


def solve(st: State, R=None, grid_px=16, lids=None):
    """What the state gives, JSON-ready: the camera, the eye, where the axis meets the tissue, the globe's nearest
    point to the camera, the focal surface and coarse maps of the surface's defocus, incidence and light over the
    sensor. lids: (upper_lid_mm, lower_lid_mm) at primary gaze, to add the lid margins at this gaze."""
    R = radius_um(st.seed) if R is None else float(R)
    p = pose(st, R)
    um, (W, H) = st.um_per_px, st.sensor_px
    to_eye = lambda S: (np.asarray(S) - p.h) @ p.G
    L = lambda v: [round(float(x), 6) for x in v]
    out = dict(schema=SOLUTION_SCHEMA, state=st.to_dict(), radius_mm=R / 1000.0, um_per_px=um, sensor_px=[W, H])
    out["camera"] = dict(position_mm=L(p.C / 1000), axis=L(p.a), right=L(p.r), down=L(p.d), projection=st.projection,
                         focal_plane_axial_mm=p.Zf / 1000, field_mm=[W * um / 1000, H * um / 1000],
                         lab_to_camera=[L(p.r), L(p.d), L(p.a)])
    out["eye"] = dict(centre_mm=L(p.h / 1000), rotation_eye_to_lab=[L(row) for row in p.G], line_of_sight=L(p.G @ [0, 0, 1.0]))
    hit = axis_hit(p, R)
    if hit is not None:
        cos_i = float(-p.a @ ((hit - p.h) / R))
        Zh = float(p.a @ (hit - p.C))
        out["axis_hit"] = dict(lab_mm=L(hit / 1000), eye_mm=L(to_eye(hit[None])[0] / 1000),
                               px=L(project_lab(p, um, W, H, hit[None])[0][0]),
                               incidence_deg=round(math.degrees(math.acos(min(1.0, cos_i))), 4),
                               focal_plane_below_surface_um=round((p.Zf - Zh) * cos_i, 3),
                               focal_plane_behind_surface_axial_um=round(p.Zf - Zh, 3))
    else:
        out["axis_hit"] = None
    near = nearest_point(p, R)
    npx, nZ = project_lab(p, um, W, H, near[None])
    out["nearest_point"] = dict(lab_mm=L(near / 1000), eye_mm=L(to_eye(near[None])[0] / 1000), px=L(npx[0]),
                                in_field=bool(0 <= npx[0, 0] < W and 0 <= npx[0, 1] < H),
                                axial_mm=round(float(nZ[0]) / 1000, 6),
                                in_front_of_focal_plane_um=round(float(p.Zf - nZ[0]), 3))
    # the focal surface: the plane Z = Zf, and the circle where it cuts the globe (in focus on it)
    P0 = p.C + p.a * p.Zf
    dc = float(p.a @ (P0 - p.h))
    fs = dict(plane_point_mm=L(P0 / 1000), plane_normal=L(-p.a), note="a plane across the axis (no field curvature)")
    if abs(dc) < R:
        cc = p.h + p.a * dc
        rc = math.sqrt(R * R - dc * dc)
        ang = np.linspace(0, 2 * np.pi, 721)
        ring = cc[None] + rc * (np.cos(ang)[:, None] * p.r[None] + np.sin(ang)[:, None] * p.d[None])
        rp, _ = project_lab(p, um, W, H, ring)
        vis = (rp[:, 0] >= 0) & (rp[:, 0] < W) & (rp[:, 1] >= 0) & (rp[:, 1] < H)
        fs.update(circle_centre_mm=L(cc / 1000), circle_radius_mm=rc / 1000, circle_px_in_field=[L(v) for v in rp[vis][::4]])
    out["focal_surface"] = fs
    # coarse maps over the sensor
    ys, xs = np.arange(grid_px / 2, H, grid_px), np.arange(grid_px / 2, W, grid_px)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    sf = Camera(um, W, H).surface_at_pixels(np.c_[xx.ravel(), yy.ravel()], p, R)
    ok = sf["hit"]
    nrm = (sf["S"] - p.h) / R
    D = sf["Z"] - p.Zf
    D[~ok] = np.nan
    light, b, w, v, Pv = beam_light(st, p, sf["S"], nrm)
    light[~ok] = 0
    shp = yy.shape
    out["maps"] = dict(grid_px=grid_px, rows=len(ys), cols=len(xs),
                       surface_defocus_um=np.round(D.reshape(shp), 2).tolist(),
                       incidence_deg=np.round(np.degrees(np.arccos(np.clip(sf["cos_i"], 0, 1))).reshape(shp), 3).tolist(),
                       light=np.round(light.reshape(shp), 4).tolist(), hit=ok.reshape(shp).astype(int).tolist(),
                       note="surface_defocus_um: the globe's surface along the pixel's ray minus the focal plane (+ behind "
                            "it); a vessel at depth z below the surface adds z / cos(incidence)")
    Dv = D[ok]
    centre = np.nanmedian(D.reshape(shp)[len(ys) // 2, len(xs) // 2 - 1:len(xs) // 2 + 1])
    out["field_summary"] = dict(surface_defocus_um_min=float(np.nanmin(Dv)) if len(Dv) else None,
                                surface_defocus_um_max=float(np.nanmax(Dv)) if len(Dv) else None,
                                share_nearer_than_centre=float(np.mean(Dv < centre)) if len(Dv) else None,
                                globe_missed_share=float(1 - ok.mean()))
    out["beam"] = dict(pivot_mm=L(Pv / 1000), direction=L(b), across_slit=L(w), along_slit=L(v), diffuser=st.diffuser)
    if lids is not None:
        out["lids_mm"] = dict(zip(("upper", "lower"), lid_margins(st.gaze_deg[1], R, *lids)))
    return out


# ---------------------------------------------------------------------------------------------- previews

class Scene:
    """Vessel centrelines for previews: polylines in eye coordinates (µm) with calibre, depth below the surface,
    kind and signed red-cell speed, plus the globe and lid geometry."""

    def __init__(self, points, offsets, diameter_um, depth_um, radius_um, meta, kind=None, rbc_velocity_mm_s=None):
        self.points = np.asarray(points, np.float64)
        self.off = np.asarray(offsets, np.int64)
        self.diam = np.asarray(diameter_um, np.float64)
        self.depth = np.asarray(depth_um, np.float64)
        self.R = float(radius_um)
        self.meta = dict(meta)
        self.kind = None if kind is None else np.asarray(kind)
        self.speed = None if rbc_velocity_mm_s is None else np.asarray(rbc_velocity_mm_s, np.float64)
        self.edge_of_point = np.repeat(np.arange(len(self.off) - 1), np.diff(self.off))

    @classmethod
    def from_network(cls, edges, flow, globe_R, meta, depth_of=None):
        """From network edges in eye coordinates (synth.eye.Eye.network) and their flow; depth_of(points) gives
        each point's depth below the surface (default: R - |p|)."""
        pts, off, diam, dep, kind, speed = [], [0], [], [], [], []
        for i, e in enumerate(edges):
            if len(e.points) < 2 or e.kind == "bed":
                continue
            p = np.asarray(e.points, float)
            pts.append(p)
            off.append(off[-1] + len(p))
            diam.append(float(e.diameter))
            z = globe_R - np.linalg.norm(p, axis=1) if depth_of is None else depth_of(p)
            dep.append(float(np.median(z)))
            kind.append(e.kind)
            speed.append(float(flow.rbc_velocity[i]) * 1e-3 if flow is not None else 0.0)
        return cls(np.vstack(pts), off, diam, dep, globe_R, meta, np.array(kind), np.array(speed))

    @classmethod
    def from_eye(cls, eye):
        """Every vessel of a whole eye (synth.eye.Eye or synth.gaze.patient)."""
        a = eye.anatomy
        meta = dict(fissure_half_width_mm=a.fissure_half_width_mm, upper_lid_mm=a.upper_lid_mm,
                    lower_lid_mm=a.lower_lid_mm, radius_um=eye.globe.R, seed=eye.seed)
        return cls.from_network(eye.network.edges, eye.flow, eye.globe.R, meta)

    def save(self, path):
        np.savez_compressed(path, points=self.points.astype(np.float32), offsets=self.off, diameter_um=self.diam,
                            depth_um=self.depth, radius_um=self.R, meta=json.dumps(self.meta),
                            kind=self.kind if self.kind is not None else np.array([]),
                            rbc_velocity_mm_s=self.speed if self.speed is not None else np.array([]))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        kind = z["kind"] if "kind" in z and len(z["kind"]) else None
        speed = z["rbc_velocity_mm_s"] if "rbc_velocity_mm_s" in z and len(z["rbc_velocity_mm_s"]) else None
        return cls(z["points"], z["offsets"], z["diameter_um"], z["depth_um"], float(z["radius_um"]),
                   json.loads(str(z["meta"])), kind, speed)


def preview(st: State, scene: Scene, scale=0.5, optics=None):
    """A quick frame (uint8, H x W at `scale`): the sclera lit by the beam, every vessel centreline drawn at its
    calibre with its blur (depth of field along the axis from the true distance to the focal plane, plus the
    tissue's scatter) and the lids. Not the renderer: no red cells, texture, noise or smear; it shows where things
    are, how sharp and how lit. optics: dict(defocus_um_per_um, scatter_um_at_500, scatter_power, psf_px); by
    default the one-eye renderer's (synth.anatomy.OneEyeOptics)."""
    import cv2
    from .anatomy import OneEyeOptics
    o = OneEyeOptics()
    optics = dict(dict(defocus_um_per_um=o.defocus_um_per_um, scatter_um_at_500=o.scatter_um_at_500,
                       scatter_power=o.scatter_power, psf_px=0.9), **(optics or {}))
    R = scene.R
    p = pose(st, R)
    um, (W, H) = st.um_per_px, st.sensor_px
    w, h = int(round(W * scale)), int(round(H * scale))
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / scale, (np.arange(w) + 0.5) / scale, indexing="ij")
    sf = Camera(um, W, H).surface_at_pixels(np.c_[xx.ravel(), yy.ravel()], p, R)
    ok = sf["hit"]
    nrm = (sf["S"] - p.h) / R
    light, *_ = beam_light(st, p, sf["S"], nrm)
    light = np.where(ok, light, 0.0).reshape(h, w)
    ci_map = np.clip(sf["cos_i"], 0.05, 1).reshape(h, w)
    # vessels: each polyline segment projected, its blur level from its defocus and its scatter
    P = scene.points @ p.G.T + p.h
    px, Z = project_lab(p, um, W, H, P)
    n_out = (P - p.h) / np.linalg.norm(P - p.h, axis=1, keepdims=True)
    cosp = -(n_out @ p.a)
    facing = cosp > 0.02
    e = scene.edge_of_point
    dep = scene.depth[e]
    sig_um = np.sqrt((optics["psf_px"] * um) ** 2 + (optics["defocus_um_per_um"] * (Z - p.Zf)) ** 2
                     + (optics["scatter_um_at_500"] * (np.maximum(dep, 0) / np.clip(cosp, 0.05, 1) / 500.0)
                        ** optics["scatter_power"]) ** 2)
    sig_px = sig_um / um * scale
    levels = np.array([0.0, 1.0, 2.0, 3.5, 6.0, 10.0, 16.0, 26.0])
    lev = np.clip(np.searchsorted(levels, sig_px), 0, len(levels) - 1)
    od = np.zeros((len(levels), h, w), np.float32)
    seg_ok = (e[:-1] == e[1:]) & facing[:-1] & facing[1:]
    a0, a1 = px[:-1] * scale, px[1:] * scale
    inb = seg_ok & (np.minimum(a0[:, 0], a1[:, 0]) < w + 50) & (np.maximum(a0[:, 0], a1[:, 0]) > -50) & \
        (np.minimum(a0[:, 1], a1[:, 1]) < h + 50) & (np.maximum(a0[:, 1], a1[:, 1]) > -50)
    idx = np.flatnonzero(inb)
    for k in range(len(levels)):
        sel = idx[lev[idx] == k]
        if not len(sel):
            continue
        img = np.zeros((h * 4, w * 4), np.float32)
        th = np.maximum(1, np.round(scene.diam[e[sel]] / um * scale * 4)).astype(int)
        strength = np.round(np.minimum(0.035 * scene.diam[e[sel]], 3.0), 1)    # optical density at the centre
        A = np.round(a0[sel] * 4).astype(np.int32)
        B = np.round(a1[sel] * 4).astype(np.int32)
        for t in np.unique(th):
            for s_ in np.unique(strength[th == t]):
                m = (th == t) & (strength == s_)
                layer = np.zeros_like(img)
                cv2.polylines(layer, list(np.stack([A[m], B[m]], 1)), False, float(s_), int(t), lineType=cv2.LINE_AA)
                img = np.maximum(img, layer)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        od[k] = cv2.GaussianBlur(img, (0, 0), levels[k]) if levels[k] > 0.3 else img
    frame = light * 0.85 * (0.6 + 0.4 * ci_map) * np.exp(-od.sum(0))
    if "upper_lid_mm" in scene.meta:                     # the lids, fixed to the head
        hx = (sf["S"][:, 0] - p.h[0]) / 1000.0
        hy = (sf["S"][:, 1] - p.h[1]) / 1000.0
        upper, lower = lid_margins(st.gaze_deg[1], R, scene.meta["upper_lid_mm"], scene.meta["lower_lid_mm"])
        depth = np.where(ok, lid_depth_um(hx, hy, upper, lower, scene.meta["fissure_half_width_mm"]), 1e4)
        mask = np.clip(0.5 + depth / 50.0, 0, 1).reshape(h, w)
        frame = frame * (1 - mask) + 0.35 * light * mask
    return np.clip(frame * 230, 0, 255).astype(np.uint8)


def main(argv=None):
    """python -m synth.lamp STATE.json OUT_PREFIX [--scene SCENE.npz]: the solution and a preview. Without a saved
    scene the patient's whole eye is grown from the state's seed first (about 2-3 minutes)."""
    import argparse
    import cv2
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("state")
    ap.add_argument("out_prefix")
    ap.add_argument("--scene", help="a Scene saved with Scene.save (else grown from the state's seed)")
    args = ap.parse_args(argv)
    st = State.load(args.state)
    if args.scene:
        scene = Scene.load(args.scene)
    else:
        from .gaze import patient
        scene = Scene.from_eye(patient(st.seed))
    out = solve(st, scene.R, lids=(scene.meta["upper_lid_mm"], scene.meta["lower_lid_mm"]))
    with open(args.out_prefix + ".json", "w") as f:
        json.dump(out, f, indent=1)
    cv2.imwrite(args.out_prefix + ".png", preview(st, scene))
    near = out["nearest_point"]
    print(f"{args.out_prefix}.json, .png: axis hit {out['axis_hit'] and out['axis_hit']['px']}, nearest point "
          f"{near['px']} (in field: {near['in_field']}), surface defocus {out['field_summary']['surface_defocus_um_min']:.0f}"
          f" to {out['field_summary']['surface_defocus_um_max']:.0f} µm")


if __name__ == "__main__":
    main()
