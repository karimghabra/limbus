"""The eye in the head, and the slit lamp that records it: a patient from a seed, where the eye points, how it moves
while it fixates and between fixations, the lids that cover part of it, and bursts recorded at any gaze.

    from synth.gaze import patient, SlitLamp
    eye = patient(7)                                    # the same seed is always the same patient
    lamp = SlitLamp(eye, aim=(40.0, 0.0))               # the camera aimed 40° temporal of the primary gaze
    burst = lamp.record(gaze=(-10.0, 5.0), n_frames=16) # the patient looks 10° nasal and 5° up: frames + truth

Head coordinates: µm, the eye's centre at the origin, +z towards the camera in primary gaze, +y up, +x towards the
temporal side (a left eye seen from in front, as synth.eye). Gaze (h, v) in degrees: h positive temporal, v
positive up. The eye turns about its centre (the globe's centre stands for the centre of rotation, about 13 mm
behind the cornea) by Listing's law: from the primary position about the axis perpendicular to both the primary and
the new direction, so a gaze has no torsion of its own. The camera is fixed in the head (the patient rests on a chin
rest); its axis meets the globe at the direction aim = (h, v) in head coordinates. Sources: docs §12.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import lamp as L
from .camera import Motion, cover_motion
from .eye import Eye, EyeAnatomy, Pose, assemble_view, view_scene
from .lamp import direction_of, listing                       # noqa: F401  (the gaze rotations live in synth.lamp)
from .simulate import render_network



@dataclass
class Oculomotor:
    """Fixational and voluntary eye movements, the lids and blinks (docs §12)."""
    drift_arcmin_per_s: float = 52.0               # ocular drift with the head fixed [Cherici2012]
    microsaccade_rate_hz: float = 1.3              # [Cherici2012]; 1-2 per second [MartinezConde2004]
    microsaccade_arcmin: tuple = (20.0, 7.0)       # amplitude mean, SD [Cherici2012]
    fixation_error_deg: float = 0.25               # SD of where a fixation lands about its target (assumed, docs §12)
    head_motion_um: float = 176.0                  # SD of the image's motion over 5 s on a chin rest [Felder2016]
    head_motion_s: float = 2.0                     # its correlation time (assumed)
    saccade_ms_per_deg: float = 2.7                # duration grows 2.7 ms per degree [Baloh1975]
    saccade_ms_base: float = 22.0                  # duration of the smallest saccades (assumed)
    lid_gain_down: float = 1.0                     # the upper lid follows the eye down one to one [BeckerFuchs1988]
    lid_gain_up: float = 0.8                       # and upward somewhat less [BeckerFuchs1988] (ratio assumed)
    lower_lid_gain: float = 0.3                    # the lower lid moves less (assumed)
    blink_rate_per_min: float = 14.0               # primary gaze 8.0-21.0 per minute [Doughty2001]
    blink_duration_s: float = 0.3                  # closing, closed and reopening (assumed)
    lid_margin_um: float = 600.0                   # the dark lid margin and lashes seen at its edge (assumed)


def patient_anatomy(seed: int) -> EyeAnatomy:
    """The globe, limbus and fissure of patient `seed`, drawn about their cited means within the cited spread (docs
    §12), without growing the network."""
    return _draw_patient(seed)[0]


def _draw_patient(seed: int):
    rng = np.random.default_rng([seed, 2026])
    k = lambda mean, sd, lo, hi: float(np.clip(rng.normal(mean, sd), lo, hi))
    a = replace(EyeAnatomy(),
                radius_um=k(12200.0, 600.0, 11000.0, 13500.0),          # 11.2-13.1 mm [Jesus2017, Choi2014]
                limbus_radius_um=k(5900.0, 210.0, 5400.0, 6400.0),      # 11.80 ± 0.42 mm white to white [GaneshLin2023]
                fissure_half_width_mm=k(12.8, 0.6, 11.5, 14.0),         # 25.6 mm wide [Rana2023] (spread assumed)
                upper_lid_mm=k(4.1, 0.5, 3.0, 5.2),                      # [Rana2023] (spread assumed)
                lower_lid_mm=k(-5.9, 0.5, -7.0, -4.8))
    return a, rng, k


def patient(seed: int, fine_region=None, scene=None) -> Eye:
    """A patient's eye from a seed: the globe, limbus, fissure and fornices drawn about their cited means within the
    cited spread, the heart rate and haematocrit likewise, then the whole vascular network grown from the same seed
    (docs §12). The same seed always gives the same eye."""
    from .anatomy import Scene
    a, rng, k = _draw_patient(seed)
    scene = scene or Scene()
    ph = scene.physiology
    ph = replace(ph, heart_rate_hz=1000.0 / k(909.0, 86.0, 700.0, 1150.0),       # 909 ± 86 ms [Neriyanuri2023]
                 inflow_discharge_haematocrit=k(ph.inflow_discharge_haematocrit, 0.025, 0.34, 0.46))
    return Eye(seed=seed, anatomy=a, scene=replace(scene, physiology=ph), fine_region=fine_region)


@dataclass
class Burst:
    """One recording at a fixation, with its exact truth. The frames' first row is the bottom (inferior) one, as in
    synth.eye.overview: show them with imshow(frame, origin="lower")."""
    result: object                  # synth.simulate.Result (frames, network in the camera's coordinates, flow, ...)
    pose: Pose                      # where the camera's field lay on the globe in frame 0 (eye coordinates)
    gaze: np.ndarray                # (T, 2) degrees: the eye's actual gaze in every frame
    target: tuple                   # the commanded gaze
    occlusion: np.ndarray           # (T,) share of the field under a lid in every frame
    blink: np.ndarray               # (T,) how far a blink has closed the lids, 0..1
    poses: list                     # every frame's Pose (the field's centre and roll on the globe)


@dataclass
class SlitLamp:
    """The slit lamp, fixed in the head while the patient looks around, recording one eye through its true camera.

    state: a synth.lamp.State placing the microscope (where it stands, the joystick, the focus travel, the
    magnification and sensor); its gaze and head offset are where each recording starts from. Without a state, aim
    (h, v) degrees places a microscope at that head direction looking at the eye's centre (lamp yaw h, pitch v),
    focused at the scene's focus depth below the surface where its axis meets the globe. The camera never looks down
    the surface's normal by construction: with the joystick moved or the eye turned off the axis it sees the globe
    obliquely, the globe's nearest point anywhere in the field or beyond it, and every pixel's focus follows its true
    distance from the focal plane. scene: the camera settings (field size, magnification, optics): the eye's own by
    default, the state's magnification and sensor size when a state is given."""
    eye: Eye
    aim: tuple = (40.0, 0.0)
    scene: object = None
    motor: Oculomotor = field(default_factory=Oculomotor)
    seed: int = 0
    state: object = None

    def __post_init__(self):
        self.scene = view_scene(self.eye, Pose(), self.scene)
        if self.state is not None:
            st = self.state
            self.scene = replace(self.scene, anatomy=replace(self.scene.anatomy, um_per_px=st.um_per_px),
                                 width_px=int(st.sensor_px[0]), height_px=int(st.sensor_px[1]))
        else:
            sc = self.scene
            from .anatomy import Instrument
            st = L.State(seed=self.eye.seed, lamp_yaw_deg=float(self.aim[0]), lamp_pitch_deg=float(self.aim[1]),
                         magnification=Instrument.um_per_px_at_1x / sc.anatomy.um_per_px, sensor_px=(sc.width_px, sc.height_px))
            st = L.autofocus(st, sc.optics.focus_depth_um, self.eye.globe.R)
        self.state = st
        self.camera = L.camera(st)
        self.rng = np.random.default_rng([self.eye.seed, self.seed, 41])
        self.t = 0.0                                   # session clock, s
        self.head = np.zeros(2)                        # head offset on the chin rest, µm (across the camera's axis: right, up)
        self.next_blink = self.rng.exponential(60.0 / self.motor.blink_rate_per_min)

    # ---------------------------------------------------------------- geometry
    def pose_at(self, gaze, head=(0.0, 0.0)):
        """The lamp's synth.lamp.Pose with the eye at gaze (h, v) and the head moved by head (µm, across the camera's
        axis: image right, up) from the state's head offset."""
        p = L.pose(replace(self.state, gaze_deg=tuple(float(g) for g in gaze)), self.eye.globe.R)
        return replace(p, h=p.h + head[0] * p.r - head[1] * p.d)

    def field_pose(self, gaze, head=(0.0, 0.0)):
        """The Pose (eye coordinates) of the tissue under the camera's axis for a gaze and head offset, and the roll of
        the camera's image about it (the image's right in the surface's frame there)."""
        g = self.eye.globe
        p = self.pose_at(gaze, head)
        hit = L.axis_hit(p, g.R)
        if hit is None:
            raise ValueError("the camera's axis misses the globe")
        p_eye = p.G.T @ (hit - p.h)
        s, clock, _ = g.surface_coordinates(p_eye[None])
        pose = Pose(s_mm=float(s[0]) / 1000.0, clock_deg=float(clock[0]))
        c, e_circ, e_mer = g.frame(pose.s_mm * 1000.0, pose.clock_deg)
        r_eye = p.G.T @ p.r
        roll = math.degrees(math.atan2(float(r_eye @ e_mer), float(r_eye @ e_circ)))
        return pose, roll

    def view(self, gaze, head=(0.0, 0.0)):
        """The lamp's true camera for a recording starting at gaze and head (synth.lamp.FieldView), its field frame
        that of field_pose."""
        pose, roll = self.field_pose(gaze, head)
        patch = L.PatchFrame.of_view(self.eye.globe, pose.s_mm * 1000.0, pose.clock_deg, roll)
        return L.FieldView(self.camera, self.pose_at(gaze, head), patch, self.eye.globe.R)

    def camera_in_field(self, gaze, head=(0.0, 0.0)):
        """The camera relative to the tissue under its axis (for synth.mapping): its position and axes in the frame
        of field_pose's field (x along the image's right on the surface, y along its up, z out of the eye), µm."""
        v = self.view(gaze, head)
        p, B = v.pose, np.stack([v.patch.e1, v.patch.e2, v.patch.c], 1)          # columns: the frame in the eye
        to_l = lambda vec: B.T @ (p.G.T @ vec)
        return dict(C=B.T @ (p.G.T @ (p.C - p.h)), a=to_l(p.a), r=to_l(p.r), d=to_l(p.d), telecentric=p.telecentric,
                    Z0=p.Z0, um=self.camera.um, W=self.camera.W, H=self.camera.H)

    def lid_margins(self, v_deg, closing=0.0):
        """Heights (mm, head coordinates, at the fissure's middle) of the upper and lower lid margins for a vertical
        gaze, the upper lid following the eye [BeckerFuchs1988], a blink closing them (0 open, 1 shut)."""
        a, m = self.eye.anatomy, self.motor
        return L.lid_margins(v_deg, self.eye.globe.R, a.upper_lid_mm, a.lower_lid_mm, closing, m.lid_gain_down,
                             m.lid_gain_up, m.lower_lid_gain)

    # ---------------------------------------------------------------- movement
    def _fixational(self, n, dt, target):
        """Gaze (n, 2) degrees and head offsets (n, 2) µm through a fixation."""
        m, rng = self.motor, self.rng
        gaze = np.zeros((n, 2))
        land = np.asarray(target, float) + rng.normal(0, m.fixation_error_deg, 2)
        g = land.copy()
        # drift: a random walk whose mean speed is the cited one (a 2D Gaussian step of SD s has mean length s sqrt(pi/2))
        step_sd = m.drift_arcmin_per_s / 60.0 * dt / math.sqrt(math.pi / 2)
        head = np.zeros((n, 2))
        h = self.head.copy()
        rho = math.exp(-dt / m.head_motion_s)
        head_sd = m.head_motion_um / math.sqrt(2)
        for k in range(n):
            g = g + rng.normal(0, step_sd, 2)
            if rng.random() < m.microsaccade_rate_hz * dt:
                amp = max(rng.normal(*m.microsaccade_arcmin), 3.0) / 60.0
                back = land - g                                # microsaccades tend to correct the drift
                ang = math.atan2(back[1], back[0]) + rng.normal(0, 0.8)
                g = g + amp * np.array([math.cos(ang), math.sin(ang)])
            h = rho * h + math.sqrt(1 - rho ** 2) * rng.normal(0, head_sd, 2)
            gaze[k] = g
            head[k] = h
        self.head = h
        return gaze, head

    def saccade_duration(self, amplitude_deg):
        return (self.motor.saccade_ms_base + self.motor.saccade_ms_per_deg * amplitude_deg) * 1e-3

    def _blinks(self, n, dt):
        """How far the lids are closed in each frame (0..1)."""
        out = np.zeros(n)
        m = self.motor
        for k in range(n):
            tk = self.t + k * dt
            if tk >= self.next_blink + m.blink_duration_s:
                self.next_blink = tk + self.rng.exponential(60.0 / m.blink_rate_per_min)
            phase = (tk - self.next_blink) / m.blink_duration_s
            if 0 <= phase <= 1:
                # fast closing, a short closed spell, slower reopening
                out[k] = min(phase / 0.25, 1.0) if phase < 0.4 else max(0.0, 1 - (phase - 0.4) / 0.6)
        return out

    # ---------------------------------------------------------------- recording
    def record(self, gaze, n_frames=16, previous=None, record_cells=False, record_masks=False, scene=None):
        """Ask the patient to look at gaze (h, v) degrees and record a burst once the eye has landed (the saccade
        from the previous gaze takes its main-sequence duration). Returns a Burst with the frames and the truth; a
        frame's first row is the bottom of the field (show it with origin="lower").

        The first frame is drawn through the lamp's true camera (synth.lamp.FieldView): at any angle to the surface,
        each pixel's focus from its own distance to the focal plane. The fixational movements and the head then move
        the image from frame to frame as a similarity (camera.Motion), as before; synth.oneeye moves the eye itself."""
        scene = scene or self.scene
        fps = scene.optics.fps
        dt = 1.0 / fps
        if previous is not None:
            self.t += self.saccade_duration(float(np.hypot(*(np.asarray(gaze) - np.asarray(previous))))) + 0.2
        gazes, heads = self._fixational(n_frames, dt, gaze)
        blink = self._blinks(n_frames, dt)
        poses, rolls = zip(*[self.field_pose(gazes[k], heads[k]) for k in range(n_frames)])
        ref = poses[0]
        g = self.eye.globe
        frame = g.frame(ref.s_mm * 1000.0, ref.clock_deg)
        um = scene.anatomy.um_per_px
        dx, dy, rot = np.zeros(n_frames), np.zeros(n_frames), np.zeros(n_frames)
        roll0 = math.radians(rolls[0])
        for k, p in enumerate(poses):
            centre = g.point(p.s_mm * 1000.0, p.clock_deg, 0.0)
            local = g.to_local(centre[None], frame)[0]
            # the tissue at the new centre appears at the image centre: the image moves by minus that offset, in the
            # camera's own (rolled) axes
            x, y = local[0], local[1]
            cr, sr = math.cos(roll0), math.sin(roll0)
            xc, yc = cr * x + sr * y, -sr * x + cr * y
            dx[k], dy[k] = -xc / um, -yc / um
            rot[k] = -(math.radians(rolls[k]) - roll0)
        view = self.view(gazes[0], heads[0])
        rng = np.random.default_rng([self.eye.seed, self.seed, int(self.t * 1000) % (2 ** 31)])
        o = scene.optics
        from .camera import _smooth
        # the focal plane stays where the state put it (the joystick does not refocus): its axial distance behind
        # the tissue under the axis, plus the focus's wander
        focus = view.focus_um + o.focus_wander_um * _smooth(rng, n_frames, 12.0)
        motion = Motion(dx, dy, rot, focus, np.zeros(0, int))
        shot = cover_motion(replace(scene, seed=int(rng.integers(2 ** 31))), motion)
        shot = replace(shot, margin_um=shot.margin_um + _oblique_margin_um(view, shot))
        net, flow = assemble_view(self.eye, ref, shot, fine=True, roll_deg=rolls[0])
        lids = _LidOccluder(self, shot, view, gazes, blink)
        result = render_network(shot, net, flow, motion, n_frames, record_cells=record_cells, record_masks=record_masks,
                                occluder=lids, time_offset=self.t, view=view)
        self.t += n_frames * dt
        return Burst(result, ref, gazes, tuple(gaze), lids.share, blink, list(poses))


def _oblique_margin_um(view, scene):
    """How much further than a straight-down view of the field an oblique camera sees on the tissue (µm): its corners
    stretched on the surface, and the deepest vessels shifted by their depth along the slant."""
    W, H = scene.width_px, scene.height_px
    col, row = np.array([0.0, W, 0.0, W]), np.array([0.0, 0.0, H, H])
    _, _, eye_pts, _ = view.surface(col, row)
    local = view.patch.to_patch(eye_pts.reshape(-1, 3))
    half = np.array([W, H]) * scene.anatomy.um_per_px / 2
    stretch = float(np.nanmax(np.abs(local[:, :2]) - half[None])) if np.isfinite(local).all() else 0.0
    slant = scene.anatomy.deep_plexus[1] * math.tan(math.radians(view.incidence_deg))
    return max(stretch, 0.0) + slant


class _LidOccluder:
    """Which part of each frame the lids cover, and what they look like there (skin, and the dark lid margin with
    its lashes), from the eye's actual gaze in that frame: each pixel's ray through the lamp's camera meets the globe
    at a point fixed to the eye, which the gaze carries to its place in the head."""

    def __init__(self, lamp, scene, view, gazes, blink):
        self.lamp, self.scene, self.view = lamp, scene, view
        self.gazes, self.blink = gazes, blink
        self.share = np.zeros(len(gazes))
        h, w = scene.height_px, scene.width_px
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.xx, self.yy = xx, yy
        rng = np.random.default_rng(scene.seed + 5)
        from .camera import texture_field
        self.skin = 1.12 * np.exp(0.6 * texture_field((h, w), scene, rng))

    def __call__(self, k, renderer):
        lamp = self.lamp
        h, w = self.xx.shape
        dx, dy, rot, _ = renderer.motion.at(k)
        # camera pixel -> frame-0 pixel -> the eye point the first frame's camera sees there -> head
        c = np.array([w / 2, h / 2])
        cos, sin = math.cos(-rot), math.sin(-rot)
        qx, qy = self.xx - c[0] - dx, self.yy - c[1] - dy
        px, py = cos * qx - sin * qy + c[0], sin * qx + cos * qy + c[1]
        _, _, p_eye, _ = self.view.surface(px, py)
        p_head = p_eye.reshape(-1, 3) @ listing(*self.gazes[k]).T
        upper, lower = lamp.lid_margins(float(self.gazes[k][1]), float(self.blink[k]))
        # distance into the lid (µm, positive under it), the larger of the two lids
        depth = L.lid_depth_um(p_head[:, 0] * 1e-3, p_head[:, 1] * 1e-3, upper, lower,
                               lamp.eye.anatomy.fissure_half_width_mm).reshape(h, w)
        edge = 25.0                                                # soft margin of the occlusion, µm
        mask = np.clip(0.5 + depth / (2 * edge), 0, 1).astype(np.float32)
        margin = lamp.motor.lid_margin_um
        dark = 1.0 - 0.75 * np.exp(-np.clip(depth, 0, None) / (0.35 * margin))
        lid = (self.skin * dark).astype(np.float32)
        self.share[k] = float(mask.mean())
        return mask, lid
