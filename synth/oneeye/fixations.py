"""Where one patient is looked at: a seeded plan of slit-lamp states for one OneEye.

    from synth.oneeye import fixations
    plan = fixations.plan(oe)                      # [(name, synth.lamp.State, session), ...]

Every plan has, for the patient's seed:
- one straight-on field ("straight"): the microscope's axis through the eye's centre (joystick 0), so it meets the
  tissue along the normal; the patient's gaze puts a point of the patch, drawn at random away from its edges, under it;
- small steps from it ("step1", ...): the patient looks step_deg further in a random one of four directions (left, right,
  up, down), each step from the last (a 4° step moves the field about 0.86 mm, a third of its height: neighbouring
  fields overlap). A direction that would take the field off the patch is not taken; when none fits, the step is
  halved (down to step_deg / 32). The step actually taken is the change of gaze_deg from the previous state;
- one oblique field ("oblique"): the microscope moved across its axis (joystick) by R sin(angle), angle drawn in
  oblique_deg, so its axis meets the tissue at that angle; the gaze puts the straight-on field's tissue back under it.
  The globe's nearest point to the camera then lies off the field's centre, often outside the field.
Every field lies wholly on the patch (its corners and the middles of its edges, ray-cast to the globe, inside the
patch's box), is focused focus_um below the surface where the axis meets it (synth.lamp.autofocus), and has its
centre clear of the lids. Each fixation has its own session (the random streams of its motion, focus, cells and noise).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .. import lamp as L

DIRECTIONS = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, 1.0), "down": (0.0, -1.0)}


def _hit_eye(st, R):
    """The eye point (eye coordinates) where the state's axis meets the globe, or None."""
    p = L.pose(st, R)
    hit = L.axis_hit(p, R)
    return None if hit is None else p.G.T @ (hit - p.h)


def gaze_onto(st, target_eye, R, iters=30):
    """The state with its gaze set so that its axis meets the globe at the eye point target_eye (Newton steps on
    the gaze angles; the rest of the state is kept)."""
    t = np.asarray(target_eye, float) / np.linalg.norm(target_eye)
    g = np.array(st.gaze_deg, float)
    for _ in range(iters):
        def err(gz):
            e = _hit_eye(dataclasses.replace(st, gaze_deg=(float(gz[0]), float(gz[1]))), R)
            return None if e is None else e / np.linalg.norm(e) - t
        e0 = err(g)
        if e0 is None:
            raise ValueError("the axis misses the globe at this gaze")
        if np.linalg.norm(e0) < 1e-9:
            break
        J = np.zeros((3, 2))
        for j in range(2):
            d = np.zeros(2); d[j] = 1e-3
            J[:, j] = (err(g + d) - e0) / 1e-3
        step = np.linalg.lstsq(J, -e0, rcond=None)[0]
        g = g + np.clip(step, -10, 10)
    return dataclasses.replace(st, gaze_deg=(round(float(g[0]), 6), round(float(g[1]), 6)))


def _under_lid(oe, st):
    """How far (µm) the axis's tissue lies under a lid (negative: open), the lids at this gaze."""
    lids = oe.eye.lids
    R = oe.eye.R
    p = L.pose(st, R)
    hit = L.axis_hit(p, R)
    up, lo = L.lid_margins(st.gaze_deg[1], lids["radius_um"], lids["upper_lid_mm"], lids["lower_lid_mm"])
    head = (hit - p.h) * 1e-3
    return float(L.lid_depth_um(head[0], head[1], up, lo, lids["fissure_half_width_mm"]))


def field_on_patch(oe, st, R, margin_um=0.0):
    """Whether the state's whole field lies on the patch, margin_um inside its box: the sensor's corners and the
    middles of its edges, ray-cast to the globe."""
    cam = L.camera(st)
    W, H = cam.W, cam.H
    px = np.array([[0, 0], [W / 2, 0], [W, 0], [W, H / 2], [W, H], [W / 2, H], [0, H], [0, H / 2]], float)
    sf = cam.surface_at_pixels(px, L.pose(st, R), R, patch=oe.frame)
    if not sf["hit"].all():
        return False
    x, y = sf["xy"][:, 0], sf["xy"][:, 1]
    x0, x1, y0, y1 = oe.box
    return bool(np.all((x >= x0 + margin_um) & (x <= x1 - margin_um) & (y >= y0 + margin_um) & (y <= y1 - margin_um)))


def plan(oe, n_steps=4, step_deg=4.0, oblique_deg=(8.0, 12.0), lamp_yaw_deg=30.0, light_yaw_deg=-30.0, focus_um=150.0,
         margin_um=0.0, session0=21, base: L.State | None = None):
    """The patient's plan: [(name, State, session)], seeded by oe.seed. base: the lamp's state (sensor, magnification,
    projection, light arm) to start from; margin_um: how far every field keeps inside the patch's edges."""
    R = float(oe.eye.R)
    rng = np.random.default_rng([int(oe.seed), 4404])
    base = base or L.State(seed=int(oe.seed), lamp_yaw_deg=lamp_yaw_deg, light_yaw_deg=light_yaw_deg)
    W, H = base.sensor_px
    um = base.um_per_px
    m_x = 0.5 * W * um + margin_um
    m_y = 0.5 * H * um + margin_um
    x0, x1, y0, y1 = oe.box
    if x1 - x0 < 2 * m_x or y1 - y0 < 2 * m_y:
        raise ValueError("the patch is smaller than the field")
    st0 = dataclasses.replace(base, joystick_mm=(0.0, 0.0), focus_travel_mm=0.0, gaze_deg=(-lamp_yaw_deg - 5.0, 0.0))
    for _ in range(200):                                   # the straight-on field: a random point away from the edges
        xy = (rng.uniform(x0 + m_x, x1 - m_x), rng.uniform(y0 + m_y, y1 - m_y))
        target = oe.frame.to_eye(np.array([[xy[0], xy[1], 0.0]]))[0]
        st = gaze_onto(st0, target, R)
        if _under_lid(oe, st) < -300.0 and field_on_patch(oe, L.autofocus(st, focus_um, R), R, margin_um):
            break
    else:
        raise ValueError("no straight-on field on the patch and clear of the lids")
    out = [("straight", L.autofocus(st, focus_um, R), session0)]
    cur = st
    for k in range(n_steps):
        cand = None
        for size in (step_deg * 0.5 ** k for k in range(6)):
            for name in rng.permutation(list(DIRECTIONS)):
                d = DIRECTIONS[name]
                c = dataclasses.replace(cur, gaze_deg=(cur.gaze_deg[0] + size * d[0], cur.gaze_deg[1] + size * d[1]))
                if _hit_eye(c, R) is not None and _under_lid(oe, c) < -300.0 \
                        and field_on_patch(oe, L.autofocus(c, focus_um, R), R, margin_um):
                    cand = c
                    break
            if cand is not None:
                break
        if cand is None:
            raise ValueError("no step in any direction keeps the field on the patch")
        cur = cand
        out.append((f"step{k + 1}", L.autofocus(cur, focus_um, R), session0 + 1 + k))
    angle = float(rng.uniform(*oblique_deg))
    j = R * 1e-3 * math.sin(math.radians(angle))
    for name in rng.permutation(list(DIRECTIONS)):
        d = DIRECTIONS[name]
        ob = gaze_onto(dataclasses.replace(st, joystick_mm=(round(j * d[0], 6), round(j * d[1], 6))), target, R)
        if _under_lid(oe, ob) < -300.0 and field_on_patch(oe, L.autofocus(ob, focus_um, R), R, margin_um):
            break
    else:
        raise ValueError("no oblique field on the patch and clear of the lids")
    out.append(("oblique", L.autofocus(ob, focus_um, R), session0 + 1 + n_steps))
    return out


def incidence_deg(st, R):
    """The angle (degrees) between the state's axis and the globe's normal where it meets the tissue."""
    p = L.pose(st, R)
    hit = L.axis_hit(p, R)
    n = (hit - p.h) / R
    return math.degrees(math.acos(min(1.0, float(-p.a @ n))))
