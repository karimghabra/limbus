"""Where one patient is looked at: a seeded plan of slit-lamp states for one OneEye.

    from synth.oneeye import fixations
    plan = fixations.plan(oe)                      # [(name, synth.lamp.State, session), ...]

Every plan has, for the patient's seed:
- one straight-on field ("straight"): the microscope's axis through the eye's centre (joystick 0), so it meets the
  tissue along the normal; the patient's gaze puts a point of the patch, drawn at random away from its edges, under it;
- small steps from it ("step1", ...): the patient looks step_deg further in a random one of four directions (left, right,
  up, down), each step from the last, each field still on the patch (a 4° step moves the field about 0.86 mm, a
  third of its height: neighbouring fields overlap);
- one oblique field ("oblique"): the microscope moved across its axis (joystick) by R sin(angle), angle drawn in
  oblique_deg, so its axis meets the tissue at that angle; the gaze puts the straight-on field's tissue back under it.
  The globe's nearest point to the camera then lies off the field's centre, often outside the field.
Every field is focused focus_um below the surface where the axis meets it (synth.lamp.autofocus), and no field's centre
lies under a lid. Each fixation has its own session (the random streams of its motion, focus, cells and noise).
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


def _on_patch(oe, eye_pt, margin_um):
    x, y = oe.frame.to_patch(np.asarray(eye_pt)[None])[0][:2]
    x0, x1, y0, y1 = oe.box
    return x0 + margin_um <= x <= x1 - margin_um and y0 + margin_um <= y <= y1 - margin_um


def plan(oe, n_steps=4, step_deg=4.0, oblique_deg=(8.0, 12.0), lamp_yaw_deg=30.0, light_yaw_deg=-30.0, focus_um=150.0,
         margin_um=None, session0=21, base: L.State | None = None):
    """The patient's plan: [(name, State, session)], seeded by oe.seed. base: the lamp's state (sensor, magnification,
    projection, light arm) to start from; margin_um: how far the axis's tissue keeps from the patch's edges (default:
    half the field's width and height on the patch, so the field stays on it)."""
    R = float(oe.eye.R)
    rng = np.random.default_rng([int(oe.seed), 4404])
    base = base or L.State(seed=int(oe.seed), lamp_yaw_deg=lamp_yaw_deg, light_yaw_deg=light_yaw_deg)
    W, H = base.sensor_px
    um = base.um_per_px
    m_x = 0.5 * W * um if margin_um is None else margin_um
    m_y = 0.5 * H * um if margin_um is None else margin_um
    x0, x1, y0, y1 = oe.box
    if x1 - x0 < 2 * m_x or y1 - y0 < 2 * m_y:
        raise ValueError("the patch is smaller than the field")
    st0 = dataclasses.replace(base, joystick_mm=(0.0, 0.0), focus_travel_mm=0.0, gaze_deg=(-lamp_yaw_deg - 5.0, 0.0))
    for _ in range(200):                                   # the straight-on field: a random point away from the edges
        xy = (rng.uniform(x0 + m_x, x1 - m_x), rng.uniform(y0 + m_y, y1 - m_y))
        target = oe.frame.to_eye(np.array([[xy[0], xy[1], 0.0]]))[0]
        st = gaze_onto(st0, target, R)
        if _under_lid(oe, st) < -300.0:
            break
    else:
        raise ValueError("no straight-on field clear of the lids")
    out = [("straight", L.autofocus(st, focus_um, R), session0)]
    cur = st
    for k in range(n_steps):
        for _ in range(50):
            d = DIRECTIONS[rng.choice(list(DIRECTIONS))]
            cand = dataclasses.replace(cur, gaze_deg=(cur.gaze_deg[0] + step_deg * d[0], cur.gaze_deg[1] + step_deg * d[1]))
            e = _hit_eye(cand, R)
            if e is not None and _on_patch(oe, e, min(m_x, m_y) * 0.5) and _under_lid(oe, cand) < -300.0:
                break
        else:
            raise ValueError("no step stays on the patch")
        cur = cand
        out.append((f"step{k + 1}", L.autofocus(cur, focus_um, R), session0 + 1 + k))
    angle = float(rng.uniform(*oblique_deg))
    j = R * 1e-3 * math.sin(math.radians(angle))
    for _ in range(20):
        d = DIRECTIONS[rng.choice(list(DIRECTIONS))]
        ob = gaze_onto(dataclasses.replace(st, joystick_mm=(round(j * d[0], 6), round(j * d[1], 6))), target, R)
        if _under_lid(oe, ob) < -300.0:
            break
    else:
        raise ValueError("no oblique field clear of the lids")
    out.append(("oblique", L.autofocus(ob, focus_um, R), session0 + 1 + n_steps))
    return out


def incidence_deg(st, R):
    """The angle (degrees) between the state's axis and the globe's normal where it meets the tissue."""
    p = L.pose(st, R)
    hit = L.axis_hit(p, R)
    n = (hit - p.h) / R
    return math.degrees(math.acos(min(1.0, float(-p.a @ n))))
