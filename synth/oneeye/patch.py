"""One eye: a V4.1 patient (synth.twin) laid on the patient's whole eye (synth.eye), its boundary pressures taken
from the whole eye's solve.

    from synth.gaze import patient
    from synth.oneeye import OneEye, fit_scale
    eye = patient(564)                              # the whole eye (minutes; pickle it for reuse)
    oe = OneEye(564, eye, cache_dir=CACHE)          # V4.1 patient 564 on it (minutes once, then from CACHE)
    fit_scale(oe)                                   # the eye's pressure drop scaled to V4.1's median speed
    oe.net, oe.flow, oe.frame                       # the patch network, its flow, where it lies (synth.lamp.PatchFrame)

The whole eye is the one globe: its radius, limbus, lids and the pressures of its network. The V4.1 patient (vsnet and
Murray's law, synth.twin) is a flat patch of tissue; here it is cut to the bulbar conjunctiva (from the limbus to short
of the fornix) and laid on the globe at the temporal conjunctiva, its limbus side towards the limbus. The eye's own
vessels there are not drawn; every boundary node of the patch takes its pressure from the eye's vessels of the same
side (arterial or venous) and calibre near it, and the patch's flow is solved again (synth.haemodynamics). That is
one-way coupling: the eye drives the patch, the patch does not load the eye.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np

from ..lamp import PatchFrame

ARTERIAL = ("arteriole", "conjunctival artery", "episcleral artery", "ciliary artery", "communicating artery", "perforating artery")
VENOUS = ("venule", "conjunctival vein", "episcleral vein", "limbal vein", "communicating vein")
FIELD_PX = (1920, 632)          # the V4.1 patients' field at 3.26 µm/px (the recordings' strip), plus their margin


def v41_patient(seed, cache_dir=None, field=FIELD_PX, log=print):
    """V4.1 patient `seed` as the V4.1 set drew it (synth.twin.family around V41, V41S for every fourth seed): a dict
    with scene, net, E, info, flow, and spec (the camera settings that vary with the patient)."""
    from ..twin import engine, family, vsnet
    base = vsnet.V41S if seed % 4 == 0 else vsnet.V41
    params, spec = family.draw(seed, base=base)
    pt = engine.Patient(seed, params, cache_dir=cache_dir, field=field, log=log)
    return dict(scene=pt.scene, net=pt.net, E=pt.E, info=pt.info, flow=pt.flow, spec=spec)


def crop_network(net, flow, E, box):
    """The patch network cut to the box (x0, x1, y0, y1): edges wholly outside are dropped, an edge crossing the cut
    is cut there and each new end (one, or two for an edge that crosses the box from outside to outside) becomes a
    boundary node of its side. Returns (net, E, kept edge indices). The spline
    of a cut edge is refitted on its kept stretch (the truth reads E[i]['spline'])."""
    from scipy.interpolate import make_interp_spline
    from .. import network as snet
    from ..twin import hsnet
    nodes = list(np.asarray(net.nodes, float))
    edges, newE, kept = [], [], []
    boundary = dict(net.boundary)
    bp = dict(getattr(net, "boundary_pressure", {}) or {})
    bx = box
    for i, (e, ei) in enumerate(zip(net.edges, E)):
        x = e.points[:, 0]
        inside = (x >= bx[0]) & (x <= bx[1]) & (e.points[:, 1] >= bx[2]) & (e.points[:, 1] <= bx[3])
        if inside.all():
            edges.append(e); newE.append(ei); kept.append(i)
            continue
        if not inside.any():
            continue
        # keep the longest run inside that touches an end node (a vessel leaving and coming back keeps one end)
        runs = np.split(np.arange(len(x)), np.flatnonzero(np.diff(inside.astype(int))) + 1)
        runs = [r for r in runs if inside[r[0]] and len(r) >= 3]
        if not runs:
            continue
        start_runs = [r for r in runs if r[0] == 0]
        end_runs = [r for r in runs if r[-1] == len(x) - 1]
        run = start_runs[0] if start_runs else (end_runs[0] if end_runs else max(runs, key=len))
        pts = e.points[run].copy()
        side = "arterial" if "arter" in e.kind else ("venous" if any(k in e.kind for k in ("vein", "venul")) else None)
        if side is None:                     # a capillary: its side by the direction of its flow is not known here
            side = "venous"
        u, v = e.u, e.v
        if run[0] != 0:
            u = len(nodes)
            nodes.append(pts[0])
            boundary[u] = side
        if run[-1] != len(x) - 1:
            v = len(nodes)
            nodes.append(pts[-1])
            boundary[v] = side
        ne = copy.copy(e)
        ne.points = pts
        ne.u, ne.v = u, v
        if getattr(e, "width", None) is not None and len(e.width) == len(x):
            ne.width = e.width[run]
        L_old = float(np.linalg.norm(np.diff(e.points, axis=0), axis=1).sum())
        L_new = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if getattr(e, "length_override", None):          # vsnet's resistance length (flattened lumens) shrinks with it
            ne.length_override = float(e.length_override) * L_new / max(L_old, 1e-9)
        nei = dict(ei)
        nei["u"], nei["v"] = u, v
        nei["cut"] = dict(box_um=[float(v) for v in bx], kept_points=[int(run[0]), int(run[-1])])
        # the spline (x, y, z, d against arc length s) over the kept stretch, re-based at s = 0
        B = ei["spline"]
        gs, gx = ei["geom"]["s"], ei["geom"]["xyz"]
        s0 = float(gs[np.argmin(np.linalg.norm(gx - pts[0], axis=1))])
        s1 = float(gs[np.argmin(np.linalg.norm(gx - pts[-1], axis=1))])
        s0, s1 = min(s0, s1), max(s0, s1)
        ss = np.linspace(s0, s1, max(8, int((s1 - s0) / 5.0)))
        nei["spline"] = make_interp_spline(ss - s0, B(ss), k=3)
        nei["geom"] = hsnet.geometry(nei["spline"], step=hsnet.SAMPLE_UM)
        keep_s = (ei["s"] >= s0) & (ei["s"] <= s1)
        for key in ("path", "q", "s", "d"):
            if key in ei and len(ei[key]) == len(ei["s"]):
                nei[key] = np.asarray(ei[key])[keep_s]
        nei["s"] = nei["s"] - s0
        edges.append(ne); newE.append(nei); kept.append(i)
    used = sorted({e.u for e in edges} | {e.v for e in edges})
    remap = {o: n for n, o in enumerate(used)}
    nodes = np.asarray([nodes[o] for o in used])
    for e in edges:
        e.u, e.v = remap[e.u], remap[e.v]
    for ei in newE:
        ei["u"], ei["v"] = remap.get(ei["u"], ei["u"]), remap.get(ei["v"], ei["v"])
    boundary = {remap[k]: v for k, v in boundary.items() if k in remap}
    # a node that lost all but one edge to the cut is a dead end: make it a boundary node of its edge's side
    deg = np.bincount(np.r_[[e.u for e in edges], [e.v for e in edges]], minlength=len(nodes))
    for n_ in np.flatnonzero(deg == 1):
        if n_ not in boundary:
            e = next(e for e in edges if n_ in (e.u, e.v))
            boundary[int(n_)] = "arterial" if "arter" in e.kind else "venous"
    dom = (max(net.domain[0], bx[0]), min(net.domain[1], bx[1]), max(net.domain[2], bx[2]), min(net.domain[3], bx[3]))
    out = snet.Network(nodes, edges, boundary, dom, net.field_of_view, dict(net.vessel_names))
    for k_, v_ in vars(net).items():
        if (k_ not in vars(out) or k_ == "boundary_offset") and k_ not in ("nodes", "edges", "boundary", "domain", "boundary_pressure"):
            setattr(out, k_, v_)
    out.boundary_pressure = {remap[k]: v for k, v in bp.items() if k in remap}
    return out, newE, np.array(kept)


class EyePressures:
    """The whole eye's pressure field by side and calibre: a boundary node of the patch at an eye point takes the
    weighted mean pressure of the eye's vessels of its side within reach, weighted by distance and by calibre."""

    def __init__(self, eye):
        from scipy.spatial import cKDTree
        net, fl, g, a = eye.network, eye.flow, eye.globe, eye.anatomy
        E = net.edges
        self.R = float(g.R)
        self.theta_limbus = float(g.theta_limbus)
        kind = np.array([e.kind for e in E])
        P = np.asarray(fl.pressure, float)
        u, v = np.array([e.u for e in E]), np.array([e.v for e in E])
        self.mid = np.array([e.points[len(e.points) // 2] for e in E])
        self.d = np.array([e.diameter for e in E], float)
        self.p = 0.5 * (P[u] + P[v])
        self.side = np.where(np.isin(kind, ARTERIAL), 1, np.where(np.isin(kind, VENOUS), -1, 0))
        self.trees = {s: (cKDTree(self.mid[self.side == s]), np.flatnonzero(self.side == s)) for s in (1, -1)}
        self.fornix_mm = dict(a.fornix_mm)
        self.lids = dict(radius_um=self.R, upper_lid_mm=float(a.upper_lid_mm), lower_lid_mm=float(a.lower_lid_mm),
                         fissure_half_width_mm=float(a.fissure_half_width_mm))

    def at(self, p_eye, side, d_um, reach_um=1500.0, ell_um=500.0, calibre_log_sd=math.log(1.8)):
        tree, idx = self.trees[1 if side == "arterial" else -1]
        near = tree.query_ball_point(p_eye, reach_um)
        if not near:
            dist, j = tree.query(p_eye)
            return float(self.p[idx[j]]), dict(n=0, nearest_um=float(dist))
        j = idx[np.asarray(near)]
        dist = np.linalg.norm(self.mid[j] - p_eye, axis=1)
        w = np.exp(-0.5 * (dist / ell_um) ** 2) * np.exp(-0.5 * (np.log(np.maximum(self.d[j], 1.0) / max(d_um, 1.0)) / calibre_log_sd) ** 2)
        if w.sum() < 1e-12:
            w = np.exp(-0.5 * (dist / ell_um) ** 2)
        return float((w * self.p[j]).sum() / w.sum()), dict(n=int(len(j)), calibre_um=float((w * self.d[j]).sum() / w.sum()))


class OneEye:
    """V4.1 patient `seed` on the whole eye `eye` (synth.eye.Eye, e.g. synth.gaze.patient(seed)), at the temporal
    conjunctiva. patient: a built V4.1 patient (v41_patient's dict) in place of building it; cache_dir: where
    v41_patient keeps it; field: the patient's field (px at 3.26 µm/px)."""

    def __init__(self, seed, eye, patient=None, cache_dir=None, field=FIELD_PX, clock_deg=90.0, limbal_edge_s_um=300.0,
                 fornix_gap_um=200.0, scale_drop=1.0, log=print):
        d = patient if patient is not None else v41_patient(seed, cache_dir=cache_dir, field=field, log=log)
        self.seed = int(seed)
        self.scene, net0, E0, self.info, flow0 = (d[k] for k in ("scene", "net", "E", "info", "flow"))
        self.spec = dict(d.get("spec") or {})
        self.flow_v41 = flow0
        self.eye = EyePressures(eye)
        R = self.eye.R
        lsign = int(self.info["vs_meta"].get("limbus_sign", -1))
        x0, x1, y0, y1 = net0.domain
        # the patch is cut short of the fornix; its limbal edge lies limbal_edge_s_um from the limbus
        fornix = self.eye.fornix_mm["temporal" if abs(clock_deg - 90) < 45 else "nasal"] * 1000.0
        width = x1 - x0
        keep_len = min(width, fornix - fornix_gap_um - limbal_edge_s_um)
        # V4.1's network reaches past its domain on every side (the growth's margin): it is cut to the domain, so that
        # nothing of the patch lies on the cornea or over the eye's own vessels around it
        if lsign < 0:                                     # the limbus off the patch's -x side: +x points away from it
            box = (x0, min(x0 + keep_len, x1), y0, y1)
            along = "meridional_out"
        else:                                             # the limbus off the +x side: +x points towards it
            box = (max(x1 - keep_len, x0), x1, y0, y1)
            along = "meridional_in"
        centre = (x0 + 0.5 * width, 0.5 * (y0 + y1))
        s_c = limbal_edge_s_um + 0.5 * width              # the patch's centre, its limbal edge at limbal_edge_s_um
        self.net, self.E, self.kept = crop_network(net0, flow0, E0, box)
        self.box = tuple(float(v) for v in box)
        self.frame = PatchFrame.at(R, self.eye.theta_limbus + s_c / R, clock_deg, centre, x_along=along)
        self.s_centre_um = float(s_c)
        self.clock_deg = float(clock_deg)
        self.scene = dataclasses.replace(self.scene, optics=dataclasses.replace(self.scene.optics, eye_radius_um=R))
        self.set_pressures(scale_drop)

    def set_pressures(self, scale_drop=1.0):
        """Boundary pressures from the eye, then the patch's flow. scale_drop scales every boundary pressure's height
        above the eye's lowest venous boundary pressure here (1: the eye's pressures as they are)."""
        from .. import haemodynamics
        net = self.net
        bn = sorted(net.boundary)
        pts = self.frame.to_eye(np.asarray(net.nodes, float)[bn])
        press, info = {}, {}
        for n_, p_eye in zip(bn, pts):
            e = next(e for e in net.edges if n_ in (e.u, e.v))
            p, inf = self.eye.at(p_eye, net.boundary[n_], float(e.diameter))
            press[n_] = p
            info[n_] = dict(inf, side=net.boundary[n_], d_um=float(e.diameter), v41_mmhg=float(net.boundary_pressure.get(n_, np.nan)))
        lo = min(p for n_, p in press.items() if net.boundary[n_] == "venous")
        self.eye_pressure = dict(press)
        net.boundary_pressure = {n_: lo + scale_drop * (p - lo) for n_, p in press.items()}
        self.boundary_info = info
        self.scale_drop = scale_drop
        self.flow = haemodynamics.solve(net, self.scene.physiology)
        return self.flow

    def speed_table(self):
        """Median red-cell speed by width class: V4.1's own flow (kept edges) and this one."""
        d = np.array([e.diameter for e in self.net.edges])
        v_new = np.abs(np.asarray(self.flow.rbc_velocity))
        v_old = np.abs(np.asarray(self.flow_v41.rbc_velocity))[self.kept]
        rows = []
        for lo, hi in [(0, 20), (20, 40), (40, 80), (80, 120), (120, 1000)]:
            s = (d >= lo) & (d < hi)
            if s.any():
                rows.append(dict(width_um=f"{lo}-{hi}", edges=int(s.sum()), v41_mm_s=round(float(np.median(v_old[s])), 3),
                                 one_eye_mm_s=round(float(np.median(v_new[s])), 3),
                                 same_direction=round(float(np.mean(np.sign(self.flow.flow[s]) == np.sign(np.asarray(self.flow_v41.flow)[self.kept][s]))), 3)))
        return rows


def fit_scale(oe, lo_um=10.0, hi_um=40.0, iters=6):
    """The one scale of the eye's pressure drop that gives the patch V4.1's median red-cell speed in vessels lo-hi µm
    wide (flow is near linear in the drop: a secant on the median). Returns (scale, target speed mm/s)."""
    d = np.array([e.diameter for e in oe.net.edges])
    sel = (d >= lo_um) & (d < hi_um)
    target = float(np.median(np.abs(np.asarray(oe.flow_v41.rbc_velocity))[oe.kept][sel]))
    k = 1.0
    for _ in range(iters):
        oe.set_pressures(k)
        m = float(np.median(np.abs(np.asarray(oe.flow.rbc_velocity))[sel]))
        if abs(m / target - 1) < 0.005:
            break
        k *= target / m
    return k, target
