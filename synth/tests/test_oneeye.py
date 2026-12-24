"""One eye at the slit lamp (synth.oneeye): the vessel light law against the Monte Carlo reference, and a small
patient on a small eye recorded end to end (a straight and an oblique field, a few frames, on the processor).

    python -m pytest synth/tests/test_oneeye.py       # ~1-2 min (the eye and the patient are grown once)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from synth import lamp as L
from synth.oneeye import light as LM


# ----------------------------------------------------------------------------------- the light law (numpy only)

def test_light_law_matches_the_monte_carlo_reference():
    """The fitted law's peak contrast and width of single straight vessels against the reference's own values
    (docs/synthetic_conjunctiva_anatomy.md §13.4: lamp 45°, V4.1's spectrum, mu_scale 1, the reference's blood
    absorption): within 15 % of the contrast (0.005 absolute for the faintest) and 20 % of the width."""
    rows = LM.load_params()["reference"]["rows"]
    assert len(rows) == 9
    for r in rows:
        x, c = LM.profile(r["z_um"], r["d_um"], mu_scale=1.0)
        peak, width = float(c.max()), LM.fwhm(x, c)
        assert abs(peak - r["contrast"]) <= max(0.15 * r["contrast"], 0.005), (r, peak)
        assert abs(width - r["fwhm_um"]) <= 0.20 * r["fwhm_um"], (r, width)


def test_light_law_falls_with_depth_and_rises_with_calibre():
    c = {(z, d): LM.contrast(z, d, mu_scale=1.0) for z in (100, 220, 400, 550) for d in (20, 80, 150)}
    for d in (20, 80, 150):
        assert c[(100, d)] > c[(220, d)] > c[(400, d)] > c[(550, d)]
    for z in (100, 220, 400, 550):
        assert c[(z, 20)] < c[(z, 80)] < c[(z, 150)]
    # the halo of the light's way in darkens deep vessels more than shallow ones
    gain = lambda z: LM.contrast(z, 80, mu_scale=1.0) / LM.contrast(z, 80, mu_scale=1.0, in_pass=False)
    assert gain(550) > gain(100) > 1.0


def test_light_parameters_carry_their_provenance_and_calibration():
    P = LM.load_params()
    for key in ("law", "reference", "fit", "held_out"):
        assert P["provenance"][key]
    assert sorted(map(float, P["depths"])) == [60.0, 100.0, 150.0, 220.0, 300.0, 400.0, 550.0, 700.0]
    cal = P["calibration"]
    assert 0.3 < cal["mu_scale"] < 3.0
    assert LM.Light().resolved_mu_scale() == cal["mu_scale"]
    assert LM.Light(mu_scale=1.0).resolved_mu_scale() == 1.0
    assert LM.Light().vessels == "mc" and LM.Light().in_pass


# ----------------------------------------------------------------------------------- the V4.1 camera path (numpy only)

def test_camera_path_blink_closes_and_reopens_the_lids():
    """A blink at 0.3 s of a 1 s path at 200 fps: the lids stay open before it, close fast (shut from a quarter of
    its 0.3 s), stay shut, reopen more slowly and are open again once it is over (synth.gaze's blink)."""
    from synth.twin import acq
    path = acq.camera_path(200, 200.0, np.random.default_rng(5), first_blink_s=0.3, blink_rate_per_min=0.0)
    b, t = path["blink"], np.arange(200) / 200.0
    assert list(path["blink_starts"]) == [60]
    assert (b[t < 0.3 - 1e-9] == 0).all() and (b[t > 0.6 + 1e-9] == 0).all()
    shut = (t > 0.3 + 0.075 + 1e-9) & (t < 0.3 + 0.12 - 1e-9)
    assert shut.sum() >= 8 and np.allclose(b[shut], 1.0)
    closing, reopening = (t >= 0.3) & (t <= 0.375), (t >= 0.42) & (t <= 0.6)
    assert (np.diff(b[closing]) > 0).all() and (np.diff(b[reopening]) < 0).all()
    assert np.diff(b[closing]).mean() > -np.diff(b[reopening]).mean()


# ----------------------------------------------------------------------------------- the patch's cut (numpy only)

def _crossing_network():
    """Two arterioles from the left of the box (0..1000, 0..400 µm) to one node right of it: each crosses the box
    from outside to outside, and they meet only off the box."""
    from scipy.interpolate import make_interp_spline
    from synth import network as snet
    from synth.twin import hsnet
    nodes = np.array([[-500.0, 100.0, 0.0], [-500.0, 300.0, 0.0], [1500.0, 200.0, 0.0]])
    edges, E = [], []
    for u in (0, 1):
        p0, p1 = nodes[u], nodes[2]
        n = 60
        t = np.linspace(0.0, 1.0, n)
        pts = p0 + (p1 - p0) * t[:, None]
        s = t * float(np.linalg.norm(p1 - p0))
        B = make_interp_spline(s, np.c_[pts, np.full(n, 20.0)], k=3)
        edges.append(snet.Edge(u=u, v=2, points=pts, diameter=20.0, kind="arteriole", layer="conjunctival"))
        E.append(dict(u=u, v=2, spline=B, geom=hsnet.geometry(B), s=s, d=np.full(n, 20.0)))
    net = snet.Network(nodes, edges, {0: "arterial", 1: "arterial", 2: "venous"}, (-600.0, 1600.0, 0.0, 400.0),
                       (0.0, 1000.0, 0.0, 400.0), {})
    return net, E


def test_crop_gives_a_stretch_across_the_box_its_own_boundary_ends():
    """An edge that enters and leaves the box keeps its stretch inside with a new boundary node at each end: two such
    stretches that met only off the box share no node, so no flow can pass between them."""
    from synth.oneeye.patch import crop_network
    net, E = _crossing_network()
    box = (0.0, 1000.0, 0.0, 400.0)
    out, newE, kept = crop_network(net, None, E, box)
    assert list(kept) == [0, 1] and len(out.edges) == 2
    ends = []
    for e, ei in zip(out.edges, newE):
        assert (ei["u"], ei["v"]) == (e.u, e.v)
        for n_, p in ((e.u, e.points[0]), (e.v, e.points[-1])):
            assert out.boundary.get(n_) == "arterial"
            assert np.allclose(out.nodes[n_], p)
            assert box[0] <= p[0] <= box[1] and box[2] <= p[1] <= box[3]
        ends.append({e.u, e.v})
    assert not ends[0] & ends[1]
    assert len(out.nodes) == 4


# ----------------------------------------------------------------------------------- a recording end to end

@pytest.fixture(scope="module")
def small(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("networkx")
    from synth.eye import Eye
    from synth.oneeye import OneEye, fit_scale, v41_patient
    eye = Eye(seed=3, fine_region=(75.0, 105.0, 0.0, 5000.0))
    oe = OneEye(3, eye, patient=v41_patient(3, field=(320, 160), log=lambda *a: None), log=lambda *a: None)
    scale, target = fit_scale(oe)
    return oe, scale, target, tmp_path_factory.mktemp("oneeye")


def test_patch_lies_on_the_globe_with_the_eyes_pressures(small):
    oe, scale, target, _ = small
    R = oe.eye.R
    pts = oe.frame.to_eye(np.asarray(oe.net.nodes, float))
    # every patch node lies on or under the globe's surface by its depth
    depth = R - np.linalg.norm(pts, axis=1)
    assert np.allclose(depth, np.asarray(oe.net.nodes)[:, 2], atol=1.0)
    # every boundary node takes a pressure from the eye, and the patch's flow is conserved
    assert set(oe.net.boundary_pressure) == set(oe.net.boundary)
    err, _ = oe.flow.conservation(oe.net)
    assert err < 1e-6
    d = np.array([e.diameter for e in oe.net.edges])
    sel = (d >= 10) & (d < 40)
    assert abs(np.median(np.abs(oe.flow.rbc_velocity)[sel]) / target - 1) < 0.02
    assert scale > 0


def _steps_and_fields_on_patch(oe, plan, step_deg):
    """The plan's steps (each along one axis, step_deg or step_deg halved), after checking that every field's outline
    (the rays through the sensor's edge, where they meet the globe) lies on the patch."""
    steps = []
    for (_, a, _), (_, b, _) in zip(plan[:-2], plan[1:-1]):
        dh, dv = b.gaze_deg[0] - a.gaze_deg[0], b.gaze_deg[1] - a.gaze_deg[1]
        assert min(abs(dh), abs(dv)) < 1e-9
        steps.append(max(abs(dh), abs(dv)))
    assert all(min(abs(s - step_deg * 0.5 ** k) for k in range(6)) < 1e-6 for s in steps), steps
    x0, x1, y0, y1 = oe.box
    for name, st, _ in plan:
        outline = np.asarray(L.eye_view(st, oe.eye.R)["outline"]) * 1000.0
        assert len(outline) == 4 * 24, name
        xy = oe.frame.to_patch(outline)[:, :2]
        assert (xy[:, 0] >= x0 - 1).all() and (xy[:, 0] <= x1 + 1).all(), name
        assert (xy[:, 1] >= y0 - 1).all() and (xy[:, 1] <= y1 + 1).all(), name
    return steps


def test_fixation_plan_straight_steps_and_one_oblique(small):
    from synth.oneeye import fixations
    oe = small[0]
    base = L.State(seed=3, lamp_yaw_deg=30.0, light_yaw_deg=-30.0, sensor_px=(160, 64))
    plan = fixations.plan(oe, n_steps=3, base=base)
    names = [n for n, _, _ in plan]
    assert names == ["straight", "step1", "step2", "step3", "oblique"]
    assert len({s for _, _, s in plan}) == len(plan)
    R = oe.eye.R
    st0 = plan[0][1]
    assert fixations.incidence_deg(st0, R) < 0.01
    _steps_and_fields_on_patch(oe, plan, 4.0)
    # a 20° step moves the field about 4.3 mm, more than the patch's width and height: every step is halved to fit
    big = fixations.plan(oe, n_steps=3, step_deg=20.0, base=base)
    assert max(_steps_and_fields_on_patch(oe, big, 20.0)) < 20.0
    ob = plan[-1][1]
    assert 8.0 <= fixations.incidence_deg(ob, R) <= 12.0
    # the oblique field looks at the straight field's tissue
    e0, e1 = fixations._hit_eye(st0, R), fixations._hit_eye(ob, R)
    assert np.linalg.norm(e0 - e1) < 1.0
    # the same seed gives the same plan
    again = fixations.plan(oe, n_steps=3, base=base)
    assert [s.to_dict() for _, s, _ in again] == [s.to_dict() for _, s, _ in plan]


@pytest.fixture(scope="module")
def recorded(small):
    from synth.oneeye import Fixation, fixations, record
    oe, _, _, out = small
    base = L.State(seed=3, lamp_yaw_deg=30.0, light_yaw_deg=-30.0, sensor_px=(160, 64))
    plan = dict((n, (st, s)) for n, st, s in fixations.plan(oe, n_steps=1, base=base))
    metas = {}
    for name in ("straight", "oblique"):
        st, s = plan[name]
        metas[name] = record(oe, Fixation(state=st, seconds=0.04, session=s), str(out), f"burst_{name}", device="cpu", log=lambda *a: None)
    return oe, out, metas, plan


def test_recording_writes_the_recorders_format_and_the_truth(recorded):
    import tifffile
    oe, out, metas, _ = recorded
    for name, m in metas.items():
        b = out / f"burst_{name}"
        frames = sorted(b.glob("frame_*.tif"))
        assert len(frames) == m["frames"] == 4
        img = tifffile.imread(frames[0])
        assert img.shape == (64, 160) and img.dtype == np.uint16 and 0 < img.mean() < 4095
        man = json.load(open(b / "manifest.json"))
        assert man["acquisition_requested"]["width"] == 160
        for f in ("truth3d.npz", "crossings.json", "clean0.npy", "meta.json", "path.npz"):
            assert (out / f"burst_{name}_truth3d" / f).exists()
        assert m["device"] == "cpu" and m["light"]["vessels"] == "mc"


def test_legacy_truth_has_what_the_trackers_data_preparation_reads(recorded):
    import pickle
    _, out, metas, _ = recorded
    for name in metas:
        d = out / f"burst_{name}_truth"
        T = pickle.load(open(d / "truth.pkl", "rb"))
        cam = np.load(d / "camera.npz")
        od = np.load(d / "clean.npz")["od_clean"]
        assert od.shape == (T["H"], T["W"]) == (64, 160)
        for k in ("dx_px", "dy_px", "rotation_rad"):
            assert len(cam[k]) == T["NF"]
        assert metas[name]["legacy"]["resid_max_px"] < 2.0
        vis = 0
        for e in T["edges"]:
            for k in ("px", "od_own", "overlap_above", "overlap_below", "inside", "d_um", "depth", "u_rbc_mm_s"):
                assert len(e[k]) == len(e["s"]), k
            vis += int(e["visible"].sum())
        assert vis > 50
        # the truth's lines lie on the vessels of frame 0's noise-free image: darker there than across the field
        px = np.concatenate([e["px"][e["visible"] & (e["d_um"] > 15)] for e in T["edges"]])
        ix, iy = np.clip(np.round(px[:, 0]).astype(int), 0, T["W"] - 1), np.clip(np.round(px[:, 1]).astype(int), 0, T["H"] - 1)
        assert np.median(od[iy, ix]) > 3 * max(np.median(od), 1e-3)


def test_legacy_camera_interpolates_the_frames_it_does_not_fit(recorded, tmp_path):
    """Fitting every second frame: the fitted frames keep their fit, the others lie between their fitted neighbours
    in time (or take the nearest beyond the last one), never the identity's zeros of a frame that did not move."""
    from synth.oneeye import truth3d
    _, out, _, _ = recorded
    src = str(out / "burst_straight_truth3d")
    full, half = tmp_path / "full", tmp_path / "half"
    full.mkdir(); half.mkdir()
    truth3d.write_legacy(src, str(full))
    truth3d.write_legacy(src, str(half), every=2)
    a, b = np.load(full / "camera.npz"), np.load(half / "camera.npz")
    NF = len(a["dx_px"])
    assert NF >= 3 and a["measured"].all()
    assert list(b["measured"]) == [k % 2 == 0 for k in range(NF)]
    for key in ("dx_px", "dy_px", "rotation_rad"):
        x, y = a[key], b[key]
        assert np.isfinite(y).all()
        assert np.allclose(y[::2], x[::2])
        for k in range(1, NF, 2):
            lo, hi = (y[k - 1], y[k + 1]) if k + 1 < NF else (y[k - 1], y[k - 1])
            assert min(lo, hi) - 1e-12 <= y[k] <= max(lo, hi) + 1e-12, (key, k)
    assert np.isnan(b["resid_rms_px"][1::2]).all()
    assert (np.abs(a["dx_px"][1:]) + np.abs(a["dy_px"][1:]) > 0).any()


def test_oblique_field_sees_the_globe_from_one_side(recorded):
    oe, out, metas, plan = recorded
    z0 = np.load(out / "burst_straight_truth3d" / "truth3d.npz")
    z1 = np.load(out / "burst_oblique_truth3d" / "truth3d.npz")
    assert bool(z0["telecentric"]) and bool(z1["telecentric"])
    m0, m1 = metas["straight"]["rig"], metas["oblique"]["rig"]
    assert m0["incidence_deg"] < 0.01 and 8.0 <= m1["incidence_deg"] <= 12.0
    # straight on the nearest point is the field's centre; obliquely it lies beyond an edge of the field
    assert np.allclose(m0["nearest_point_px"], [80.0, 32.0], atol=0.5)
    # the plan moves the joystick left, right, up or down: the nearest point leaves the field along that axis
    jx, jy = m1["state"]["joystick_mm"]
    ax = 0 if abs(jx) > abs(jy) else 1
    n = m1["nearest_point_px"][ax]
    assert n < 0 or n > (160, 64)[ax]
    # the surface's axial distance changes across the oblique field (focus follows the true distance)
    from synth.oneeye.truth3d import Truth3D
    f = Truth3D(str(out / "burst_oblique_truth3d")).frame(0)
    sel = f["in_frame"] & (f["depth_um"] < 120)
    slope = np.polyfit(f["px"][sel, ax], f["Z"][sel], 1)[0] / L.State(sensor_px=(160, 64)).um_per_px
    assert abs(abs(slope) - math.tan(math.radians(m1["incidence_deg"]))) < 0.08
    # the same vessels are seen in both fields
    seen0 = set(np.unique(z0["patient_edge"]))
    seen1 = set(np.unique(z1["patient_edge"]))
    assert len(seen0 & seen1) >= 0.5 * min(len(seen0), len(seen1))


def test_old_light_law_stays_selectable(recorded):
    from synth.oneeye import Fixation, record
    oe, out, _, plan = recorded
    st, s = plan["straight"]
    m = record(oe, Fixation(state=st, seconds=0.02, session=s), str(out), "burst_v41", light=LM.Light(vessels="v41"), device="cpu",
               legacy=False, log=lambda *a: None)
    assert m["light"]["vessels"] == "v41" and m["frames"] == 2
    assert os.path.exists(out / "burst_v41" / "frame_000001.tif")
    # the same field, session and frame-0 pose as the straight burst: only the vessels' light law differs
    od = lambda c: -np.log(np.clip(c / float(np.median(c)), 1e-3, None))
    mc = np.load(out / "burst_straight_truth3d" / "clean0.npy")
    v41 = np.load(out / "burst_v41_truth3d" / "clean0.npy")
    assert mc.shape == v41.shape == (64, 160)
    assert od(mc).max() > 0.02 and od(v41).max() > 0.02
    assert np.abs(od(v41) - od(mc)).max() > 0.01
