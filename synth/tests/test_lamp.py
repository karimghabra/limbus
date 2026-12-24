"""The slit lamp's true camera and its state (synth.lamp) against closed-form sphere geometry, and the state's
contract: a saved state gives the same view, bit for bit. numpy only, a few seconds."""
import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from synth import lamp as L

R = 12200.0
UM, W, H = 3.26, 1920, 632
rng = np.random.default_rng(0)


def straight_on(frame, yaw=0.0, pitch=0.0, focus_below_um=140.0, telecentric=True):
    """A camera at (yaw, pitch) and the eye turned so that the patch frame's centre faces it, patch +x along the
    image's right and +y along its down: G maps (e1, e2, c) to (r, d, -a)."""
    a, r, d = L.camera_axes(yaw, pitch)
    G = np.stack([r, d, -a], 1) @ np.stack([frame.e1, frame.e2, frame.c], 1).T
    C = -a * (R + 100_000.0)
    hit = L.ray_sphere(C[None], a[None], np.zeros(3), R)[0]
    Z_hit = float(a @ (hit - C))
    return L.Pose(G=G, h=np.zeros(3), C=C, a=a, r=r, d=d, Zf=Z_hit + focus_below_um, Z0=Z_hit, telecentric=telecentric)


@pytest.fixture(scope="module")
def frame():
    return L.PatchFrame.at(R, theta=0.9, clock_deg=90.0, centre_xy=(5000.0, 3000.0))


@pytest.fixture(scope="module")
def lowered(frame):
    """The microscope lowered 2.5 mm by the joystick, the eye turned so that the patch centre lies where the lowered
    axis meets the globe, patch +x along the image's right."""
    drop = 2500.0
    a, r, d = L.camera_axes(0.0, 0.0)
    C = -a * (R + 100_000.0) - (-drop) * d
    hit = L.ray_sphere(C[None], a[None], np.zeros(3), R)[0]
    n_hit = hit / R
    e2_lab = np.cross(r, n_hit)
    G = np.stack([r, e2_lab / np.linalg.norm(e2_lab), n_hit], 1) @ np.stack([frame.e1, frame.e2, frame.c], 1).T
    Z_hit = float(a @ (hit - C))
    return drop, L.Pose(G=G, h=np.zeros(3), C=C, a=a, r=r, d=d, Zf=Z_hit + 140.0, Z0=Z_hit, telecentric=True)


def test_straight_on_reproduces_the_straight_down_renderer(frame):
    """Straight on, the true camera projects tissue exactly as synth.camera.Renderer's straight-down view."""
    from synth.camera import Renderer
    pose = straight_on(frame)
    cam = L.Camera(UM, W, H)
    pts = np.c_[rng.uniform(-3500, 3500, 5000) + 5000, rng.uniform(-2500, 2500, 5000) + 3000, rng.uniform(0, 450, 5000)]
    px, Z, _ = cam.project_patch(pts, frame, pose)
    stub = SimpleNamespace(view=None, centre_um=np.array([5000.0, 3000.0]),
                           scene=SimpleNamespace(optics=SimpleNamespace(eye_radius_um=R, camera_tilt_deg=(0.0, 0.0))))
    X, Y, depth = Renderer._globe(stub, pts)
    assert np.abs(px - np.c_[X / UM + W / 2, Y / UM + H / 2]).max() < 1e-6
    assert np.abs((Z - pose.Z0) - depth).max() < 1e-6


def test_lowered_lamp_puts_the_nearest_point_beyond_the_top_edge(frame, lowered):
    drop, pose = lowered
    cam = L.Camera(UM, W, H)
    pc, _, _ = cam.project_patch(np.array([[5000.0, 3000.0, 0.0]]), frame, pose)
    assert np.hypot(*(pc[0] - (W / 2, H / 2))) < 1e-6                     # the patch centre at the field centre
    near = cam.pixels(np.array([[pose.r @ -pose.C, pose.d @ -pose.C, pose.a @ -pose.C]]), pose)[0]
    assert abs(near[1] - (H / 2 - drop / UM)) < 1e-6 and near[1] < 0       # row -450.87: above the top edge (row 0)
    _, _, ci, _ = (lambda s: (s["S"], s["Z"], s["cos_i"], s["hit"]))(cam.surface_at_pixels(np.array([[W / 2, H / 2]]), pose, R))
    assert abs(math.degrees(math.acos(ci[0])) - math.degrees(math.asin(drop / R))) < 1e-6


def test_lowered_lamp_ray_cast_and_round_trip(frame, lowered):
    """The ray-cast surface's axial distance against the sphere's closed form; nearest at the top, deeper downwards;
    pixel -> tissue -> pixel exact."""
    _, pose = lowered
    cam = L.Camera(UM, W, H)
    yy, xx = np.mgrid[0:H:8, 0:W:8].astype(float)
    pix = np.c_[xx.ravel(), yy.ravel()]
    sf = cam.surface_at_pixels(pix, pose, R, frame)
    X, Y = (pix[:, 0] - W / 2) * UM, (pix[:, 1] - H / 2) * UM
    rho = np.hypot(X - (pose.r @ -pose.C), Y - (pose.d @ -pose.C))
    Z_closed = float(pose.a @ -pose.C) - np.sqrt(R * R - rho * rho)
    assert np.abs(sf["Z"] - Z_closed).max() < 1e-5
    grid = sf["Z"].reshape(yy.shape)
    assert np.all(np.diff(grid[:, grid.shape[1] // 2]) > 0)
    back, _, _ = cam.project_patch(np.c_[sf["xy"], np.zeros(len(pix))], frame, pose)
    assert np.abs(back - pix).max() < 1e-6


def test_oblique_foreshortening(frame, lowered):
    """Along the tilt a short surface step shrinks by cos of the incidence at its middle; across it not at all."""
    drop, pose = lowered
    cam = L.Camera(UM, W, H)
    step = 50.0
    q0, qy, qx = (cam.project_patch(np.array([p]), frame, pose)[0] for p in
                  ([5000.0, 3000.0, 0.0], [5000.0, 3000.0 + step, 0.0], [5000.0 + step, 3000.0, 0.0]))
    fy = float(np.hypot(*(qy - q0)[0]) * UM / step)
    fx = float(np.hypot(*(qx - q0)[0]) * UM / step)
    assert abs(fy - math.cos(math.asin(drop / R) + step / (2 * R))) < 2e-6
    assert abs(fx - 1) < 1e-4


@pytest.mark.parametrize("z", [0.0, 150.0, 300.0])
def test_parallax_of_an_eye_rotation(frame, z):
    """An eye turned by 0.5 degrees moves the point under the axis by (R - z) sin 0.5: deeper tissue moves less."""
    pose = straight_on(frame)
    alpha = math.radians(0.5)
    turned = pose.turned(L.rot_axis([0, 1, 0], alpha) @ pose.G)
    cam = L.Camera(UM, W, H)
    q_a, _, _ = cam.project_patch(np.array([[5000.0, 3000.0, z]]), frame, pose)
    q_b, _, _ = cam.project_patch(np.array([[5000.0, 3000.0, z]]), frame, turned)
    assert abs(float(np.hypot(*(q_b - q_a)[0]) * UM) - (R - z) * math.sin(alpha)) < 1e-6


def test_perspective_scales_by_axial_distance(frame):
    pose = straight_on(frame)
    persp = dataclasses.replace(pose, telecentric=False)
    cam = L.Camera(UM, W, H)
    end = np.array([[5000.0 + 3130.0, 3000.0, 0.0], [5000.0 + 3130.0, 3000.0, 300.0]])
    qt, Zt, _ = cam.project_patch(end, frame, pose)
    qp, _, _ = cam.project_patch(end, frame, persp)
    assert np.allclose((qp[:, 0] - W / 2) * UM, (qt[:, 0] - W / 2) * UM * pose.Z0 / Zt, atol=1e-6)
    assert qp[1, 0] < qt[1, 0] < W                                        # deeper: nearer the centre


def test_listing_gaze_brings_the_temporal_conjunctiva_under_a_primary_camera():
    st = L.State(gaze_deg=(-35.0, 0.0))
    p = L.pose(st, R)
    hit = L.axis_hit(p, R)
    p_eye = p.G.T @ (hit - p.h)
    assert abs(math.degrees(math.acos(p_eye[2] / R)) - 35.0) < 1e-9


def test_patch_frame_is_the_globes_own_map():
    """PatchFrame.of_view is synth.eye.Globe's azimuthal equidistant map about a surface point, both ways."""
    from synth.eye import EyeAnatomy, Globe
    g = Globe(EyeAnatomy())
    pf = L.PatchFrame.of_view(g, 3000.0, 80.0, roll_deg=12.0)
    local = np.c_[rng.uniform(-2000, 2000, 50), rng.uniform(-2000, 2000, 50), rng.uniform(0, 500, 50)]
    c, e1, e2 = g.frame(3000.0, 80.0)
    r = math.radians(12.0)
    rolled = (c, math.cos(r) * e1 + math.sin(r) * e2, -math.sin(r) * e1 + math.cos(r) * e2)
    assert np.abs(pf.to_eye(local) - g.from_local(local, rolled)).max() < 1e-6
    assert np.abs(pf.to_patch(pf.to_eye(local)) - local).max() < 1e-6


# ------------------------------------------------------------------------------------------------ the state

RS = 12305.709478928478


def test_state_round_trip_and_same_view(tmp_path):
    """save -> load gives the same state, the same solution and the same preview, bit for bit; an unknown field or
    another schema is refused."""
    st = L.autofocus(L.State(gaze_deg=(-35.0, -4.0), lamp_yaw_deg=30.0, light_yaw_deg=-30.0, joystick_mm=(0.0, -2.0)), 150.0, RS)
    f = tmp_path / "s.json"
    st.save(f)
    st2 = L.State.load(f)
    assert st2 == st
    a, b = L.solve(st, RS, lids=(4.1, -5.9)), L.solve(st2, RS, lids=(4.1, -5.9))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    scene = _scene()
    assert np.array_equal(L.preview(st, scene), L.preview(st2, scene))
    with pytest.raises(ValueError):
        L.State.from_dict(dict(st.to_dict(), wobble=1))
    with pytest.raises(ValueError):
        L.State.from_dict(dict(st.to_dict(), schema="limbus-slitlamp-state/0"))
    with pytest.raises(ValueError):
        L.State.from_dict(dict(st.to_dict(), schema="limbus-slitlamp-state/1", beam_width_mm=8.0, diffuser=True))


def _scene():
    """A few straight vessels on the temporal globe, for previews."""
    pts, off = [], [0]
    for k in range(12):
        clock = 85.0 + k
        th = np.linspace(0.6, 0.9, 40)
        psi = math.radians(clock)
        p = (RS - 80.0) * np.c_[np.sin(th) * math.sin(psi), np.sin(th) * math.cos(psi), np.cos(th)]
        pts.append(p)
        off.append(off[-1] + len(p))
    return L.Scene(np.vstack(pts), off, np.full(12, 20.0), np.full(12, 80.0), RS,
                   dict(fissure_half_width_mm=12.8, upper_lid_mm=4.1, lower_lid_mm=-5.9, radius_um=RS))


def test_straight_on_state_puts_the_axis_and_the_nearest_point_at_the_centre_in_focus():
    s0 = L.autofocus(L.State(), 0.0, RS)
    o = L.solve(s0, RS)
    assert np.allclose(o["axis_hit"]["px"], [960, 316], atol=1e-6)
    assert np.allclose(o["nearest_point"]["px"], [960, 316], atol=1e-6)
    assert abs(o["nearest_point"]["in_front_of_focal_plane_um"]) < 1e-6


def test_joystick_moves_the_view_off_the_nearest_point_without_refocusing():
    """2.5 mm down: the nearest point at row 316 - 2500 / 3.26 (beyond the top edge), the incidence asin(2.5 / R),
    and the focal plane in front of the tissue by exactly the sphere's sag."""
    s1 = dataclasses.replace(L.autofocus(L.State(), 0.0, RS), joystick_mm=(0.0, -2.5))
    o = L.solve(s1, RS)
    assert abs(o["nearest_point"]["px"][1] - (316 - 2500 / 3.26)) < 1e-6 and not o["nearest_point"]["in_field"]
    assert abs(o["axis_hit"]["incidence_deg"] - math.degrees(math.asin(2500 / RS))) < 1e-4
    sag = RS - math.sqrt(RS * RS - 2500 ** 2)
    assert abs(o["axis_hit"]["focal_plane_behind_surface_axial_um"] + sag) < 1e-3
    D = np.array(o["maps"]["surface_defocus_um"], float)
    assert np.nanmin(D[0]) < np.nanmin(D[-1])                          # the top row nearer the camera than the bottom


def test_autofocus_puts_the_focal_plane_below_the_surface_on_the_axis():
    st = L.autofocus(L.State(gaze_deg=(-35.0, 0.0), lamp_yaw_deg=30.0, lamp_pitch_deg=5.0), 150.0, RS)
    p = L.pose(st, RS)
    hit = L.axis_hit(p, RS)
    cos_i = float(-p.a @ (hit / RS))
    assert abs((p.Zf - float(p.a @ (hit - p.C))) * cos_i - 150.0) < 1e-3
    a, r, d = L.camera_axes(30.0, 5.0)
    assert np.allclose(p.a, a) and np.allclose(p.r, r) and np.allclose(p.d, d)


def test_magnification_sets_the_scale():
    assert abs(L.State(magnification=16).um_per_px - 3.26) < 1e-9
    assert abs(L.State(magnification=25).um_per_px - 2.0864) < 1e-9


def test_field_view_renders_rows_up_and_matches_the_ray_cast():
    """FieldView (what synth.camera.Renderer draws through) projects a surface point to the synth pixel whose ray
    meets the globe there: synth's rows run up, the camera's down."""
    from synth.eye import EyeAnatomy, Globe
    g = Globe(EyeAnatomy(radius_um=RS))
    st = L.autofocus(L.State(gaze_deg=(-35.0, -9.4), lamp_yaw_deg=30.0, joystick_mm=(0.0, -2.0), sensor_px=(640, 320)), 150.0, RS)
    p = L.pose(st, RS)
    hit = L.axis_hit(p, RS)
    s, clock, _ = g.surface_coordinates((p.G.T @ (hit - p.h))[None])
    view = L.FieldView(L.camera(st), p, L.PatchFrame.of_view(g, float(s[0]), float(clock[0])), RS)
    assert 9.0 < view.incidence_deg < 10.0
    assert abs(view.focus_um - 150.0 / view.cos_i) < 1e-3                 # autofocus keeps the travel to 1 nm
    col, row = np.array([100.0, 320.0, 600.0]), np.array([30.0, 160.0, 300.0])
    _, _, eye_pts, _ = view.surface(col, row)
    X, Y, depth = view.project(view.patch.to_patch(eye_pts))
    um = st.um_per_px
    assert np.allclose(X / um + 320, col, atol=1e-6) and np.allclose(Y / um + 160, row, atol=1e-6)
    # the top of the field (high synth rows: the camera's first rows) is the nearer: the camera was lowered
    assert depth[2] < depth[0]


def test_eye_view_for_the_3d_page():
    """The page's camera: the axis hit and the field's outline on the globe, the image's up across the axis."""
    st = L.autofocus(L.State(gaze_deg=(-35.0, 0.0), joystick_mm=(0.0, -2.0)), 150.0, RS)
    v = L.eye_view(st, RS)
    out = np.asarray(v["outline"])
    assert len(out) == 96 and np.allclose(np.linalg.norm(out, axis=1), RS * 1e-3, atol=1e-9)
    assert abs(np.linalg.norm(v["target"]) - RS * 1e-3) < 1e-9
    assert abs(np.dot(v["axis"], v["up"])) < 1e-12
    # the nearest point lies 2 mm along the image's up from the axis's foot: beyond the field's top
    off = np.asarray(v["nearest"]) - np.asarray(v["target"])
    assert np.dot(off, v["up"]) > 1.9
