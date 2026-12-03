"""Crossings against branchings on drawn vessel images: the consolidated fit and the junction/crossing stage on a
thin vessel passing over a wide one at several angles, and on branchings that must stay junctions.

Where a thin vessel crosses a wide one at an angle, the medial axis of the footprint has two branch points a little
apart on the wide vessel (each half of the thin vessel attaches at its own point), and the farther apart the shallower
the angle. Read node by node this is two bifurcations joined by a short stretch; the stage must read it as one place
where two vessels pass."""
import numpy as np
import pytest
import cv2

from limbusmap import fitfield  # noqa: F401  (patches the consolidated fit as the pipeline does)
from limbusmap import consol, resolve as RS


def segment_od(H, W, p0, p1, r, amp):
    """optical density of a straight cylinder of radius r (px) from p0 to p1 (x, y)"""
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); d = p1 - p0; L = float(np.linalg.norm(d)); d /= L
    t = np.clip((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1], 0, L)
    dist = np.hypot(xx - (p0[0] + t * d[0]), yy - (p0[1] + t * d[1]))
    return amp * np.sqrt(np.clip(1 - (dist / r) ** 2, 0, None))


def scene(segments, H=200, W=260, seed=0):
    """mean OD (vessels add their absorption, blurred, with noise), a motion map that is high on the vessels, the field"""
    rng = np.random.default_rng(seed); od = np.full((H, W), 0.05)
    for p0, p1, r, amp in segments: od = od + segment_od(H, W, p0, p1, r, amp)
    od = cv2.GaussianBlur(od.astype(np.float32), (0, 0), 1.2) + rng.normal(0, 0.01, (H, W)).astype(np.float32)
    vz = (np.where(od > 0.12, 6.0, 0.0) + rng.normal(0, 0.5, (H, W))).astype(np.float32)
    return od.astype(np.float32), vz, np.ones((H, W), bool)


WIDE = ((-10, 95), (270, 105), 9.0, 0.35)        # a wide vessel across the field, radius 9 px


def thin_across(angle_deg, r=2.5, amp=0.25, c=(130, 100), L=150):
    a = np.radians(angle_deg); d = np.array([np.cos(a), np.sin(a)]) * L
    return (tuple(np.asarray(c) - d), tuple(np.asarray(c) + d), r, amp)


def read(segments):
    od, vz, valid = scene(segments); F = consol.fit(od, vz, valid)
    deg = np.zeros(len(F["nodes"]), int)
    for e in F["export"]: deg[e["u"]] += 1; deg[e["vv"]] += 1
    R, S = RS.resolve(F, od, vz, valid)
    return dict(fit_nodes=sorted(deg[deg >= 3].tolist()), junctions=R["junctions"],
                crossings=[x for x in R["crossings"] if x["kind"] == "crossing"], log=R["log"])


@pytest.mark.parametrize("angle", [20, 25, 30, 45, 70])
def test_thin_vessel_over_wide_vessel_is_one_crossing(angle):
    out = read([WIDE, thin_across(angle)])
    assert len(out["crossings"]) == 1, out
    assert out["junctions"] == [], out


def test_split_crossing_is_what_the_fit_draws():
    # the case the stage has to repair: the fit itself draws two three-arm nodes for an oblique crossing
    assert read([WIDE, thin_across(25)])["fit_nodes"] == [3, 3]


def test_two_branches_on_one_side_stay_junctions():
    out = read([WIDE, ((120, 99), (90, 10), 2.5, 0.25), ((145, 100), (175, 10), 2.5, 0.25)])
    assert out["crossings"] == [], out
    assert len(out["junctions"]) == 2, out


def test_bifurcation_stays_a_junction():
    out = read([((-10, 100), (130, 100), 7.0, 0.35), ((130, 100), (270, 40), 5.0, 0.3), ((130, 100), (270, 160), 5.0, 0.3)])
    assert out["crossings"] == [], out
    assert [j["degree"] for j in out["junctions"]] == [3], out
