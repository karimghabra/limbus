"""Joint registration on fields cut from one image with known offsets: the overlapping fields are placed within a
pixel or two of the truth, a field that overlaps nothing is its own island, and the map outputs are written."""
import os, sys, math
import numpy as np, cv2
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from limbusmap import register as RG, sessionmap as SM
from limbusmap import mosaic as M
from limbusmap.mosaic import UM


def tissue(h=1100, w=2600, seed=3):
    """an image with vessel-like structure: random smooth dark curves of several widths on a textured background"""
    rng = np.random.default_rng(seed); img = np.full((h, w), 0.0, np.float32)
    for _ in range(140):
        n = 40; p = np.cumsum(rng.normal(0, 1, (n, 2)), 0) * rng.uniform(4, 14) + rng.uniform([0, 0], [w, h])
        p = cv2.GaussianBlur(p.reshape(-1, 1, 2).astype(np.float32), (1, 9), 3).reshape(-1, 2)
        cv2.polylines(img, [np.round(p * 4).astype(np.int32).reshape(-1, 1, 2)], False, float(rng.uniform(0.05, 0.3)), int(rng.choice([1, 2, 3, 5, 8])), cv2.LINE_AA, 2)
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + cv2.GaussianBlur(rng.normal(0, 0.02, (h, w)).astype(np.float32), (0, 0), 6)
    return img


def field(img, x0, y0, w, h, name):
    od = img[y0:y0 + h, x0:x0 + w].copy(); valid = np.ones((h, w), bool); valid[:6] = valid[-6:] = False; valid[:, :6] = valid[:, -6:] = False
    m8 = np.clip(200 - od * 400, 0, 255).astype(np.uint8)
    F = dict(name=name, kind="quick", dir="", od=od, valid=valid, mean8=m8, shape=(h, w), origin=(0, 0), axis=np.array([w / 2, h / 2], float), raw_size=(w, h), fit={}, merge={})
    return RG.prepare(F)


def test_joint_registration_and_islands(tmp_path):
    img = tissue(); w, h = 900, 420
    offs = {"a": (100, 80), "b": (520, 140), "c": (300, 300), "far": (1650, 600)}       # a-b 46 %, a-c 37 %, b-c 47 % overlap; far overlaps nothing
    big = np.zeros((1100, 2600), np.float32); big[:, :] = img
    big[:, 1450:] = tissue(seed=11)[:, 1450:]                                          # the far field shows other tissue
    rot = {"b": 2.0, "c": -2.5}                                                        # torsion: b and c are seen rotated about their own centre

    def seen(n, x, y):
        if n not in rot: return big
        return cv2.warpAffine(big, cv2.getRotationMatrix2D((x + w / 2, y + h / 2), rot[n], 1.0), big.shape[::-1], flags=cv2.INTER_CUBIC)
    fields = [field(seen(n, x, y), x, y, w, h, n) for n, (x, y) in offs.items()]
    R = RG.register(fields, log=lambda *a: None)
    isl = {tuple(sorted(i["fields"])) for i in R["islands"]}
    assert ("a", "b", "c") in isl and ("far",) in isl, isl
    # relative positions of the axis points against the truth (the map is flat here: globe curvature over 2 mm is under 1 um)
    P = R["poses"]
    for n in ("b", "c"):                                                               # in field a's own frame
        est = M.rot(P["a"][2]) @ (P[n][:2] - P["a"][:2]) / UM; true = np.subtract(offs[n], offs["a"])
        assert np.linalg.norm(est - true) < 1.5, (n, est, true)
        assert abs(math.degrees(P[n][2] - P["a"][2]) + rot[n]) < 0.2, (n, P[n], P["a"])      # an image turned by +t (cv2, counter-clockwise on screen) has pose angle -t
    # the coverage and mosaic of the island
    fl = [F for F in fields if F["name"] in ("a", "b", "c")]; poses = {F["name"]: P[F["name"]] for F in fl}
    from limbusmap.session import _extent
    origin, shape = _extent(fl, poses)
    cov, info = SM.coverage_image(fl, poses, origin, shape, RG.RE_UM, newest="c")
    true_area = len(np.unique(np.concatenate([(np.arange(y + 6, y + h - 6)[:, None] * 10000 + np.arange(x + 6, x + w - 6)[None]).ravel() for x, y in (offs[k] for k in "abc")]))) * (UM / 1000) ** 2
    assert abs(info["area_mm2"] - true_area) / true_area < 0.05, (info, true_area)
    img_m, cover = SM.mosaic(fl, poses, origin, shape)
    assert cover.max() == 3 and np.isfinite(img_m).mean() > 0.5


@pytest.mark.parametrize("neighbour_vessels", [None, []], ids=["no_fit", "fit_kept_no_vessel"])
def test_field_without_fit_does_not_take_vessels_from_its_neighbour(neighbour_vessels):
    """A burst whose fit failed (or a quick field), or whose fit kept no vessel, has no vessels: in its overlap with a fitted burst the fitted
    burst's vessels stay whole, and the map's area is the fitted burst's area only. Oracle: the one vessel is drawn
    560 px long inside the fitted field and nothing else fits it, so the merged network holds all 560 px; a burst
    without a fit owning the deeper half of the overlap would cut it to about 410 px."""
    from limbusmap import mapmerge as MM
    img = tissue(); w, h = 600, 400
    offs = {"fitted": (100, 100), "no_fit": (400, 100)}
    fields = [field(img, x, y, w, h, n) for n, (x, y) in offs.items()]
    if neighbour_vessels is not None: fields[1]["V"] = neighbour_vessels
    xs = np.arange(20.0, 581.0); fields[0]["V"] = [dict(id=0, path=np.column_stack([xs, np.full(len(xs), 200.0)]), r=np.full(len(xs), 3.0), d_um=20.0)]
    poses = {n: np.array([(x + w / 2) * UM, (y + h / 2) * UM, 0.0]) for n, (x, y) in offs.items()}
    Mg = MM.merge(fields, poses, M.RE_UM, log=lambda *a: None)
    assert len(Mg["vessels"]) == 1 and Mg["vessels"][0]["length_px"] > 555, [v["length_px"] for v in Mg["vessels"]]
    fitted_area = fields[0]["valid"].sum() * (UM / 1000) ** 2
    assert abs(Mg["info"]["area_mm2"] - fitted_area) / fitted_area < 0.02, (Mg["info"]["area_mm2"], fitted_area)
    assert Mg["cover"].max() == 2


def test_stabilised_fields_with_gaps_and_trunks_are_joined():
    """Two full fields as the stabilisation leaves them: gaps inside the valid area (patches that could not be placed)
    and fitted vessels of 30 um and more over about half the field. Cut from one image 500 px apart along the long
    side (a 300 px, 37 % overlap), so the pair overlaps and B's axis point lies (500, 0) px from A's. Gaps near the
    blocks and a field full of trunks used to leave one or two blocks to match, against a share counted on every grid
    point, so the pair was taken for two islands."""
    img = tissue(); w, h = 800, 480
    offs = {"a": (300, 200), "b": (800, 200)}
    fields = []
    for n, (x, y) in offs.items():
        F = field(img, x, y, w, h, n); v = F["valid"].copy()
        for cx, cy in ((580, 200), (690, 260), (300, 240)) if n == "a" else ((60, 180), (170, 300), (500, 240)):      # gaps of 1300 px (a stabilised synthetic burst: 160-4200 px)
            cv2.circle(v, (cx, cy), 20, 0, -1)
        F["valid"] = v; F["od"] = np.where(v, F["od"], 0).astype(np.float32)
        F["V"] = [dict(id=i, path=np.column_stack([np.arange(0.0, w), np.full(w, float(yy))]), r=np.full(w, 6.0), d_um=40.0) for i, yy in enumerate(range(10, h, 40))]
        fields.append(RG.prepare(F))
    assert all(F["thin_ok"][F["valid"]].mean() < 0.6 for F in fields)                  # most of each field lies on a wide vessel
    R = RG.register(fields, log=lambda *a: None)
    assert [sorted(i["fields"]) for i in R["islands"]] == [["a", "b"]], R["pairs"]
    P = R["poses"]; est = M.rot(P["a"][2]) @ (P["b"][:2] - P["a"][:2]) / UM
    assert np.linalg.norm(est - np.subtract(offs["b"], offs["a"])) < 1.5, est


def test_small_fields_with_few_blocks_in_their_overlap_are_joined():
    """Two small fields (560 x 360 px) cut from one image 360 px apart: a 200 px, 36 % overlap that holds only five
    textured blocks at the pair check's grid. All five match at one shift, and B's axis point lies (360, 0) px from
    A's. A fixed count of eight agreeing blocks took the pair for two islands however well its blocks agreed."""
    img = tissue(); w, h = 560, 360
    offs = {"a": (300, 200), "b": (660, 200)}
    fields = [field(img, x, y, w, h, n) for n, (x, y) in offs.items()]
    R = RG.register(fields, log=lambda *a: None)
    assert [sorted(i["fields"]) for i in R["islands"]] == [["a", "b"]], R["pairs"]
    assert R["islands"][0]["ties"] > 0                                                 # the poses are solved on blocks, not left at the coarse placement
    P = R["poses"]; est = M.rot(P["a"][2]) @ (P["b"][:2] - P["a"][:2]) / UM
    assert np.linalg.norm(est - np.subtract(offs["b"], offs["a"])) < 1.5, est
