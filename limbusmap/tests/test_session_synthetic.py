"""Two overlapping bursts of the synthetic eye (fixations 1 and 2 of the hyperspline twin's virtual exam: 1920 x 632
strips at 59 fps, 2 s each, 40 % overlap along the long side) through the whole chain, `python -m limbusmap`, and
the map against the eye's truth.

Tolerances (the virtual exam's eight-fixation map scored 6.4 um registration error, recall 0.61 and precision 0.94
with the same rules; one fixation alone 0.59-0.70 recall):
    one island holding both bursts; registration error against the true poses <= 15 um rms;
    merged network: recall >= 0.50, precision >= 0.85 against the true vessels of 10 um and wider;
    vessels joined across the seam; speeds reported; every output written.

The run takes about 10 min the first time (6 threads); its outputs are kept in LIMBUSMAP_TEST_OUT (default
_work/test_session_synthetic in the repository) and reused. The bursts are the virtual exam's truth folder
(exam_G9_s5: burst_exam_NN with their _truth folders), found through LIMBUSMAP_TWIN_EXAM or linked at
_work/twin_exam_G9_s5; the test is skipped where they are not on disk."""
import os, sys, json, csv
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EXAM = os.environ.get("LIMBUSMAP_TWIN_EXAM", os.path.join(ROOT, "_work", "twin_exam_G9_s5"))
NAMES = ["exam_01", "exam_02"]
OUT = os.environ.get("LIMBUSMAP_TEST_OUT", os.path.join(ROOT, "_work", "test_session_synthetic"))

pytestmark = pytest.mark.skipif(not all(os.path.isdir(os.path.join(EXAM, "burst_" + n)) for n in NAMES), reason="synthetic exam bursts not on disk")


@pytest.fixture(scope="module")
def session():
    sess = os.path.join(OUT, "session"); os.makedirs(sess, exist_ok=True)
    for n in NAMES:
        link = os.path.join(sess, "burst_" + n)
        if not os.path.exists(link): os.symlink(os.path.join(EXAM, "burst_" + n), link)
    out = os.path.join(OUT, "out")
    if not os.path.exists(os.path.join(out, "session.json")):
        from limbusmap.__main__ import main
        assert main([sess, "-o", out]) == 0
    return sess, out


def test_outputs(session):
    _, out = session; rec = json.load(open(os.path.join(out, "session.json")))
    assert [b["ok"] for b in rec["bursts"]] == [True, True], rec["bursts"]
    assert len(rec["islands"]) == 1 and sorted(rec["islands"][0]["bursts"]) == NAMES
    d = rec["islands"][0]["dir"]
    for f in ("map.png", "map.html", "map_mosaic.jpg", "map_network.jpg", "coverage.png", "dashboard.png", "vessels.csv", "stretches.csv", "columns.json", "network.json"):
        assert os.path.getsize(os.path.join(d, f)) > 0, f
    rows = list(csv.DictReader(open(os.path.join(d, "vessels.csv"))))
    assert len(rows) > 100
    assert sum(r["speed_um_s"] != "" for r in rows) >= 20                         # speeds reported
    assert sum(r["direction_deg"] != "" for r in rows) >= 20
    assert sum(r["across_seam"] == "true" for r in rows) >= 5                     # vessels joined across the seam
    assert {r["d_class"] for r in rows} <= {"measured", "provisional", "unresolved", "unknown"}
    for b in rec["bursts"]: assert b["t_s"] > 0 and b["steps_s"]                 # runtimes recorded
    g = json.load(open(os.path.join(d, "geometry.json")))                         # centrelines for click-to-select viewers
    assert set(g["vessels"]) == {r["vessel"] for r in rows} and sorted(g["bursts"]) == NAMES
    h, w = g["shape"]; P = np.vstack([np.asarray(p) for p in g["vessels"].values()])
    assert P[:, 0].min() >= -2 and P[:, 0].max() <= w + 2 and P[:, 1].min() >= -2 and P[:, 1].max() <= h + 2


def test_quick_result(session):
    sess, out = session
    from limbusmap.__main__ import main
    assert main([sess, "-o", out, "--quick", NAMES[1]]) == 0
    q = json.load(open(os.path.join(out, "quick", "quick.json")))
    assert q["ok"] and q["newest"] == NAMES[1] and q["status"] == "placed" and q["overlaps"] == [NAMES[0]], q


def test_map_against_truth(session):
    from limbusmap import register as RG, sessionmap as SM
    import twin_truth as TT
    _, out = session
    F = [TT.add_truth(RG.field_from_burst(os.path.join(out, "bursts", n), n), os.path.join(EXAM, "burst_" + n)) for n in NAMES]
    R = RG.register(F, log=lambda *a: None)
    B = SM.build(F, R["poses"], log=lambda *a: None)
    s = TT.map_score(F, R["poses"], B["Mg"], TT.global_truth([os.path.join(EXAM, "burst_" + n) for n in NAMES]))
    print(s)
    assert s["registration_rms_um"] <= 15.0, s
    assert s["recall"] >= 0.50, s
    assert s["precision"] >= 0.85, s
