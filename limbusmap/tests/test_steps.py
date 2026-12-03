"""`--keep-steps`: every step of a burst's processing is kept, said in steps.json, and drawn in the field's pixels;
recording the steps does not change the fit; fit/network.json carries the network for viewers; the command line runs
the bursts alone (no map) with their steps. A synthetic field through the real fit (steps_fixture.py): seconds."""
import os, sys, json, shutil
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steps_fixture as SF  # noqa: E402
from limbusmap import steps as ST, consol  # noqa: E402


@pytest.fixture(scope="module")
def out():
    d = os.path.join(ROOT, "_work", "test_steps", "limbusmap", "bursts", "x")
    shutil.rmtree(os.path.dirname(os.path.dirname(os.path.dirname(d))), ignore_errors=True)
    F, R, V = SF.burst_output(d, os.path.join(ROOT, "_work", "test_steps", "burst_x"))
    yield d, F, R, V
    shutil.rmtree(os.path.join(ROOT, "_work", "test_steps"), ignore_errors=True)


def test_every_step_is_kept_in_order(out):
    d, F, R, V = out
    man = json.load(open(os.path.join(d, "steps", "steps.json")))
    assert [e["id"] for e in man["steps"]] == ST.IDS
    assert man["canvas"] == [SF.H, SF.W] and man["background"] == "mean.jpg"
    missing = {e["id"]: e["missing"] for e in man["steps"] if e.get("missing")}
    assert not missing, missing
    for e in man["steps"]:
        assert e["title"] and e["explain"] and e["group"], e["id"]
        assert e["images"] or e["vectors"] or e.get("network"), e["id"]
        for im in e["images"]:
            p = os.path.join(d, "steps", im["file"]); assert os.path.getsize(p) > 0, p
        for v in e["vectors"]:
            layer = json.load(open(os.path.join(d, "steps", v["file"])))
            assert set(layer) == {"paths", "marks", "arrows"}, v["file"]
    E = {e["id"]: e for e in man["steps"]}
    assert E["evidence_combined"]["params"]["z_hi"] == consol.P["z_hi"]               # the key parameters come from the fit's own
    assert E["priced"]["params"]["edge_price"] == consol.P["edge_price"]
    assert E["timeline"]["space"] == "chart" and E["raw"]["space"] == "field"
    assert E["traced"]["stats"]["edges"] >= E["pruned"]["stats"]["edges left"] >= E["priced"]["stats"]["edges left"] > 0
    assert E["thin"]["stats"]["vessels"] == len(V)
    # every layer is in the pixels of the field
    for f in ("v_traced.json", "v_priced.json", "v_geometry.json", "v_thin.json"):
        layer = json.load(open(os.path.join(d, "steps", f)))
        P = np.concatenate([np.asarray(L, float).reshape(-1, 2) for p in layer["paths"] for L in p["lines"]])
        assert P[:, 0].min() >= -10 and P[:, 0].max() <= SF.W + 10 and P[:, 1].min() >= -10 and P[:, 1].max() <= SF.H + 10, f
    import cv2
    for f in ("raw.jpg", "stabilised.jpg", "mean_od.jpg", "evidence_od.jpg", "fp_final.png"):
        im = cv2.imread(os.path.join(d, "steps", f), cv2.IMREAD_UNCHANGED); assert im.shape[:2] == (SF.H, SF.W), f


def test_the_continuity_and_thin_steps_show_what_they_decided(out):
    d, F, R, V = out
    cont = json.load(open(os.path.join(d, "steps", "v_continuity.json")))
    assert any(m["label"] == "crossing" for m in cont["marks"]) or any(m["label"] == "junction" for m in cont["marks"]), cont["marks"]
    thin = json.load(open(os.path.join(d, "steps", "v_thin.json")))
    assert all(p["color"] for p in thin["paths"])


def test_recording_the_steps_leaves_the_fit_unchanged():
    od, vz, valid = SF.field()
    a = consol.fit(od, vz, valid)
    seen = []
    b = consol.fit(od, vz, valid, rec=lambda stage, **k: seen.append(stage))
    assert seen == ["evidence", "footprint", "skeleton", "pruned", "skeleton", "pruned", "extended", "merged", "priced", "geometry"] \
        or seen == ["evidence", "footprint", "skeleton", "pruned", "extended", "merged", "priced", "geometry"], seen
    assert len(a["export"]) == len(b["export"])
    for e, f in zip(a["export"], b["export"]):
        assert np.array_equal(e["xy"], f["xy"]) and np.array_equal(e["r"], f["r"])


def test_the_network_file_for_viewers(out):
    d, F, R, V = out
    net = json.load(open(os.path.join(d, "fit", "network.json")))
    assert net["canvas"] == [SF.H, SF.W] and net["fps"] == SF.FPS
    assert [v["id"] for v in net["vessels"]] == [v["id"] for v in V]
    assert {n["kind"] for n in net["nodes"]} <= {"junction", "t-contact", "crossing", "contact"}
    assert sum(v["reportable"] for v in net["vessels"]) == sum(v["reportable"] for v in V)


def test_a_burst_fitted_without_its_steps_says_so(tmp_path):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "field"))
    od, vz, valid = SF.field()
    np.savez_compressed(os.path.join(d, "field", "maps.npz"), mean_od=od, residual_var_z=vz, valid=valid, mean8=np.full(od.shape, 128, np.uint8))
    man = ST.write_manifest(d)
    assert len(man["steps"]) == len(ST.IDS) and all(e.get("missing") for e in man["steps"])


def test_a_fit_that_stopped_says_why_its_later_stages_are_missing(tmp_path):
    """a fit that raised still saves the stages it reached; the rest say why, not that the steps were not kept"""
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "field"))
    od, vz, valid = SF.field()
    np.savez_compressed(os.path.join(d, "field", "maps.npz"), mean_od=od, residual_var_z=vz, valid=valid, mean8=np.full(od.shape, 128, np.uint8))
    ST.Recorder(d).save("RuntimeError: the fit found no vessel")
    man = json.load(open(os.path.join(d, "steps", "steps.json")))
    fit_steps = [e for e in man["steps"] if e["id"] in ("skeleton", "thin", "speed")]
    assert len(fit_steps) == 3 and all("the fit found no vessel" in e["missing"] and e["missing"] != ST.MISSING_FIT for e in fit_steps)
    assert [e["id"] for e in man["steps"]] == ST.IDS


def test_a_fit_killed_at_its_cap_says_why_its_stages_are_missing(monkeypatch, tmp_path):
    """the fit's process stopped by the memory cap writes nothing itself: burst.py records the stop for the steps"""
    from limbusmap import burst as BU
    d = str(tmp_path / "b")
    os.makedirs(os.path.join(d, "field"))
    od, vz, valid = SF.field()
    np.savez_compressed(os.path.join(d, "field", "maps.npz"), mean_od=od, residual_var_z=vz, valid=valid, mean8=np.full(od.shape, 128, np.uint8))
    open(os.path.join(d, "scan.npz"), "wb").write(b"x")
    json.dump(dict(ok=True, span=[0, 10], span_s=1.0, fps=SF.FPS, tiles=[], chunks=[], sharp_share=1.0), open(os.path.join(d, "plan.json"), "w"))
    json.dump(dict(ok=True, valid_px=int(valid.sum())), open(os.path.join(d, "merge.json"), "w"))
    os.makedirs(os.path.join(d, "steps")); open(os.path.join(d, "steps", "pre.json"), "w").write("{}")
    monkeypatch.setattr(BU, "run", lambda step, *a, **k: "memory" if step == "fitfield" else None)
    r = BU.process(str(tmp_path / "burst_b"), d, keep=True, keep_steps=True)
    assert not r["ok"] and "5.5 GB" in r["why"]
    man = json.load(open(os.path.join(d, "steps", "steps.json")))
    fit_steps = [e for e in man["steps"] if e["id"] in ("skeleton", "thin", "speed")]
    assert all("5.5 GB" in e["missing"] and e["missing"] != ST.MISSING_FIT for e in fit_steps)


def test_the_command_line_runs_bursts_alone_with_their_steps(monkeypatch, tmp_path):
    """--no-map --keep-steps hands keep_steps to every burst and writes no map and no session.json; --redo first
    deletes the burst's earlier outputs"""
    from limbusmap import __main__ as M, burst as BU
    sess = tmp_path / "s"; (sess / "burst_a").mkdir(parents=True); (sess / "burst_a" / "frame_000000.tif").write_bytes(b"x")
    out = tmp_path / "o"; old = out / "bursts" / "a"; old.mkdir(parents=True); (old / "stale.txt").write_text("x"); (old / "video.json").write_text("{}")
    calls = []
    monkeypatch.setattr(BU, "process", lambda burst_dir, d, **kw: calls.append((burst_dir, d, kw, os.path.exists(os.path.join(d, "stale.txt")))) or dict(name="a", ok=True, vessels=3))
    assert M.main([str(sess), "-o", str(out), "--bursts", "a", "--no-map", "--keep-steps", "--redo"]) == 0
    assert len(calls) == 1 and calls[0][2]["keep_steps"] is True and calls[0][3] is False
    assert calls[0][2]["video"] is True                      # the playback it had is made again, not lost
    assert not (out / "session.json").exists() and not (out / "map").exists()
