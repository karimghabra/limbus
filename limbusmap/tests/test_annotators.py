"""The vessel annotators (annotators.py): the non-learning pipeline by default, two learned ones beside it. Which
can run and why not (torch, weights), where each one's results go, the steps and network file of a learned one in
the same structure as the non-learning one's, the command line's choice, and (where torch and the weights are
present) the learned step itself on a small synthetic field. Seconds, the learned step included."""
import os, sys, json, shutil, subprocess
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steps_fixture as SF  # noqa: E402
from limbusmap import annotators as AN, steps as ST  # noqa: E402


@pytest.fixture(scope="module")
def out():
    """a burst processed with its steps, and a learned annotator's results beside it (made without torch)"""
    root = os.path.join(ROOT, "_work", "test_annotators")
    shutil.rmtree(root, ignore_errors=True)
    d = os.path.join(root, "limbusmap", "bursts", "x")
    F, R, V = SF.burst_output(d, os.path.join(root, "burst_x"))
    RL, VL = SF.learned_output(d, F, R, V, "learned-lifelike")
    yield d, F, R, V, VL
    shutil.rmtree(root, ignore_errors=True)


def test_the_non_learning_pipeline_is_the_default_and_always_runs():
    assert AN.DEFAULT == "analytic" and AN.ORDER[0] == AN.DEFAULT
    assert AN.expand(None) == ["analytic"] and AN.expand([]) == ["analytic"]
    assert AN.expand(["learned-lifelike"]) == ["analytic", "learned-lifelike"]
    assert AN.expand(["all"]) == AN.ORDER
    with pytest.raises(ValueError):
        AN.expand(["learned-unknown"])
    assert AN.missing("analytic") == [] and AN.available("analytic")


def test_a_learned_annotator_says_what_it_lacks(monkeypatch, tmp_path):
    """the weights come from a configurable folder (LIMBUS_MODELS, else models/ of the repository); each missing
    file, and a missing torch, is named"""
    monkeypatch.setenv("LIMBUS_MODELS", str(tmp_path))
    assert AN.models_dir() == str(tmp_path)
    monkeypatch.setattr(AN, "torch_available", lambda: False)
    why = AN.missing("learned-initial")
    assert any("torch is not installed" in w for w in why)
    for f in AN.MODES["learned-initial"]["models"].values():
        assert any(f in w and str(tmp_path) in w for w in why), (f, why)
    monkeypatch.setattr(AN, "torch_available", lambda: True)
    for f in AN.MODES["learned-initial"]["models"].values():
        (tmp_path / f).write_bytes(b"x")
    assert AN.missing("learned-initial") == [] and AN.available("learned-initial")
    assert not AN.available("learned-lifelike")
    other = tmp_path / "other"; other.mkdir()
    assert len(AN.missing("learned-initial", str(other))) == 3       # an explicit folder wins over LIMBUS_MODELS
    monkeypatch.delenv("LIMBUS_MODELS")
    assert AN.models_dir() == os.path.join(ROOT, "models")


def test_each_annotator_writes_the_same_structure_side_by_side(out):
    """the non-learning results stay where they were; a learned annotator's go into annotators/<name>/ with the same
    files, its steps into steps-<name>.json sharing the preprocessing, and its extras (learned diameter, provisional
    heat-map junctions) as extra, labelled fields"""
    d, F, R, V, VL = out
    assert AN.out_dir(d, "analytic") == d and AN.out_dir(d, "learned-lifelike") == os.path.join(d, "annotators", "learned-lifelike")
    od = AN.out_dir(d, "learned-lifelike")
    for f in ("fit.json", "fit/network.json", "fit/resolved.pkl", "fit/vessels.pkl", "stats/vessels.csv"):
        assert os.path.exists(os.path.join(od, f)), f
    assert AN.done(d, "learned-lifelike") and not AN.done(d, "learned-initial")

    man = json.load(open(os.path.join(d, "steps", "steps.json")))
    assert [e["id"] for e in man["steps"]] == ST.IDS and man.get("annotator") in (None, "analytic")
    ml = json.load(open(os.path.join(d, "steps", ST.manifest_name("learned-lifelike"))))
    assert ml["annotator"] == "learned-lifelike"
    assert [e["id"] for e in ml["steps"]] == ST.SHARED + ST.LEARNED_IDS + ["speed"]
    for e in ml["steps"]:
        for item in e["images"] + e["vectors"]:
            assert os.path.exists(os.path.join(d, "steps", item["file"])), (e["id"], item["file"])
    assert ST.learned_parts(d) == ["learned-lifelike"]
    # rewriting the non-learning manifest (a refit) keeps the learned one
    ST.write_manifest(d)
    assert os.path.exists(os.path.join(d, "steps", ST.manifest_name("learned-lifelike")))

    a = json.load(open(os.path.join(d, "fit", "network.json")))
    b = json.load(open(os.path.join(od, "fit", "network.json")))
    assert a["annotator"] == "analytic" and b["annotator"] == "learned-lifelike"
    assert set(a) <= set(b) and set(b) - set(a) == {"provisional"}
    assert set(a["vessels"][0]) <= set(b["vessels"][0]) and set(b["vessels"][0]) - set(a["vessels"][0]) == {"d_learned_um"}
    assert "provisional" not in a and "d_learned_um" not in a["vessels"][0]
    pv = b["provisional"]
    assert pv["junctions"] == [dict(x=100.0, y=80.0, heat=0.8)] and len(pv["confirmed"]) == len(R["junctions"])
    under = [v for v in b["vessels"] if v["d_um"] is not None and v["d_um"] < AN.LEARNED_D_MAX_UM]
    assert under and all(v["d_learned_um"] is not None for v in under)
    assert all(v["d_learned_um"] is None for v in b["vessels"] if v not in under)


def test_the_statistics_of_a_learned_annotator_read_the_shared_field(out, tmp_path):
    """vstats --field: a learned annotator's folder holds its network only; the field (maps.npz) is the burst's"""
    d, F, R, V, VL = out
    od = AN.out_dir(d, "learned-lifelike")
    r = subprocess.run([sys.executable, "-m", "limbusmap.vstats", od, "--out", str(tmp_path / "st"), "--name", "x", "--field", d],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    import csv
    rows = list(csv.DictReader(open(tmp_path / "st" / "vessels.csv")))
    assert rows and {"d_learned_um", "d_learned_raw_um", "d_learned_col_um"} <= set(rows[0])
    assert any(r_["d_learned_um"] not in ("", "nan") for r_ in rows)


def test_the_command_line_chooses_the_annotators(monkeypatch, tmp_path, capsys):
    from limbusmap import __main__ as M, burst as BU
    sess = tmp_path / "s"; (sess / "burst_a").mkdir(parents=True); (sess / "burst_a" / "frame_000000.tif").write_bytes(b"x")
    calls = []
    monkeypatch.setattr(BU, "process", lambda burst_dir, d, **kw: calls.append(kw) or dict(name="a", ok=True, vessels=3))
    assert M.main([str(sess), "-o", str(tmp_path / "o"), "--no-map"]) == 0
    assert calls[-1].get("annotators") in (None, [], ["analytic"])
    monkeypatch.setattr(AN, "torch_available", lambda: False)
    assert M.main([str(sess), "-o", str(tmp_path / "o"), "--no-map", "--annotator", "all", "--models", str(tmp_path), "--device", "cpu"]) == 0
    assert AN.expand(calls[-1]["annotators"]) == AN.ORDER and calls[-1]["models"] == str(tmp_path) and calls[-1]["device"] == "cpu"
    assert "cannot run" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        M.main([str(sess), "-o", str(tmp_path / "o"), "--no-map", "--annotator", "learned-unknown"])


LEARNED_READY = [m for m in AN.LEARNED if AN.available(m)]


@pytest.mark.skipif(not LEARNED_READY, reason="torch or the learned annotators' weights are not here (models/README.md)")
@pytest.mark.parametrize("mode", LEARNED_READY)
def test_the_learned_step_annotates_a_field_on_the_processor(mode, tmp_path):
    """the real step (python -m limbusmap.annotate) on the fixture's field, on the processor: a network of the
    non-learning structure, its steps, and the learned extras"""
    import pickle
    d = str(tmp_path / "limbusmap" / "bursts" / "x")
    F, R, V = SF.burst_output(d, str(tmp_path / "burst_x"))
    pickle.dump(F, open(os.path.join(d, "fit", "base.pkl"), "wb"))            # as fitfield.py keeps it: the tracker's seeds
    env = dict(os.environ, OMP_NUM_THREADS="2", LIMBUS_DEVICE="cpu")
    r = subprocess.run([sys.executable, "-m", "limbusmap.annotate", d, "x", "--annotator", mode, "--keep-steps"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    od = AN.out_dir(d, mode)
    fj = json.load(open(os.path.join(od, "fit.json")))
    assert fj["ok"] and fj["annotator"] == mode and fj["device"] == "cpu" and fj["vessels"] >= 1
    net = json.load(open(os.path.join(od, "fit", "network.json")))
    assert net["annotator"] == mode and "provisional" in net and net["vessels"]
    ml = json.load(open(os.path.join(d, "steps", ST.manifest_name(mode))))
    assert [e["id"] for e in ml["steps"]][-len(ST.LEARNED_IDS) - 1:] == ST.LEARNED_IDS + ["speed"]
    assert not any(e.get("missing") for e in ml["steps"] if e["id"] in ST.LEARNED_IDS)
