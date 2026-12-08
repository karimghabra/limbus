"""The recorder's Analysis tab (analysistab.py) and the Review tab's vessels,
found by limbusmap.

    QT_QPA_PLATFORM=offscreen python -m pytest tests/test_analysis_tab.py

The viewer checks read a small burst output written here by the real fit
with its step recorder (limbusmap/tests/steps_fixture.py: seconds). The run
check drives the real window with a stand-in camera: Find vessels on the
Review tab runs `python -m limbusmap ... --no-map --keep-steps` on a
recorded burst while another burst is recorded (no frame may be dropped),
and the burst's network and steps appear. It is skipped where the analysis
environment (requirements-limbusmap.txt) is missing.
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "limbusmap", "tests"))
import camera_recorder as cr  # noqa: E402
import analysistab  # noqa: E402
import maptab  # noqa: E402
import steps_fixture as SF  # noqa: E402
from PyQt5 import QtCore, QtWidgets  # noqa: E402
from test_sharpness_overlay import pump, wait_for  # noqa: E402
from test_map_tab import StandInJob, open_window, capture, frames_of_one_field  # noqa: E402
from limbusmap import steps as ST  # noqa: E402


@pytest.fixture(scope="module")
def app():
    settings_dir = os.path.join(REPO, "_work", "test_analysis_settings")
    shutil.rmtree(settings_dir, ignore_errors=True)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, settings_dir)
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield a
    shutil.rmtree(settings_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def recordings():
    """a recordings folder with one burst (burst_x) that limbusmap has processed with its steps"""
    root = os.path.join(REPO, "_work", "test_analysis_tab")
    shutil.rmtree(root, ignore_errors=True)
    rec = os.path.join(root, "rec")
    burst = os.path.join(rec, "burst_x")
    out = os.path.join(rec, "limbusmap", "bursts", "x")
    SF.burst_output(out, burst)
    yield rec, burst, out
    shutil.rmtree(root, ignore_errors=True)


def fitted(view):
    """the view shows its whole base layer, as large as fits"""
    r = view.layers["base"].sceneBoundingRect()
    vp = view.viewport().rect()
    return abs(min(vp.width() / r.width(), vp.height() / r.height()) - view.zoom()) < 0.05 * view.zoom()


class Main(QtWidgets.QWidget):
    """the bits of the main window the Analysis tab reads"""
    def __init__(self, folder, map_tab=None):
        super().__init__()
        self.output_dir = folder
        self.map_tab = map_tab


class Queue(QtCore.QObject):
    """the Map tab's queue of burst jobs, recording what is asked of it"""
    bursts_line = QtCore.pyqtSignal(str)
    bursts_done = QtCore.pyqtSignal(str, list, int)
    env_ready = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.env, self.folder, self.asked, self.cancelled, self.annotators = None, None, [], [], []

    def request_bursts(self, folder, names, redo=False, annotators=()):
        self.asked.append((folder, list(names), redo))
        self.annotators.append(list(annotators))

    def cancel_bursts(self, folder, name):
        self.cancelled.append((folder, name))


def test_the_gallery_pages_through_every_step_in_one_view(app, recordings):
    rec, burst, out = recordings
    main = Main(rec)
    tab = analysistab.AnalysisTab(main)
    tab.resize(1400, 800)
    tab.show()
    tab.refresh()
    pump(app, 0.2)
    labels = [tab.source.itemText(i) for i in range(tab.source.count())]
    assert labels == ["x  (rec)"], labels
    g = tab.gallery
    assert [e["id"] for e in g.steps] == ST.IDS
    groups = len({e["group"] for e in g.steps})
    assert tab.step_list.count() == len(ST.IDS) + groups

    for k, e in enumerate(g.steps):
        tab.go(k)
        assert tab.title.text() == f"{k + 1}. {e['title']}" and tab.explain.text().startswith(e["explain"][:30])
        assert tab.counter.text() == f"{k + 1} / {len(ST.IDS)}"
        assert "base" in tab.view.layers, e["id"]
        assert all(f"img{i}" in tab.items for i in range(len(e["images"]))), e["id"]
        assert all(f"vec{i}" in tab.items for i in range(len(e["vectors"]))), e["id"]
        if e["params"]:
            assert tab.params.rowCount() > 0, e["id"]
    assert not tab.next_btn.isEnabled()
    # the speed step draws the burst's network, with its numbers
    assert "network_step" in tab.items and tab.stats.rowCount() > 3

    # a view not zoomed yet stays fitted when the window changes size, from step to step
    tab.go(ST.IDS.index("mean_od"))
    assert fitted(tab.view)
    tab.resize(1700, 1000)
    pump(app, 0.2)
    assert fitted(tab.view)
    tab.page(1)
    assert fitted(tab.view)

    # every field step keeps the view: zoomed in on one place, the next step shows the same place
    tab.go(ST.IDS.index("evidence_od"))
    tab.view.zoom_by(3)
    tab.view.centerOn(120, 90)
    pump(app, 0.05)
    t0, c0, auto = tab.view.state()
    assert not auto
    tab.page(1)
    t1, c1, _ = tab.view.state()
    assert abs(t1.m11() - t0.m11()) < 1e-9 and abs(c1.x() - c0.x()) < 1.5 and abs(c1.y() - c0.y()) < 1.5
    # a chart is shown whole, and the field view is back afterwards
    tab.go(ST.IDS.index("timeline"))
    assert tab._space(tab.index) == "chart"
    tab.go(ST.IDS.index("fp_final"))
    t2, c2, _ = tab.view.state()
    assert abs(t2.m11() - t0.m11()) < 1e-9 and abs(c2.x() - c0.x()) < 1.5

    # layers switch on and off; the final network goes over any step
    key = "img0"
    tab.checks[key].setChecked(False)
    assert not tab.items[key].isVisible()
    tab.bg_check.setChecked(False)
    assert not tab.items["background"].isVisible()
    tab.bg_check.setChecked(True)
    tab.net_check.setChecked(True)
    assert "network" in tab.items
    tab.mode.setCurrentIndex(1)
    tab._mode_changed()
    assert "network" in tab.items and tab.legend.count() > 0
    tab.close()


def test_a_burst_without_its_steps_and_a_map(app, recordings, monkeypatch, tmp_path):
    rec, burst, out = recordings
    # a session folder holding a burst processed without its steps, and a map
    sess = tmp_path / "patient"
    for n in ("y", "z"):
        (sess / f"burst_{n}").mkdir(parents=True)
        b = sess / "limbusmap" / "bursts" / n
        b.mkdir(parents=True)
        (b / "plan.json").write_text("{}")
        (b / "fit.json").write_text(json.dumps(dict(ok=True, vessels=3)))
    m = sess / "limbusmap" / "map"
    m.mkdir()
    for f in ("map_mosaic.jpg", "map_network.jpg"):
        cv2.imwrite(str(m / f), np.full((120, 300, 3), 128, np.uint8))
    cv2.imwrite(str(m / "coverage.png"), np.full((80, 75, 3), 230, np.uint8))
    (m / "network.json").write_text(json.dumps(dict(vessels=12, bursts=["y"], median_speed_um_s=500.0)))
    q = Queue()
    main = Main(str(tmp_path), q)
    tab = analysistab.AnalysisTab(main)
    tab.show()
    tab.refresh()
    labels = [tab.source.itemText(i) for i in range(tab.source.count())]
    assert "Map of patient" in labels and "y  (patient)  - no steps kept" in labels, labels

    tab.source.setCurrentIndex(labels.index("y  (patient)  - no steps kept"))
    tab._load_source()
    assert tab.gallery.steps == [] and "without its steps" in tab.gallery.why
    assert "without its steps" in tab.explain.text()
    assert tab.process_btn.isEnabled()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    tab._process_clicked()
    assert q.asked == [(str(sess), ["y"], True)]
    assert tab.process_btn.text() == "Cancel"
    # another burst in view while y runs: its button neither cancels y nor queues a second run
    labels = [tab.source.itemText(i) for i in range(tab.source.count())]
    tab.source.setCurrentIndex(labels.index("z  (patient)  - no steps kept"))
    tab._load_source()
    assert tab.process_btn.text() == "Process with steps" and not tab.process_btn.isEnabled()
    tab._process_clicked()
    assert q.asked == [(str(sess), ["y"], True)] and q.cancelled == []
    tab.source.setCurrentIndex(labels.index("y  (patient)  - no steps kept"))
    tab._load_source()
    assert tab.process_btn.text() == "Cancel"
    q.bursts_line.emit("[1/1] y")
    assert "[1/1] y" in tab.log.toPlainText()
    q.bursts_done.emit(str(sess), ["y"], 0)
    assert tab.waiting is None and tab.process_btn.text() == "Process with steps"

    tab.source.setCurrentIndex([tab.source.itemText(i) for i in range(tab.source.count())].index("Map of patient"))
    tab._load_source()
    assert [e["id"] for e in tab.gallery.steps] == ["map_mosaic", "map_network", "map_coverage"]
    tab.go(1)
    assert "base" in tab.view.layers and tab.stats.rowCount() >= 2
    assert 'href="burst:y"' in tab.links.text()
    tab._link("burst:y")
    assert tab.gallery.kind == "burst" and os.path.basename(tab.gallery.folder) == "y"
    tab.close()


def test_the_diameter_class_follows_where_the_diameter_comes_from(tmp_path):
    """limbusmap/vstats.py: a diameter from contrast (capped at 20 µm by thin.d_equiv) is unresolved; a fitted width
    is measured from 30 µm and provisional from 20 µm; the statistics' own class wins where they have one"""
    d = tmp_path / "b"
    (d / "fit").mkdir(parents=True)
    line = [[0, 0], [10, 0], [20, 0]]
    vessels = [dict(id=1, xy=line, d_um=20.0, d_from="contrast"), dict(id=2, xy=line, d_um=25.0, d_from="width"),
               dict(id=3, xy=line, d_um=35.0, d_from="width"), dict(id=4, xy=line, d_um=float("nan"), d_from="")]
    (d / "fit" / "network.json").write_text(json.dumps(dict(canvas=[50, 50], fps=30.0, vessels=vessels, nodes=[])))
    net = analysistab.BurstNetwork(str(d))
    assert [v["d_class"] for v in net.vessels] == ["unresolved", "provisional", "measured", "unknown"]

    (d / "stats").mkdir()
    (d / "stats" / "vessels.csv").write_text("vessel,d_um,d_class,speed_reportable,speed_px_frame,speed_um_s\n"
                                             "1,20.0,unresolved,False,,\n2,25.0,unresolved,False,,\n")
    net = analysistab.BurstNetwork(str(d))
    assert [v["d_class"] for v in net.vessels][:2] == ["unresolved", "unresolved"]


def test_the_annotator_choice_shows_each_annotator_side_by_side(app, tmp_path, monkeypatch):
    """a burst annotated by the non-learning pipeline and by a learned annotator (limbusmap/annotators.py): the
    choice switches between their steps and networks at the same place; a learned network shows its learned
    diameter and its provisional heat-map junctions; an annotator a burst lacks says why"""
    rec = tmp_path / "rec"
    out = rec / "limbusmap" / "bursts" / "x"
    F, R, V = SF.burst_output(str(out), str(rec / "burst_x"))
    SF.learned_output(str(out), F, R, V, "learned-lifelike")
    from limbusmap import annotators as AN
    q = Queue()
    tab = analysistab.AnalysisTab(Main(str(rec), q))
    tab.resize(1400, 800)
    tab.show()
    tab.refresh()
    pump(app, 0.2)
    assert [tab.annotator.itemData(i) for i in range(tab.annotator.count())] == AN.ORDER
    assert tab.annotator.currentData() == "analytic" and [e["id"] for e in tab.gallery.steps] == ST.IDS

    # zoomed in on the network after the continuity stage, then the learned annotator: its tracked network, same place
    tab.go(ST.IDS.index("thin"))
    tab.view.zoom_by(3)
    tab.view.centerOn(150, 100)
    pump(app, 0.05)
    t0, c0, _ = tab.view.state()
    tab.annotator.setCurrentIndex(AN.ORDER.index("learned-lifelike"))
    tab._annotator_changed()
    g = tab.gallery
    assert g.annotator == "learned-lifelike"
    assert [e["id"] for e in g.steps] == ST.SHARED + ST.LEARNED_IDS + ["speed"]
    assert not any(e.get("missing") for e in g.steps if e["id"] in ST.LEARNED_IDS + ["speed"])
    assert g.steps[tab.index]["id"] == "tracker"
    t1, c1, _ = tab.view.state()
    assert abs(t1.m11() - t0.m11()) < 1e-9 and abs(c1.x() - c0.x()) < 1.5 and abs(c1.y() - c0.y()) < 1.5
    for sid in ST.LEARNED_IDS:
        e = g.steps[[x["id"] for x in g.steps].index(sid)]
        tab.go(g.steps.index(e))
        assert all(f"vec{i}" in tab.items for i in range(len(e["vectors"]))), sid
        assert all(f"img{i}" in tab.items for i in range(len(e["images"]))), sid
    tab.go(len(g.steps) - 1)
    rows = dict(g.network.summary())
    assert rows["Annotator"] == AN.label("learned-lifelike")
    assert rows["Learned diameter"].startswith(f"{sum(1 for v in V if v['d_um'] < 30)} vessels under 30")
    assert "1 added" in rows["Heat-map junctions (provisional)"]
    layer = g.network.layer("speed")
    assert any(m["label"] == "heat-map junction (provisional)" for m in layer["marks"])
    assert not any(m["label"] == "heat-map junction (provisional)" for m in g.network.layer("speed", provisional=False)["marks"])
    # back to the non-learning pipeline: its own network, no learned extras
    tab.annotator.setCurrentIndex(0)
    tab._annotator_changed()
    assert tab.gallery.annotator == "analytic" and "Annotator" not in dict(tab.gallery.network.summary())

    # an annotator the burst was not annotated by: why, and processing asks for every annotator that can run here
    monkeypatch.setattr(AN, "available", lambda m, folder=None: m == "learned-initial")
    monkeypatch.setattr(AN, "missing", lambda m, folder=None: [])
    tab.annotator.setCurrentIndex(AN.ORDER.index("learned-initial"))
    tab._annotator_changed()
    assert tab.gallery.steps == [] and "not been annotated by the Initial learned models" in tab.gallery.why
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    tab._process_clicked()
    assert q.asked == [(str(rec), ["x"], True)] and q.annotators == [["learned-initial"]]
    tab.close()


def test_review_finds_vessels_with_limbusmap_by_default(app, recordings, monkeypatch):
    rec, burst, out = recordings
    monkeypatch.setattr(maptab, "MapJob", StandInJob)
    StandInJob.started = []
    cr.list_cameras = lambda: []
    win = cr.MainWindow()
    try:
        win.output_dir = rec
        win.resize(1400, 900)
        win.show()
        rv, mt = win.review, win.map_tab
        mt.env = None
        mt.env_ready.emit()
        # limbusmap is the default; the earlier segmenters are not even imported
        assert not rv.legacy and rv.segmentation is None
        assert not rv.legacy_panel.isVisibleTo(rv) and rv.net_panel.isVisibleTo(rv)
        win.tabs.setCurrentWidget(rv)
        rv.refresh(select=burst)
        pump(app, 0.3)
        assert rv.network is not None and len(rv.network.vessels) > 0
        assert rv.net_btn.text() == "Re-run" and "vessels" in rv.net_status.text()

        # the Vessel network view: limbusmap's own stabilised mean with the network, zoomable
        rv.view_combo.setCurrentIndex(rv.view_combo.findData("network"))
        pump(app, 0.2)
        assert rv.view_stack.currentWidget() is rv.netview and "base" in rv.netview.layers
        rows = {rv.frame_form.itemAt(r, QtWidgets.QFormLayout.LabelRole).widget().text() for r in range(rv.frame_form.rowCount())}
        assert {"Vessels", "Junctions", "Crossings"} <= rows, rows
        items = len(rv.netview.scene().items())
        rv.net_parts["arrows"].setChecked(False)
        rv.net_mode.setCurrentIndex(1)
        assert len(rv.netview.scene().items()) <= items and rv.net_legend.count() > 0
        rv.view_combo.setCurrentIndex(rv.view_combo.findData("raw"))
        pump(app, 0.2)
        assert rv.view_stack.currentWidget() is rv.view

        # Re-run replaces the burst's results: only once the operator agrees
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
        rv.net_btn.click()
        assert StandInJob.started == [] and mt.bursts_state(rec, "x") is None
        # Find vessels (here Re-run) asks the Map tab's queue for the burst, with every step
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
        rv.net_btn.click()
        job = StandInJob.started[-1]
        assert job.kind == "bursts" and job.args[:3] == [rec, "-o", os.path.join(rec, "limbusmap")]
        assert {"--no-map", "--keep-steps", "--redo"} <= set(job.args) and job.args[job.args.index("--bursts") + 1] == "x"
        assert rv.net_btn.text() == "Cancel" and mt.bursts_state(rec, "x") == "running"
        assert not mt.full_btn.isEnabled()          # one analysis at a time
        job.line.emit("[1/1] x")
        assert "[1/1] x" in rv.job_log.toPlainText()
        job.finish(0)
        pump(app, 0.2)
        assert mt.job is None and rv.net_btn.text() == "Re-run" and rv.view_combo.currentData() == "network"

        # Steps…: the Analysis tab, on this burst
        rv.net_steps_btn.click()
        pump(app, 0.2)
        assert win.tabs.currentWidget() is win.analysis_tab
        assert os.path.normcase(win.analysis_tab.gallery.folder) == os.path.normcase(out)
        assert len(win.analysis_tab.gallery.steps) == len(ST.IDS)
        assert fitted(win.analysis_tab.view)        # at the tab's own size, not the size before it was shown

        # the earlier segmenters stay one setting away
        win.tabs.setCurrentWidget(rv)
        rv.legacy_check.setChecked(True)
        assert rv.legacy and rv.legacy_panel.isVisibleTo(rv) and not rv.net_panel.isVisibleTo(rv)
        assert rv.segmentation is not None and rv.segmenter_combo.count() >= 1
        assert cr.app_settings().value("review/legacy_segmenters", False, type=bool)
        rv.legacy_check.setChecked(False)
        assert rv.segmentation is None and rv.vessels is None and rv.net_panel.isVisibleTo(rv)
    finally:
        win.close()


@pytest.mark.skipif(maptab.environment_problem(sys.executable, False) is not None,
                    reason="the analysis environment (requirements-limbusmap.txt) is missing")
def test_find_vessels_runs_limbusmap_without_costing_a_frame(app, tmp_path):
    fps = 30.0
    base = frames_of_one_field(8, shape=(384, 512))     # a small field: the fit takes minutes, not tens of them
    folder = os.path.join(REPO, "_work", "test_analysis_run")
    shutil.rmtree(folder, ignore_errors=True)
    win, cam = open_window(app, base, fps, folder)
    rv, mt = win.review, win.map_tab
    try:
        assert wait_for(app, lambda: mt.env != "checking", 180) and mt.env is None, mt.env
        first = capture(app, win, 90)
        win.tabs.setCurrentWidget(rv)
        rv.refresh(select=first["directory"])
        pump(app, 0.3)
        assert rv.net_btn.isEnabled() and rv.net_btn.text() == "Find vessels", rv.net_status.text()
        rv.net_btn.click()
        assert wait_for(app, lambda: mt.job is not None and mt.job.running(), 30)
        pump(app, 1.0)
        lost0 = cam.lost
        res = capture(app, win, 90)
        paused = mt.job is not None and mt.job.paused_s > 0
        assert res["dropped"] == 0 and res["written"] == 90, res
        assert cam.lost == lost0, f"the grab loop fell behind by {cam.lost - lost0} frames"
        assert wait_for(app, lambda: mt.job is None, 1800), mt.log.toPlainText()[-2000:]
        assert paused or "paused while capturing" in mt.log.toPlainText()
        out = analysistab.burst_out(first["directory"])
        assert os.path.isfile(os.path.join(out, "steps", "steps.json")), rv.job_log.toPlainText()[-2000:]
        man = json.load(open(os.path.join(out, "steps", "steps.json")))
        pre = {e["id"]: e for e in man["steps"]}
        assert not pre["raw"].get("missing") and not pre["mean_od"].get("missing"), pre["raw"]
        # the Review tab followed the new capture: back to the first burst, its network is there
        rv.refresh(select=first["directory"])
        pump(app, 0.3)
        fit = json.load(open(os.path.join(out, "fit.json")))
        if fit.get("ok"):
            rv.view_combo.setCurrentIndex(rv.view_combo.findData("network"))
            pump(app, 0.3)
            assert rv.network is not None and len(rv.network.vessels) == fit["vessels"], rv.net_status.text()
            assert rv.view_stack.currentWidget() is rv.netview and "base" in rv.netview.layers
            assert all(not e.get("missing") for e in man["steps"]), [e["id"] for e in man["steps"] if e.get("missing")]
        else:
            assert "found no network" in rv.net_status.text(), rv.net_status.text()
        # the second burst was not touched: only the burst asked for was processed
        assert not os.path.exists(analysistab.burst_out(res["directory"]))
    finally:
        win.close()
