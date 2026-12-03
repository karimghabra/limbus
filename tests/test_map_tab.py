"""The recorder's patient session and Map tab (maptab.py).

    QT_QPA_PLATFORM=offscreen python -m pytest tests/test_map_tab.py

The viewer checks read a small map written here in the shape limbusmap
writes it. The quick-map check drives the real window with a stand-in camera
in a session folder under _work/ (a few hundred MB of TIFFs), runs
`python -m limbusmap --quick` after each burst as the app does, and records a
burst while one runs: no frame may be dropped. It is skipped where the
analysis environment (requirements-limbusmap.txt) is missing.
"""
import csv
import glob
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
import camera_recorder as cr  # noqa: E402
import maptab  # noqa: E402
from PyQt5 import QtCore, QtWidgets  # noqa: E402
from test_sharpness_overlay import StandInCamera, pump, scene, wait_for  # noqa: E402


@pytest.fixture(scope="module")
def app():
    settings_dir = os.path.join(REPO, "_work", "test_map_settings")
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, settings_dir)
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield a
    shutil.rmtree(settings_dir, ignore_errors=True)


@pytest.fixture
def work():
    path = os.path.join(REPO, "_work", "test_map_tab")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def frames_of_one_field(n, shape=(768, 1024), seed=5):
    """n frames of one in-focus field, each with its own sensor noise"""
    clean = (scene(shape=shape, seed=seed, noise=False) >> 4).astype(np.float32)
    rng = np.random.default_rng(seed)
    out = [np.clip(np.rint(clean + rng.standard_normal(clean.shape) * np.sqrt(clean + 4)), 0, 4095).astype(np.uint16) << 4
           for _ in range(n)]
    return np.stack(out)


def open_window(app, base, fps, folder):
    cam = StandInCamera(base, fps)
    cr.make_backend = lambda desc: cam
    cr.list_cameras = lambda: []
    os.makedirs(folder, exist_ok=True)
    win = cr.MainWindow()
    win.output_dir = folder
    win.out_edit.setText(folder)
    win.resize(1300, 850)
    win.show()
    win.focus_check.setChecked(False)
    desc = {"type": "stand-in", "label": "Stand-in"}
    win.cameras = [desc]
    win._connect_camera(desc)
    assert wait_for(app, lambda: win.record_btn.isEnabled() and win.cam_thread.latest_frame is not None, 20)
    pump(app, 0.5)
    return win, cam


def capture(app, win, frames):
    done = []
    win.cam_thread.burst_finished.connect(done.append)
    win.burst_unit.setCurrentIndex(0)
    win.burst_frames.setValue(frames)
    win._burst_clicked()
    assert win.bursting
    assert wait_for(app, lambda: done and not win.bursting, 120)
    pump(app, 0.2)
    return done[0]


# ---- a map as limbusmap writes it ------------------------------------------------

def write_island(folder, bursts=("a", "b")):
    """a small island folder: mosaic, network and coverage images, the
    tables and the numbers, and the geometry of three vessels"""
    os.makedirs(folder, exist_ok=True)
    H, W = 400, 900
    mosaic = np.full((H, W, 3), 120, np.uint8)
    lines = {0: [[50, 100], [400, 100]], 1: [[450, 50], [450, 350]], 2: [[500, 300], [850, 380]]}
    net = mosaic.copy()
    for P in lines.values():
        cv2.polylines(net, [np.int32(P)], False, (0, 200, 255), 3)
    cv2.imwrite(os.path.join(folder, "map_mosaic.jpg"), mosaic)
    cv2.imwrite(os.path.join(folder, "map_network.jpg"), net)
    cov = np.full((54 + H // 4, W // 4, 3), 236, np.uint8)
    cov[:54] = 255
    cv2.imwrite(os.path.join(folder, "coverage.png"), cov)
    cols = ["vessel", "bursts", "pieces", "stitches", "x_um", "y_um", "length_mm", "d_um", "d_class", "speed_um_s",
            "speed_length_share", "direction_deg", "tort_dm", "tort_soam_rad_mm", "tort_icm", "speed_provisional",
            "speed_near_limit", "diameter_provisional", "across_seam", "touches_border"]
    rows = [[0, "a", 1, 0, 225 * 3.26, 100 * 3.26, 1.14, 35.0, "measured", 800, 1, 0, 1.01, 0.5, "", "false", "false", "false", "false", "false"],
            [1, "a;b", 2, 1, 450 * 3.26, 200 * 3.26, 0.98, 24.0, "provisional", "", 0, "", 1.2, 1.5, "", "true", "false", "true", "true", "false"],
            [2, "b", 1, 0, 675 * 3.26, 340 * 3.26, 1.17, 12.0, "unresolved", 300, 1, 350, 1.05, 0.7, "", "false", "false", "true", "false", "true"]]
    with open(os.path.join(folder, "vessels.csv"), "w", newline="") as f:
        csv.writer(f).writerows([cols] + rows)
    with open(os.path.join(folder, "stretches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stretch", "vessel", "burst", "burst_vessel", "x_um", "y_um", "length_mm", "d_um", "d_class",
                    "speed_um_s", "speed_reportable", "speed_near_limit", "speed_conf", "speed_se_um_s",
                    "direction_deg", "tort_dm", "tort_soam_rad_mm", "whole", "touches_border"])
        w.writerow([0, 0, "a", 3, 225 * 3.26, 100 * 3.26, 1.14, 35, "measured", 800, "true", "false", 0.5, "", 0, 1.01, 0.5, "true", "false"])
        w.writerow([1, 1, "b", 7, 450 * 3.26, 300 * 3.26, 0.5, 26, "provisional", "", "false", "false", 0.1, "", "", 1.1, 1, "false", "false"])
        w.writerow([2, 1, "a", 4, 450 * 3.26, 80 * 3.26, 0.48, 22, "provisional", 500, "true", "false", 0.3, "", 90, 1.1, 1, "false", "false"])
        w.writerow([3, 2, "b", 9, 675 * 3.26, 340 * 3.26, 1.17, 12, "unresolved", 300, "true", "false", 0.3, "", 350, 1.05, 0.7, "true", "true"])
    json.dump(dict(area_mm2=3.8, vessels=3, length_mm=3.29, length_density_mm_mm2=0.87, junctions=1, t_contacts=0, crossings=1,
                   branch_point_density_mm2=0.26, crossing_density_mm2=0.26, fractal_dim_centreline=1.1, median_d_um=24.0,
                   length_weighted_median_d_um=24.0, speeds=2, speed_length_share=0.7, median_speed_um_s=550.0, stitched_vessels=1,
                   median_tort_dm=1.05, by_class={c: dict(vessels=1, length_mm=1.0) for c in ("measured", "provisional", "unresolved")},
                   gap_mm2=0.1, seen_twice_mm2=0.5, bursts=list(bursts)), open(os.path.join(folder, "network.json"), "w"))
    json.dump(dict(vessels={"speed_um_s": "red-cell speed"}), open(os.path.join(folder, "columns.json"), "w"))
    json.dump(dict(shape=[H, W], um_per_px=3.26, vessels={str(k): P for k, P in lines.items()},
                   stretches={}, nodes=[], bursts={"a": [0, 0, 480, 400], "b": [420, 0, 900, 400]}),
              open(os.path.join(folder, "geometry.json"), "w"))


def test_viewer_shows_and_links_a_written_map(app, work):
    session = os.path.join(work, "session")
    for b in ("a", "b"):
        os.makedirs(os.path.join(session, "burst_" + b))
    write_island(os.path.join(session, "limbusmap", "map"))
    os.makedirs(os.path.join(session, "limbusmap", "bursts", "b", "stats"))
    json.dump(dict(network=dict(field_mm2=2.0, vessels=2, junctions=1, crossings=0, speed=dict(reportable=1, median_um_s=300.0))),
              open(os.path.join(session, "limbusmap", "bursts", "b", "stats", "network.json"), "w"))
    json.dump(dict(name="b", ok=False, why="the fit was stopped at 5.5 GB of memory"),
              open(os.path.join(session, "limbusmap", "bursts", "b", "burst.json"), "w"))
    cr.list_cameras = lambda: []
    win = cr.MainWindow()
    try:
        win.resize(1300, 850)
        win.show()
        tab = win.map_tab
        tab.set_folder(session)
        pump(app, 0.3)
        assert tab.view_combo.currentText() == "Full map"
        assert tab.data is not None and len(tab.data.vessels) == 3
        assert tab.mapview.layers["base"].pixmap().width() == 900
        tab.net_check.setChecked(False)
        assert not tab.mapview.layers["network"].isVisible()
        tab.cov_check.setChecked(True)
        assert tab.mapview.layers["coverage"].isVisible()
        # the coverage strip (1/4 scale, legend on top) lies over the whole mosaic
        r = tab.mapview.layers["coverage"].sceneBoundingRect()
        assert abs(r.width() - 900) < 1 and abs(r.height() - 400) < 1
        # a click on vessel 1 selects it, fills its detail and selects its table row
        tab._map_clicked(452, 200)
        assert tab.selected == 1
        assert "Vessel 1" in tab.vessel_title.text()
        texts = [tab.vessel_form.itemAt(i, QtWidgets.QFormLayout.FieldRole).widget().text()
                 for i in range(tab.vessel_form.rowCount())]
        assert any("no reportable speed" in t for t in texts)
        assert any("joined across a seam" in t for t in texts)
        assert tab.stretch_table.rowCount() == 2
        # its stretches in their order along the vessel: the one at y=80 px first
        assert tab.stretch_table.item(0, 0).text() == "a"
        rows = tab.table.selectionModel().selectedRows()
        assert rows and tab.model.item(rows[0].row(), 0).value == 1
        # a click far from every vessel selects nothing
        tab._map_clicked(200, 300)
        assert tab.selected is None
        # sorting the table by speed, then picking a row selects that vessel on the map
        tab.table.sortByColumn(4, QtCore.Qt.DescendingOrder)
        tab.table.selectRow(0)
        pump(app, 0.1)
        assert tab.selected == 0 and tab.mapview.sel is not None
        # statistics of the whole map, then of one burst
        assert tab.scope_combo.currentData() == "map"
        assert tab.h_speed.series and sum(s[3] for s in tab.h_speed.series) == 2
        # the bursts: a reason is shown in words, the burst outlined on the map
        assert tab.burst_table.rowCount() == 2
        assert "NOT USED" in tab.burst_table.item(1, 3).text()
        tab.burst_table.selectRow(1)
        pump(app, 0.1)
        assert "5.5 GB" in tab.burst_detail.text()
        assert "outline" in tab.mapview.layers
        assert tab.scope_combo.currentData() == "burst:b"
        assert not tab.play_btn.isEnabled()
    finally:
        win.close()


def test_quick_message_in_plain_words():
    t, c = maptab.quick_message(dict(newest="b", status="island", islands=[dict(bursts=["a"], area_mm2=2, gap_mm2=0.1)]))
    assert "island" in t and "Record a field between it and the map" in t and c == maptab.WARN
    t, c = maptab.quick_message(dict(newest="b", status="unusable", why="12 frames: too short"))
    assert "12 frames: too short" in t and "Record this field again" in t and c == maptab.BAD
    t, c = maptab.quick_message(dict(newest="b", status="placed", overlaps=["a"], not_usable={"x": "blank frames"}))
    assert "overlaps a" in t and "x (blank frames)" in t and c == maptab.GOOD


def test_a_missing_environment_says_the_exact_fix(monkeypatch):
    monkeypatch.setattr(maptab, "MAP_MODULES", ("json", "no_such_module_for_the_map"))
    what, fix = maptab.environment_problem(sys.executable, installed=False)
    assert "no_such_module_for_the_map" in what
    assert "-m pip install -r" in fix and "requirements-limbusmap.txt" in fix
    what, fix = maptab.environment_problem(sys.executable, installed=True)
    assert "Reinstall LIMBUS" in fix
    monkeypatch.setattr(maptab, "MAP_MODULES", ("json",))
    assert maptab.environment_problem(sys.executable, installed=False) is None


def test_session_folder_takes_the_captures(app, work):
    base = frames_of_one_field(4, shape=(240, 320))
    win, _cam = open_window(app, base, 30.0, os.path.join(work, "recordings"))
    try:
        box = win.map_tab.session_box
        root = win.output_dir
        session = os.path.join(root, "patient_07")
        os.makedirs(session)
        box.quick_check.setChecked(False)
        box.start(session, root)
        assert win.output_dir == session and win.out_edit.text() == session
        assert win.map_tab.folder == session
        res = capture(app, win, 10)
        assert os.path.dirname(res["directory"]) == session
        box.end_session()
        assert win.output_dir == root and box.session is None
        res = capture(app, win, 10)
        assert os.path.dirname(res["directory"]) == root
        # choosing another Save-to folder by hand ends a session
        box.start(session, root)
        win.output_dir = root
        pump(app, 0.3)
        assert box.session is None
    finally:
        win.close()


@pytest.mark.skipif(maptab.environment_problem(sys.executable, False) is not None,
                    reason="the analysis environment (requirements-limbusmap.txt) is missing")
def test_quick_map_after_each_burst_never_costs_a_frame(app, work):
    fps = 30.0
    base = frames_of_one_field(8)
    win, cam = open_window(app, base, fps, os.path.join(work, "recordings"))
    tab = win.map_tab
    try:
        assert wait_for(app, lambda: tab.env != "checking", 180) and tab.env is None, tab.env
        box = tab.session_box
        root = win.output_dir
        session = os.path.join(root, "session_test")
        os.makedirs(session)
        box.start(session, root)
        box.quick_check.setChecked(True)

        # too short to map: said in words
        capture(app, win, 20)
        assert tab.job is not None and tab.job.kind == "quick"
        assert wait_for(app, lambda: tab.job is None, 600), tab.log.toPlainText()[-2000:]
        assert "could not be used" in box.result.text() and "too short" in box.result.text(), box.result.text()

        # the first field, then a second burst recorded while its quick map runs
        capture(app, win, 90)
        assert wait_for(app, lambda: tab.job is not None and tab.job.running(), 30)
        pump(app, 1.0)
        lost0 = cam.lost
        res = capture(app, win, 90)
        paused_during = tab.job is not None and tab.job.paused_s > 0
        assert res["dropped"] == 0 and res["written"] == 90, res
        assert cam.lost == lost0, f"the grab loop fell behind by {cam.lost - lost0} frames"
        assert wait_for(app, lambda: tab.job is None and tab.pending_quick is None, 900), tab.log.toPlainText()[-2000:]
        log = tab.log.toPlainText()
        assert paused_during or "paused while capturing" in log, log[-2000:]
        q = json.load(open(os.path.join(session, "limbusmap", "quick", "quick.json")))
        assert q["newest"] == maptab.short(res["directory"]) and q["status"] in ("placed", "first", "island"), q
        assert box.result.text().startswith(("✓", "⚠")) and box.thumb.isVisible()
        assert "Quick look" in tab.view_combo.currentText()
        assert tab.mapview.layers["base"].pixmap().width() > 0
        bursts = sorted(glob.glob(os.path.join(session, "burst_*")))
        assert len(bursts) == 3
        texts = [tab.burst_table.item(i, 2).text() for i in range(tab.burst_table.rowCount())]
        assert texts[0].startswith("not usable") and texts[2] in ("placed", "island 2"), texts

        # an unusable newest burst leaves what is known of the others, and the map so far, in view
        capture(app, win, 20)
        assert wait_for(app, lambda: tab.job is None and tab.pending_quick is None, 600), tab.log.toPlainText()[-2000:]
        assert "could not be used" in box.result.text(), box.result.text()
        after = [tab.burst_table.item(i, 2).text() for i in range(tab.burst_table.rowCount())]
        assert after[:3] == texts and after[3].startswith("not usable"), after
        assert any("Quick look" in tab.view_combo.itemText(i) for i in range(tab.view_combo.count()))
    finally:
        win.close()


class StandInJob(maptab.MapJob):
    """a limbusmap run that only finishes when told to; its pauses are the
    real ones, over a process tree that only records being suspended"""
    started = []

    def start(self):
        self.t_start = maptab.time.time()
        StandInJob.started.append(self)

    def running(self):
        return not getattr(self, "finished", False)

    def pid(self):
        return 1

    def finish(self, code):
        self.finished = True
        self.done.emit(code)

    def cancel(self):
        self.cancelled = True
        self.finish(-1)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def __getattr__(self, name):
        import time
        return getattr(time, name)


@pytest.fixture
def stand_in_tab(app, work, monkeypatch):
    """a Map tab on a session of two bursts whose runs are stand-ins"""
    clock, tree = Clock(), []
    monkeypatch.setattr(maptab, "MapJob", StandInJob)
    monkeypatch.setattr(maptab, "time", clock)
    monkeypatch.setattr(maptab, "suspend_tree", lambda pid, on: tree.append(on) or True)
    StandInJob.started = []
    session = os.path.join(work, "patient")
    for n in ("burst_a", "burst_b"):
        os.makedirs(os.path.join(session, n))
    main = QtWidgets.QWidget()
    main.output_dir, main.recording, main.bursting = work, False, False
    tab = maptab.MapTab(main)
    tab.env = None
    tab.set_folder(session)
    yield tab, main, session, clock, tree
    tab.shutdown()
    tab.deleteLater()


def buttons(tab):
    return tab.quick_btn.isEnabled(), tab.full_btn.isEnabled(), tab.cancel_btn.isEnabled()


def test_a_quick_map_goes_before_a_running_full_build(stand_in_tab):
    tab, main, session, clock, tree = stand_in_tab
    tab.build_full()
    full = StandInJob.started[-1]
    assert full.kind == "full"

    # the build is held, not stopped, while the quick map runs
    tab.request_quick(os.path.join(session, "burst_b"))
    quick = StandInJob.started[-1]
    assert quick.kind == "quick" and quick.burst == "b"
    assert full.held and full.suspended and not full.cancelled and tree == [True]
    assert "paused for it and continues afterwards" in tab.session_box.result.text(), tab.session_box.result.text()
    assert buttons(tab) == (False, False, True)

    # a capture meanwhile pauses the quick map; its end does not wake the build early
    main.recording = True
    tab._poll()
    assert quick.suspended and full.suspended
    main.recording = False
    tab._poll()
    assert not quick.suspended and full.suspended and tab.job is quick

    # the quick map ends while the camera captures: the build stays held, and
    # counts as running (no second build can start), until the capture ends
    main.recording = True
    quick.finish(0)
    tab._poll()
    assert full.suspended and tab.job is None
    assert buttons(tab) == (False, False, True)
    tab.build_full()
    assert len(StandInJob.started) == 2
    main.recording = False
    tab._poll()
    assert tab.job is full and not full.suspended and not full.cancelled
    assert len(StandInJob.started) == 2 and full.paused_s == 0

    # Cancel while a quick map runs stops the held build, too
    tab.request_quick(os.path.join(session, "burst_b"))
    quick = StandInJob.started[-1]
    assert full.held and quick.kind == "quick"
    tab.cancel()
    assert tab.job is None and full.cancelled and quick.cancelled
    tab._poll()
    assert tab.job is None and StandInJob.started[-1] is quick
    assert buttons(tab) == (True, True, False)

    # Cancel when only the held build is left (its quick map ended during a capture)
    tab.build_full()
    full = StandInJob.started[-1]
    tab.request_quick(os.path.join(session, "burst_b"))
    quick = StandInJob.started[-1]
    main.recording = True
    quick.finish(0)
    tab._poll()
    assert tab.job is None and full.held and buttons(tab) == (False, False, True)
    tab.cancel()
    assert full.cancelled and tab.idle()
    assert buttons(tab) == (True, True, False)
    assert tab.progress.format() == "cancelled: Build again to continue"
    main.recording = False
    tab._poll()
    assert tab.job is None and StandInJob.started[-1] is quick


def test_a_quick_map_goes_before_a_running_bursts_job(stand_in_tab):
    """Find vessels / Process with steps (a bursts job: up to an hour) is held for a quick map, like a full build"""
    tab, main, session, clock, tree = stand_in_tab
    done = []
    tab.bursts_done.connect(lambda folder, names, code: done.append((names, code)))
    tab.request_bursts(session, ["a"])
    bursts = StandInJob.started[-1]
    assert bursts.kind == "bursts"
    tab.request_quick(os.path.join(session, "burst_b"))
    quick = StandInJob.started[-1]
    assert quick.kind == "quick" and bursts.held and bursts.suspended and not bursts.cancelled
    assert tab.bursts_state(session, "a") == "running"
    quick.finish(0)
    assert tab.job is bursts and not bursts.suspended and not bursts.cancelled and done == []

    # cancelled while held: it stops, and the tabs that asked for it hear so
    tab.request_quick(os.path.join(session, "burst_b"))
    quick = StandInJob.started[-1]
    assert bursts.held and tab.job is quick
    tab.cancel_bursts(session, "a")
    assert bursts.cancelled and tab.held is None and done == [(["a"], -1)]
    assert tab.bursts_state(session, "a") is None and tab.job is quick


def test_a_quick_map_right_after_a_capture_holds_the_build(stand_in_tab):
    """the recorder hands over the saved burst before the poll has woken the
    build from its pause for the capture (camera_recorder.py)"""
    tab, main, session, clock, tree = stand_in_tab
    tab.build_full()
    full = StandInJob.started[-1]
    tab.progress.setFormat("burst 1 of 2: a")
    main.bursting = True
    tab._poll()
    assert full.paused and tab.progress.format() == "paused while the camera captures"
    clock.t += 20                                   # the capture
    main.bursting = False
    tab.request_quick(os.path.join(session, "burst_b"))
    quick = StandInJob.started[-1]
    assert quick.kind == "quick" and full.held and not full.paused and full.suspended
    clock.t += 90                                   # the quick map
    quick.finish(0)
    assert tab.job is full and not full.suspended and tree == [True, False]
    assert tab.progress.format() == "burst 1 of 2: a"
    assert full.paused_s == 20


WATCHER = r"""
import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
print("ready", flush=True)
while child.poll() is None:
    pass
open(sys.argv[1], "w").write("the step died")
"""


@pytest.mark.skipif(not maptab._tree(os.getpid()), reason="needs psutil")
def test_killing_a_run_never_lets_it_see_a_step_die(work):
    """limbusmap's parent records a step that dies as the step's result
    (limbusmap/burst.py): a kill must take the parent before it can notice"""
    import subprocess
    for k in range(10):
        marker = os.path.join(work, f"seen{k}")
        p = subprocess.Popen([sys.executable, "-c", WATCHER, marker], stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "ready"
        tree = maptab._tree(p.pid)
        assert len(tree) == 2
        maptab.kill_tree(p.pid)
        p.wait(10)
        import psutil
        _gone, alive = psutil.wait_procs(tree, timeout=10)
        assert not alive
        assert not os.path.exists(marker)
