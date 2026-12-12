"""The guided tutorial (tutorial/) and its practice mode.

    QT_QPA_PLATFORM=offscreen python -m pytest tests/test_tutorial.py

Drives the real window as a person would, with no camera, with a stand-in
camera, and with a stand-in foot pedal. Writes a few hundred MB of practice
TIFFs under _work/ in the repository.
"""
import glob
import json
import os
import shutil
import sys
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_recorder as cr  # noqa: E402
import foot_pedal  # noqa: E402
import maptab  # noqa: E402
from PyQt5 import QtCore, QtTest, QtWidgets  # noqa: E402
from test_sharpness_overlay import StandInCamera, pump, scene, wait_for  # noqa: E402
from tutorial import steps as S  # noqa: E402
from tutorial import tour as T  # noqa: E402

MAKE_BACKEND, LIST_CAMERAS = cr.make_backend, cr.list_cameras
STAND_IN = {"type": "stand-in", "label": "Stand-in"}
IDS = [s.id for s in S.STEPS]
PEDAL, KEY_B = 0x7EDA1, 0x42


@pytest.fixture
def desk(monkeypatch):
    """A clean desk: a recordings folder and settings of its own, no camera."""
    work = os.path.join(REPO, "_work", "test_tutorial")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, os.path.join(work, "settings"))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(cr, "DEFAULT_OUTPUT_DIR", os.path.join(work, "recordings"))
    monkeypatch.setattr(cr, "make_backend", MAKE_BACKEND)
    monkeypatch.setattr(cr, "list_cameras", lambda: [])
    cr.app_settings().setValue("map/quick_after_burst", False)
    d = Desk(app, work, monkeypatch)
    yield d
    d.close()
    cr.make_backend, cr.list_cameras = MAKE_BACKEND, LIST_CAMERAS
    shutil.rmtree(work, ignore_errors=True)


class Desk:
    def __init__(self, app, work, monkeypatch):
        self.app, self.work, self.monkeypatch = app, work, monkeypatch
        self.recordings = os.path.join(work, "recordings")
        self.practice = os.path.join(work, "practice", "recordings")
        self.win = None

    def plug_in_camera(self):
        frames = np.stack([scene(shape=(480, 640), seed=s) for s in (1, 2)])
        self.camera = StandInCamera(frames, 30.0)
        self.monkeypatch.setattr(cr, "make_backend", lambda d: self.camera if d["type"] == "stand-in" else MAKE_BACKEND(d))
        self.monkeypatch.setattr(cr, "list_cameras", lambda: [dict(STAND_IN)])

    def start(self):
        """Start LIMBUS (again)."""
        self.close()
        self.win = cr.MainWindow()
        self.win.resize(1200, 760)
        self.win.show()
        self.wait(0.2)
        return self.win, self.win.tour

    def close(self):
        if self.win is not None:
            self.win.close()
            self.wait(0.1)
            self.win = None

    def wait(self, seconds):
        pump(self.app, seconds)

    def until(self, cond, seconds=20):
        return wait_for(self.app, cond, seconds)

    def live(self):
        return self.until(lambda: self.win.cam_thread is not None and self.win.cam_thread.latest_frame is not None
                          and self.win.record_btn.isEnabled())

    def click(self, button):
        assert button.isVisible() and button.isEnabled(), button.text()
        QtTest.QTest.mouseClick(button, QtCore.Qt.LeftButton)
        self.wait(0.2)

    def record(self, seconds=1.5):
        btn = self.win.record_btn
        QtTest.QTest.mousePress(btn, QtCore.Qt.LeftButton)
        self.wait(seconds)
        QtTest.QTest.mouseRelease(btn, QtCore.Qt.LeftButton)
        assert self.until(lambda: not self.win.map_tab.capturing(), 60)
        self.wait(0.3)

    def new_session(self, code):
        self.monkeypatch.setattr(QtWidgets.QInputDialog, "getText", staticmethod(lambda *a, **k: (code, True)))
        self.win.map_tab.session_box.new_btn.click()
        self.wait(0.2)

    def pedal(self, down):
        self.win.pedal._key(PEDAL, KEY_B, not down)
        self.wait(0.1)

    def hold_pedal(self, seconds):
        self.pedal(True)
        self.wait(seconds)
        self.pedal(False)


def bursts(folder):
    return sorted(glob.glob(os.path.join(folder, "**", "burst_*"), recursive=True))


def button(tour, text):
    return next(w for w, b in tour.step_buttons if text in b.label)


def goto(tour, step):
    tour.go(IDS.index(step))


def test_the_tutorial_is_offered_once_and_stays_within_reach(desk):
    win, tour = desk.start()
    assert tour.strip.isVisible() and "New to LIMBUS" in tour.strip_text.text()
    assert not tour.is_open() and win.output_dir == desk.recordings
    desk.click(tour.strip_no)
    assert not tour.strip.isVisible()
    win, tour = desk.start()
    assert not tour.strip.isVisible(), "offered again after Not now"
    desk.click(tour.button)
    assert tour.is_open() and tour.panel.isVisible()


def test_the_whole_tutorial_at_a_desk_without_camera_or_pedal(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    assert tour.step.id == "camera" and tour.next_btn.text() == "Skip this step"
    desk.click(button(tour, "practice picture"))
    assert desk.until(lambda: "camera" in tour.done)

    desk.click(tour.next_btn)
    desk.wait(1.5)
    assert "brightness" not in tour.done and "dark" in tour.status_label.text()
    win.auto_exp.setChecked(True)
    assert desk.until(lambda: "brightness" in tour.done)

    desk.click(tour.next_btn)
    desk.wait(1.5)
    assert "focus" not in tour.done and tour.extra.isVisible()
    tour.extra.slider.setValue(68)
    assert desk.until(lambda: "focus" in tour.done)

    desk.click(tour.next_btn)
    assert tour.step.id == "pedal" and "don’t have one" in tour.next_btn.text()
    desk.click(tour.next_btn)               # no pedal: moves on, not ticked
    assert "pedal" not in tour.done

    assert tour.step.id == "session" and tour.next_btn.text() == "Skip this step"
    desk.new_session("P-01")
    assert desk.until(lambda: "session" in tour.done)
    desk.click(tour.next_btn)
    desk.record(0.6)
    assert "record" not in tour.done and "only" in tour.status_label.text()
    desk.record(1.6)
    assert desk.until(lambda: "record" in tour.done)
    saved = bursts(desk.practice)[-1]
    assert os.path.basename(saved) in tour.status_label.text()

    for step, tab in (("map", win.map_tab), ("review", win.review), ("analysis", win.analysis_tab)):
        desk.click(tour.next_btn)
        assert tour.step.id == step and step not in tour.done
        assert tour.ring.isVisible()
        win.tabs.setCurrentWidget(tab)
        desk.wait(0.4)
        if step == "review":
            assert step not in tour.done and win.review.source.path == saved
            desk.click(win.review.play_btn)
            desk.wait(0.4)
        assert step in tour.done
    desk.click(tour.next_btn)
    assert "Set up the foot pedal" in tour.status_label.text(), "the skipped step is named at the end"
    desk.click(tour.next_btn)

    assert not tour.is_open() and not tour.strip.isVisible()
    assert win.output_dir == desk.recordings and os.listdir(desk.recordings) == []
    assert win.map_tab.session_box.session is None and win.review.source is None
    assert win.cam_thread is None and not win.record_btn.isEnabled() and "No camera" in win.preview.text()
    for b in bursts(desk.practice):
        with open(os.path.join(b, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        assert man["practice"] is True and man["camera"]["model"] == "Practice picture"
    win, tour = desk.start()
    assert not tour.strip.isVisible(), "offered again after finishing"
    assert tour.done == set(IDS) - {"pedal"}


def test_it_goes_on_where_it_stopped_and_can_be_repeated(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    desk.click(button(tour, "practice picture"))
    assert desk.until(lambda: "camera" in tour.done)
    goto(tour, "session")
    desk.new_session("P-02")
    assert desk.until(lambda: "session" in tour.done)
    desk.click(tour.next_btn)
    desk.click(tour.close_btn)
    assert not tour.strip.isVisible(), "closing it is enough for today"

    win, tour = desk.start()
    assert "Record your first burst" in tour.strip_text.text() and not tour.is_open()
    desk.click(tour.strip_yes)
    assert tour.step.id == "record" and tour.done == {"camera", "session"}
    assert win.map_tab.session_box.session == os.path.join(desk.practice, "P-02")
    tour._fill_menu()
    labels = [a.text() for a in tour.menu.actions()]
    assert labels[0].startswith("✓") and not labels[1].startswith("✓")
    tour.menu.actions()[-1].trigger()
    assert tour.at == 0 and not tour.done and win.map_tab.session_box.session is None


def test_a_patients_session_is_set_aside_and_comes_back(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    desk.new_session("PATIENT-7")
    patient = os.path.join(desk.recordings, "PATIENT-7")
    desk.record(1.0)
    before = bursts(patient)
    assert len(before) == 1
    win.tabs.setCurrentWidget(win.analysis_tab)
    win.analysis_tab.show_burst(before[0])
    view = win.review.view_combo
    view.setCurrentIndex(view.findData("network"))
    win.fps_spin.setValue(25.0)

    desk.click(tour.button)
    assert "PATIENT-7" in tour.strip_text.text() and win.output_dir == desk.practice
    assert view.currentData() == "raw", "▶ does nothing on the vessel view"
    assert win.review.source is None, "a patient's picture stays in view while practising"
    box = win.map_tab.session_box
    assert box.session is None and win.map_tab.folder is None
    assert not any("burst" in str(win.analysis_tab.source.itemData(i)) for i in range(win.analysis_tab.source.count()))
    # nothing can put a practice burst into a patient's folder
    locked = (box.open_btn, win.browse_btn, win.review.browse_btn, win.map_tab.choose_btn)
    assert not any(b.isEnabled() for b in locked)
    assert {b.toolTip() for b in locked} == {"Close the tutorial to use this."}
    goto(tour, "record")
    desk.record(1.3)                                    # with the real camera, too
    made = bursts(desk.practice)
    assert len(made) == 1 and bursts(desk.recordings) == before
    with open(os.path.join(made[0], "manifest.json"), encoding="utf-8") as f:
        assert json.load(f)["practice"] is True

    desk.click(tour.close_btn)
    assert box.session == patient and win.output_dir == patient
    assert all(b.isEnabled() for b in locked)
    assert "Close the tutorial" not in "".join(b.toolTip() for b in locked)
    assert view.currentData() == "network"
    assert win.review.source.path == before[0] and win.map_tab.folder == patient
    desk.record(1.0)
    after = bursts(patient)
    assert len(after) == 2
    with open(os.path.join(after[-1], "manifest.json"), encoding="utf-8") as f:
        assert "practice" not in json.load(f)


class SleepingJob(maptab.MapJob):
    """A limbusmap run that takes ten minutes: a real process, of this test's
    own, so that cancelling it and waiting for it are the real ones."""

    def start(self):
        proc = QtCore.QProcess(self)
        proc.finished.connect(self._finished)
        self.proc = proc
        self.t_start = maptab.time.time()
        proc.start(sys.executable, ["-c", "import time; time.sleep(600)"])
        assert proc.waitForStarted(10000)


def map_ready(desk, win):
    """The Map tab can run its jobs, and they are the sleeping ones."""
    desk.monkeypatch.setattr(maptab, "MapJob", SleepingJob)
    win.map_tab.env = None
    return win.map_tab


def session_with_a_burst(desk, code):
    desk.new_session(code)
    session = desk.win.map_tab.session_box.session
    burst = os.path.join(session, "burst_001")
    os.makedirs(burst)
    return session, burst


def test_closing_it_stops_every_map_of_the_practice_session(desk):
    win, tour = desk.start()
    mt = map_ready(desk, win)
    patient, _ = session_with_a_burst(desk, "PATIENT-7")
    desk.click(tour.button)
    practice, burst = session_with_a_burst(desk, "TRY")
    assert practice.startswith(desk.practice) and mt.folder == practice
    mt.build_full()                                     # the Map step's "Build the full map"
    full = mt.job
    assert full.kind == "full" and full.running()
    mt.request_quick(burst)                             # held behind it, or waiting for it
    mt.request_bursts(practice, ["burst_001"])
    started = [j for j in (mt.job, mt.held) if j is not None]
    assert full in started

    desk.click(tour.close_btn)
    assert not any(j.running() for j in started), "a practice map is still being built"
    assert mt.idle() and mt.pending_quick is None and not mt.pending_bursts
    assert mt.folder == patient and mt.session_box.session == patient and win.output_dir == patient
    said = (mt.session_box.result.text(), mt.progress.format())
    assert said == ("", "idle") and mt.session_box.thumb.isHidden(), f"said of the patient's session: {said}"
    desk.wait(1.0)                                      # nothing of it comes back at the next poll
    assert mt.idle() and mt.folder == patient


def test_closing_it_leaves_a_patients_map_running(desk):
    win, tour = desk.start()
    mt = map_ready(desk, win)
    patient, _ = session_with_a_burst(desk, "PATIENT-7")
    mt.build_full()
    full = mt.job
    assert full.running()
    progress = mt.progress.format()
    desk.click(tour.button)
    practice, burst = session_with_a_burst(desk, "TRY")
    mt.request_quick(burst)
    mt.request_bursts(practice, ["burst_001"])

    desk.click(tour.close_btn)
    desk.wait(1.0)
    assert full.running() and mt.job is full and mt.held is None, "the patient's map was stopped"
    assert mt.pending_quick is None and not mt.pending_bursts
    assert mt.folder == patient and mt.session_box.session == patient and win.output_dir == patient
    assert mt.progress.format() == progress, "the progress of the patient's map was wiped"
    assert mt.session_box.result.text() == "", "a practice quick map is still spoken of"


def test_a_patients_bursts_job_runs_through_the_tutorial_and_its_folder_comes_back(desk):
    win, tour = desk.start()
    mt = map_ready(desk, win)
    patient, _ = session_with_a_burst(desk, "PATIENT-7")
    mt.request_bursts(patient, ["burst_001"])           # as Review and Analysis ask for a burst's steps
    job = mt.job
    assert job.kind == "bursts" and job.running()

    desk.click(tour.button)
    assert mt.folder is None, "the patient's map stays in view while practising"
    practice, burst = session_with_a_burst(desk, "TRY")
    assert mt.folder == practice
    mt.request_quick(burst)                             # the practice burst's quick map, in between
    desk.wait(0.5)
    assert mt.folder == practice and job.running()

    desk.click(tour.close_btn)
    assert job.running() and job in (mt.job, mt.held), "the patient's job was stopped"
    assert mt.folder == patient and mt.session_box.session == patient
    job.cancel()
    desk.wait(0.5)
    assert mt.idle() and mt.folder == patient


def test_a_patients_full_map_gives_way_to_practice_when_it_ends(desk):
    win, tour = desk.start()
    mt = map_ready(desk, win)
    patient, _ = session_with_a_burst(desk, "PATIENT-7")
    mt.build_full()
    job = mt.job
    desk.click(tour.button)
    practice, _ = session_with_a_burst(desk, "TRY")
    desk.wait(0.5)
    assert job.running() and mt.folder == patient       # its folder, for as long as it is built
    job.cancel()
    desk.wait(1.0)
    assert mt.folder == practice, "Build the full map would build the patient's session"


def test_opening_or_closing_it_never_touches_a_running_recording(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    win._record_pressed()
    win._record_released()                              # tapped on: runs until tapped again
    assert win.recording
    desk.click(tour.button)
    assert win.recording and tour.is_open() and win.output_dir == desk.recordings
    assert "recording goes on" in tour.strip_text.text()
    desk.wait(0.5)
    win._record_pressed()
    win._record_released()
    assert desk.until(lambda: win.output_dir == desk.practice)
    assert len(bursts(desk.recordings)) == 1 and not bursts(desk.practice)

    win._record_pressed()
    win._record_released()
    desk.wait(0.5)
    desk.click(tour.close_btn)
    assert win.recording and win.output_dir == desk.practice and "ends as soon" in tour.strip_text.text()
    win._record_pressed()
    win._record_released()
    assert desk.until(lambda: win.output_dir == desk.recordings)
    assert len(bursts(desk.recordings)) == 1 and len(bursts(desk.practice)) == 1


def test_the_practice_pictures_settings_do_not_reach_a_real_camera(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    win.exp_spin.setValue(4321.0)
    wanted, roi = dict(win._desired), win.roi
    desk.click(tour.button)
    tour.practice.start_picture()
    assert desk.until(lambda: tour.practice.showing and win.cam_thread.latest_frame is not None)
    win.exp_spin.setValue(777.0)
    win.auto_exp.setChecked(True)
    assert win._desired != wanted
    win.refresh_btn.click()                             # the real camera again, found first
    assert desk.live() and not tour.practice.showing
    assert win._desired == wanted and win.roi == roi


# ---- the foot pedal -----------------------------------------------------------------

def test_the_pedal_exercise_then_the_pedal_records(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    desk.click(tour.button)
    goto(tour, "pedal")
    desk.wait(0.2)
    trainer = tour.extra
    assert trainer.mouse_btn.isVisible()
    win.pedal._known[PEDAL] = True
    win.pedal._add(PEDAL)                               # plugged in
    desk.wait(0.3)
    assert "Pedal found" in tour.status_label.text() and not trainer.mouse_btn.isVisible()
    desk.pedal(True)
    desk.wait(0.2)
    assert "DOWN" in trainer.lamp.text() and not win.recording
    desk.pedal(False)
    assert "UP" in trainer.lamp.text()
    desk.hold_pedal(0.4)
    desk.wait(0.2)
    assert "pedal" not in tour.done and "That was" in tour.status_label.text()
    desk.hold_pedal(2.0)
    desk.wait(0.3)
    assert "pedal" in tour.done and 1.9 < trainer.last_s < 2.8
    assert f"{trainer.last_s:.1f} seconds" in tour.status_label.text()
    assert not bursts(desk.work), "the exercise recorded something"

    desk.pedal(True)                                    # done: it records again
    assert win.recording
    desk.wait(0.6)
    desk.pedal(False)
    assert desk.until(lambda: not win.map_tab.capturing(), 60)
    assert len(bursts(desk.practice)) == 1


def test_the_pedal_stops_a_running_recording_even_during_the_exercise(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    desk.click(tour.button)
    goto(tour, "pedal")
    win.pedal._known[PEDAL] = True
    win.pedal._add(PEDAL)
    win._record_pressed()
    win._record_released()
    desk.wait(0.5)
    desk.hold_pedal(0.2)
    assert not win.recording and not tour.extra.seen_press


def test_the_pedal_starts_nothing_while_a_dialog_is_open(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    win.pedal._known[PEDAL] = True
    win.pedal._add(PEDAL)
    dialog = QtWidgets.QDialog(win)                     # as New…, Continue… and the folder dialogs are
    dialog.setModal(True)
    dialog.show()
    desk.wait(0.2)
    desk.hold_pedal(0.6)
    desk.wait(0.5)
    assert not win.recording and not bursts(desk.work), "a recording started behind the dialog"
    dialog.close()
    desk.wait(0.2)
    desk.pedal(True)
    assert win.recording
    desk.wait(0.6)
    desk.pedal(False)
    assert desk.until(lambda: not win.map_tab.capturing(), 60)
    assert len(bursts(desk.recordings)) == 1


def test_letting_the_pedal_go_stops_the_recording_under_a_dialog(desk):
    desk.plug_in_camera()
    win, tour = desk.start()
    assert desk.live()
    win.pedal._known[PEDAL] = True
    win.pedal._add(PEDAL)
    desk.pedal(True)
    assert win.recording
    desk.wait(0.6)
    dialog = QtWidgets.QDialog(win)
    dialog.setModal(True)
    dialog.show()
    desk.wait(0.2)
    desk.pedal(False)
    assert not win.recording, "the foot is off the pedal and it still records"
    assert desk.until(lambda: not win.map_tab.capturing() and win.record_btn.isEnabled(), 60)
    win._record_pressed()
    win._record_released()                              # tapped on, then a dialog opens over it
    assert win.recording
    desk.wait(0.6)
    desk.hold_pedal(0.2)
    assert not win.recording, "the pedal could not end a recording under a dialog"
    dialog.close()
    assert desk.until(lambda: not win.map_tab.capturing(), 60)


def test_the_mouse_stands_in_for_a_pedal(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    goto(tour, "pedal")
    desk.wait(0.2)
    btn = tour.extra.mouse_btn
    for seconds in (0.3, 1.8):
        QtTest.QTest.mousePress(btn, QtCore.Qt.LeftButton)
        desk.wait(seconds)
        QtTest.QTest.mouseRelease(btn, QtCore.Qt.LeftButton)
        desk.wait(0.2)
    assert "pedal" in tour.done and "A real pedal works the same way" in tour.status_label.text()


def test_the_pedal_steps_messages_go_on_after_it_is_ticked(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    goto(tour, "pedal")
    win.activateWindow()
    desk.wait(0.2)
    trainer, pedal = tour.extra, win.pedal
    for seconds in (0.3, 1.8):
        QtTest.QTest.mousePress(trainer.mouse_btn, QtCore.Qt.LeftButton)
        desk.wait(seconds)
        QtTest.QTest.mouseRelease(trainer.mouse_btn, QtCore.Qt.LeftButton)
        desk.wait(0.2)
    assert "pedal" in tour.done and "A real pedal works the same way" in tour.status_label.text()

    def press(path, key):
        pedal._watched(path, key, False)
        pedal._watched(path, key, True)
        desk.wait(0.2)

    desk.click(trainer.again_btn)
    assert "A real pedal works" not in tour.status_label.text()
    trainer._ask_pedal()                                # My pedal is not found
    desk.wait(0.2)
    assert "Press your pedal once now" in tour.status_label.text()
    press(PEDAL_PATH, KEY_B)
    assert "Now press the space bar on your keyboard" in tour.status_label.text()
    press(KEYBOARD_PATH, 0x20)
    assert pedal.models == ("VID_1234&PID_ABCD",) and "Your pedal was added" in tour.status_label.text()
    assert "pedal" in tour.done
    desk.click(trainer.forget_btn)
    assert "The pedal was removed" in tour.status_label.text() and "pedal" in tour.done


def test_the_session_steps_message_follows_the_session_once_ticked(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    goto(tour, "session")
    desk.new_session("TRY")
    desk.wait(0.3)
    assert "session" in tour.done and "“TRY” is open" in tour.status_label.text()
    desk.click(win.map_tab.session_box.end_btn)
    desk.wait(0.3)
    assert "No session is open yet" in tour.status_label.text() and "session" in tour.done


PEDAL_PATH = r"\\?\HID#VID_1234&PID_ABCD&MI_00#8&1&0&0000#{884b96c3-56ef-11d1-bc8c-00a0c91405dd}"
KEYBOARD_PATH = r"\\?\HID#VID_046D&PID_C31C&MI_00#7&2&0&0000#{884b96c3-56ef-11d1-bc8c-00a0c91405dd}"
BUILT_IN_PATH = r"\\?\ACPI#LEN0071#4&1&0#{884b96c3-56ef-11d1-bc8c-00a0c91405dd}"


def test_an_unknown_pedal_is_added_by_pressing_it(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    goto(tour, "pedal")
    win.activateWindow()
    desk.wait(0.2)
    trainer, pedal = tour.extra, win.pedal

    def press(path, key):
        pedal._watched(path, key, False)
        pedal._watched(path, key, False)                # held a little: it repeats
        pedal._watched(path, key, True)
        desk.wait(0.2)

    def ask():
        trainer._ask_pedal()
        desk.wait(0.2)
        assert "Press your pedal" in tour.status_label.text()

    ask()                                               # a laptop's own keyboard is no pedal
    press(BUILT_IN_PATH, KEY_B)
    assert pedal.models == () and "came from a keyboard" in tour.status_label.text()
    ask()                                               # nor the keyboard that also sends the space bar
    press(KEYBOARD_PATH, KEY_B)
    press(KEYBOARD_PATH, 0x20)
    assert pedal.models == () and "look the same" in tour.status_label.text()
    ask()
    press(PEDAL_PATH, KEY_B)
    assert "space bar" in tour.status_label.text()
    press(KEYBOARD_PATH, KEY_B)                         # any other key is not the answer
    assert pedal.models == ()
    press(BUILT_IN_PATH, 0x20)
    assert pedal.models == ("VID_1234&PID_ABCD",) and pedal._watcher is None
    assert foot_pedal.is_pedal_name(PEDAL_PATH, pedal.models)
    assert not foot_pedal.is_pedal_name(KEYBOARD_PATH, pedal.models)
    assert not foot_pedal.is_pedal_name(PEDAL_PATH)

    win, tour = desk.start()                            # remembered, until removed
    assert win.pedal.models == ("VID_1234&PID_ABCD",)
    desk.click(tour.button)
    desk.wait(0.2)
    desk.click(tour.extra.forget_btn)
    win, _ = desk.start()
    assert win.pedal.models == ()


def test_asking_for_the_pedal_stops_when_the_step_is_left(desk):
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    goto(tour, "pedal")
    tour.extra._ask_pedal()
    assert win.pedal._watcher is not None
    desk.click(tour.back_btn)
    assert win.pedal._watcher is None


# ---- the steps as data ------------------------------------------------------------------

def test_every_step_points_at_something(desk):
    win, tour = desk.start()
    tour.open()
    for k, step in enumerate(S.STEPS):
        tour.go(k)
        for i in range(win.tabs.count()):
            if win.tabs.tabText(i) == step.tab:
                win.tabs.setCurrentIndex(i)
        widget, _ = tour._target()
        assert widget is None or isinstance(widget, QtWidgets.QWidget), step.id
        assert isinstance(step.check(tour), S.Status)


def test_a_new_step_is_only_a_definition(desk, monkeypatch):
    new = replace(S.STEPS[0], id="new", title="Something new", buttons=(), extra=None,
                  check=lambda tour: S.Status(S.DONE, "Fine."))
    monkeypatch.setattr(T, "STEPS", S.STEPS[:1] + (new,) + S.STEPS[1:])
    win, tour = desk.start()
    desk.click(tour.strip_yes)
    desk.click(tour.next_btn)
    assert "Step 2 of 11" in tour.list_btn.text() and tour.done == {"new"}
    assert cr.app_settings().value("tutorial/done") == "new"


def test_the_window_fits_a_laptop_with_the_tutorial_open(desk):
    win, tour = desk.start()
    closed = win.minimumSizeHint().width()
    tour.open()
    desk.wait(0.2)
    assert win.minimumSizeHint().width() <= max(1366, closed)
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        desk.wait(0.05)
        assert win.minimumSizeHint().width() <= closed + T.PANEL_WIDTH
    tour.close()
    desk.wait(0.2)
    assert win.minimumSizeHint().width() == closed


def test_the_installer_ships_the_tutorial():
    sys.path.insert(0, os.path.join(REPO, "installer"))
    try:
        import build_bundle
    finally:
        sys.path.pop(0)
    assert {"tutorial", "foot_pedal.py", "camera_recorder.py"} <= set(build_bundle.APP_PATHS)
