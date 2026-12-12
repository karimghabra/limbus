"""The steps of the tutorial, as data.

To add one, add a Step to STEPS: the panel, the progress, the list of steps
and what is remembered follow from it (tour.py needs no change). A step is

    id        remembered as done under this name: never reuse or rename one
    title     a few words
    intro     one or two short sentences: what this is for
    actions   what to do, one action each, numbered in the panel
    check     check(tour) -> Status, asked several times a second while the
              step is shown: DONE ticks the step, WAIT and PROBLEM say what
              is still missing. tour.win is the recorder's window, tour.practice
              the practice mode, tour.extra the step's own widget if it has one
    tab       the tab of the window the step happens on
    point_at  the widget to outline, as its path from the window
              ("map_tab.session_box"), or a function of the window giving it
    steady_s  how long check must say DONE before the step counts
    help      (question, answer) pairs, folded away under the step
    buttons   Button(label, do(tour), show(tour)) under the step's status

and, where needed, practice_actions (in place of actions while the practice
picture stands in for a camera), extra (a widget class: see pedal.py), skip
(the skip button's words), opens_tab=False for a step whose first action is
to click the tab itself, and needs_picture for one that needs a sharp, well
lit practice picture.
"""
import os
from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

import numpy as np

from .pedal import PedalTrainer
from .widgets import PracticeFocus

DONE, WAIT, PROBLEM = "done", "wait", "problem"


class Status(NamedTuple):
    kind: str
    text: str


class Button(NamedTuple):
    label: str
    do: Callable
    show: Callable = lambda tour: True


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    intro: str
    actions: tuple
    check: Callable
    tab: str = "Camera"
    point_at: object = None
    steady_s: float = 0.0
    help: tuple = ()
    buttons: tuple = ()
    practice_actions: Optional[tuple] = None
    extra: Optional[type] = None
    skip: str = "Skip this step"
    opens_tab: bool = True
    needs_picture: bool = False


# ---- the checks -------------------------------------------------------------------

def live_frame(tour):
    """The newest camera frame, None while there is no live picture."""
    thread = tour.win.cam_thread
    if thread is None or not thread.isRunning():
        return None
    return thread.latest_frame


NO_PICTURE = Status(PROBLEM, "There is no live picture. Go back to the first step.")


def camera_check(tour):
    if live_frame(tour) is None:
        return Status(WAIT, "No live picture yet.")
    info = getattr(tour.win, "_cam_info", None) or {}
    if tour.practice.showing:
        return Status(DONE, "The practice picture is running. It is drawn, not a real eye.")
    fps = tour.win.cam_thread.measured_fps
    rate = f" It sends {fps:.0f} pictures a second." if fps else ""
    return Status(DONE, f"Camera found: {info.get('model') or 'camera'}.{rate}")


TOO_DARK, TOO_BRIGHT_SHARE = 0.15, 0.05


def brightness_check(tour):
    frame = live_frame(tour)
    if frame is None:
        return NO_PICTURE
    part = frame[::8, ::8]
    part = part / (np.iinfo(part.dtype).max if part.dtype.kind in "ui" else 1.0)
    if (part >= 0.97).mean() > TOO_BRIGHT_SHARE:
        return Status(WAIT, "Too bright: part of the picture is pure white.")
    # the brightest parts, not the mean: a slit lights only part of the picture
    if np.percentile(part, 95) < TOO_DARK:
        return Status(WAIT, "Too dark.")
    return Status(DONE, "The brightness is good.")


SHARP_ENOUGH = 0.7          # on the overlay's absolute scale: well into its orange


def focus_check(tour):
    if live_frame(tour) is None:
        return NO_PICTURE
    if not tour.win.focus_check.isChecked():
        return Status(PROBLEM, "The colours are off. Press F to show them.")
    best = tour.win.best_sharpness()
    if best is None:
        return Status(WAIT, "Too dark or too bright to judge. Go back one step.")
    if best < SHARP_ENOUGH:
        return Status(WAIT, f"Sharpest part: {100 * best:.0f} of 100. Aim for {100 * SHARP_ENOUGH:.0f}.")
    return Status(DONE, "Part of the picture is sharp.")


def pedal_check(tour):
    done, text, problem = tour.extra.state()
    return Status(DONE if done else PROBLEM if problem else WAIT, text)


def session_check(tour):
    session = tour.practice.box.session
    if not session:
        return Status(WAIT, "No session is open yet.")
    return Status(DONE, f"The session “{os.path.basename(session)}” is open.")


SHORTEST_S = 1.0


def record_check(tour):
    win = tour.win
    if live_frame(tour) is None:
        return NO_PICTURE
    if win.recording:
        held = win.record_btn.isDown()
        return Status(WAIT, "Recording. Let go to stop." if held
                      else "Still recording. Press Stop once.")
    if win.map_tab.capturing():
        return Status(WAIT, "Saving…")
    if tour.captures:
        c = tour.captures[-1]
        if c["seconds"] < SHORTEST_S:
            return Status(WAIT, f"That was only {c['seconds']:.1f} seconds. Hold for about 3 seconds.")
        where = os.path.dirname(c["path"])
        return Status(DONE, f"Saved {c['frames']} pictures, {c['seconds']:.1f} seconds.\n"
                      f"Name: {os.path.basename(c['path'])}\nFolder: {where}")
    if win.record_mode.currentData() != "burst":
        return Status(PROBLEM, "“Record saves” is set to Video file. Choose TIFF burst.")
    return Status(WAIT, "Nothing recorded yet.")


def map_check(tour):
    if not tour.on_tab("Map"):
        return Status(WAIT, "Click the Map tab.")
    mt = tour.win.map_tab
    if isinstance(mt.env, tuple):
        return Status(DONE, "This is the Map tab. It cannot make maps on this computer yet. "
                      "The red text says what is missing.")
    said = tour.practice.box.result.text()
    return Status(DONE, "This is the Map tab." + (f"\n{said}" if said else ""))


def review_check(tour):
    if not tour.on_tab("Review"):
        return Status(WAIT, "Click the Review tab.")
    rv = tour.win.review
    if rv.source is None:
        return Status(PROBLEM, "There is no recording to play. Go back and record one.")
    if not tour.playing_seen and rv.view_combo.currentData() in ("mean", "network"):
        return Status(PROBLEM, "This view does not play. Choose “Raw” under View.")
    if not (rv.timer.isActive() or tour.playing_seen):
        return Status(WAIT, "Press ▶ to play.")
    tour.playing_seen = True
    return Status(DONE, "Your recording plays.")


def analysis_check(tour):
    if not tour.on_tab("Analysis"):
        return Status(WAIT, "Click the Analysis tab.")
    return Status(DONE, "This is the Analysis tab. It stays empty until vessels have been found.")


def finish_check(tour):
    left = [s.title for s in STEPS if s.id != "finish" and s.id not in tour.done]
    if not left:
        return Status(DONE, "You did every step.")
    return Status(DONE, "Not done yet: " + ", ".join(left) + ".\nYou can come back to them at any time.")


# ---- what the buttons do --------------------------------------------------------------

def use_practice_picture(tour):
    tour.practice.start_picture()


def show_practice_folder(tour):
    tour.open_folder(tour.practice.root)


def show_capture(tour):
    tour.open_folder(os.path.dirname(tour.captures[-1]["path"]))


def camera_spot(win):
    return win.preview if win.tour.practice.showing else win.refresh_btn


def session_spot(win):
    box = win.map_tab.session_box
    return box if box.session else box.new_btn


def review_spot(win):
    return win.review.net_btn if win.tour.playing_seen else win.review.play_btn


# ---- the steps ------------------------------------------------------------------------

STEPS = (
    Step(
        id="camera", title="Find the camera",
        intro="LIMBUS finds the camera by itself and shows its live picture.",
        actions=("Plug the camera into a USB 3 port. These are often blue.",
                 "Press ⟳ at the top right."),
        practice_actions=("Look at the picture. It moves a little, as an eye does.",),
        check=camera_check, point_at=camera_spot,
        buttons=(Button("No camera here? Use a practice picture", use_practice_picture,
                        lambda tour: tour.practice.camera is None and live_frame(tour) is None),),
        help=(("No camera is found",
               "Check the cable at both ends. Close other programs that use the camera. "
               "A Basler camera also needs Basler’s pylon software. Then press ⟳ again."),
              ("I have more than one camera",
               "Pick the right one from the list at the top right.")),
    ),
    Step(
        id="brightness", title="Set the brightness",
        intro="The picture should be neither dark nor pure white.",
        actions=("Tick “Auto brightness”. The camera then sets itself.",),
        check=brightness_check, point_at="auto_exp", steady_s=1.0,
        help=(("I want to set it by hand",
               "Untick “Auto brightness”. Set Exposure first, then Gain. "
               "A higher gain makes the picture grainier."),
              ("The picture is smeared or slow",
               "The exposure is too long. Use more light, then a shorter exposure.")),
    ),
    Step(
        id="focus", title="Focus the picture",
        intro="The colours show how sharp each part is. Blue is blurred, yellow is sharp.",
        actions=("Turn the slit lamp’s focus until the colours turn yellow.",),
        practice_actions=("Move the slider below until the colours turn yellow.",),
        check=focus_check, point_at="preview", steady_s=1.0, extra=PracticeFocus,
        help=(("Hide the colours", "Press F. Press F again to show them. They are never in a recording."),
              ("Follow the focus by ear",
               "Tick “Click faster when sharper” in the Focus overlay box.")),
    ),
    Step(
        id="pedal", title="Set up the foot pedal",
        intro="Holding the pedal down records. Both hands stay free. "
              "While you practise here, the pedal records nothing.",
        actions=("Plug the pedal into a USB port.",
                 "Press it and keep it down. The light turns green.",
                 "Let go. The light goes out.",
                 "Hold it again for about 3 seconds."),
        check=pedal_check, point_at=None, extra=PedalTrainer, skip="I don’t have one",
        help=(("The pedal is not found",
               "Plug it straight into the computer, not into a hub. Try another USB port. "
               "If it is still not found, press “My pedal is not found” above."),
              ("It types a letter in other programs",
               "The pedal acts like a small keyboard. Most type the letter b. LIMBUS ignores that letter, "
               "other programs do not. With the pedal maker’s program, set the pedal to a key you never use, "
               "such as F13. It still works in LIMBUS."),
              ("Does it work in another window?",
               "Yes. The pedal records as long as LIMBUS is open.")),
    ),
    Step(
        id="session", title="Start a patient session",
        intro="Each patient gets a folder. Every recording goes into it until you end the session.",
        actions=("Press New… in the Patient session box.",
                 "Type a patient code, never a name. For now, keep the one shown.",
                 "Press OK."),
        check=session_check, point_at=session_spot,
        help=(("The patient leaves", "Press End. The next patient then gets a new session."),
              ("The patient comes back", "Press Continue… and choose the patient’s folder.")),
    ),
    Step(
        id="record", title="Record your first burst",
        intro="A burst is a series of single pictures, saved without any loss.",
        actions=("Hold the red button down for about 3 seconds. You can also hold the pedal.",
                 "Let go."),
        check=record_check, point_at="record_btn", needs_picture=True,
        buttons=(Button("Show the folder", show_capture,
                        lambda tour: bool(tour.captures) and not tour.win.map_tab.capturing()),),
        help=(("I want to record without holding",
               "Tap the red button once to start. Tap it again to stop. The pedal has no tap: "
               "it records only while you hold it."),
              ("Where are my recordings?",
               "In the folder under “Save to”, or in the patient’s folder inside it.")),
    ),
    Step(
        id="map", title="See the map",
        intro="The Map tab joins a patient’s bursts into one map of the vessels.",
        actions=("Click the Map tab.",
                 "Wait for the first quick look. It comes by itself, often within two minutes."),
        check=map_check, tab="Map", point_at="map_tab.mapview", opens_tab=False,
        help=(("I want the full map",
               "Press “Build the full map”. A 20-second burst takes about 16 minutes. "
               "You can go on recording meanwhile."),
              ("It says a burst is an island",
               "It does not touch the rest of the map. Record a spot in between before the patient leaves.")),
    ),
    Step(
        id="review", title="Review a burst and its vessels",
        intro="The Review tab plays what you recorded and finds the vessels in it.",
        actions=("Click the Review tab.",
                 "Press ▶ to play your burst.",
                 "Later, with a real burst, press Find vessels."),
        check=review_check, tab="Review", point_at=review_spot, opens_tab=False,
        help=(("How long does Find vessels take?",
               "About 3 minutes for each second of sharp picture. It runs in the background and "
               "waits while the camera records. Then choose “Vessel network” under View."),),
    ),
    Step(
        id="analysis", title="Look at the analysis",
        intro="The Analysis tab shows how the vessels were found, one step at a time.",
        actions=("Click the Analysis tab.",
                 "Later, after Find vessels, page through the steps with Next."),
        check=analysis_check, tab="Analysis", point_at="analysis_tab.source", opens_tab=False,
        help=(("What is it for?",
               "To check a result you do not trust. You do not need it for every patient."),),
    ),
    Step(
        id="finish", title="You are ready",
        intro="After the tutorial, recordings go to your normal folder again. "
              "Open the tutorial again with the button at the top right.",
        actions=("Press Finish.",),
        check=finish_check, point_at="tour.button",
        buttons=(Button("Show the practice folder", show_practice_folder,
                        lambda tour: os.path.isdir(tour.practice.root)),),
        help=(("Can I delete the practice recordings?",
               "Yes. They are in a folder of their own. Nothing else uses them."),),
    ),
)

assert len({s.id for s in STEPS}) == len(STEPS)
