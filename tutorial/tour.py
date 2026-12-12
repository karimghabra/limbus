"""The tutorial's panel: shows the steps of steps.py one at a time, asks each
step's check whether it is done, and remembers the answers.

It never opens a window of its own and never waits for anything, so the
recorder works as always underneath. While it is open the app is in practice
(practice.py). What is remembered, in the recorder's settings file:

    tutorial/offer     new (or unset): offer it at the next start
                       resume: begun and not finished, offer to go on
                       no: declined or finished, only the Tutorial button
    tutorial/at        the step to come back to
    tutorial/done      the steps that are done
    tutorial/session   the practice session, so that a later start finds the
                       bursts of the earlier steps
"""
import html
import os
import subprocess
import sys
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from .practice import Practice, inside
from .steps import DONE, STEPS
from .widgets import ACCENT, Fold, Ring, STATUS_LOOK

PANEL_WIDTH = 300
TICK_MS = 150


class Tour(QtCore.QObject):
    def __init__(self, win, recordings, settings):
        super().__init__(win)
        self.win = win
        self.settings = settings            # function giving the app's QSettings
        self.practice = Practice(win, recordings)
        s = settings()
        ids = [step.id for step in STEPS]
        self.offer = s.value("tutorial/offer", "new", type=str)
        self.done = {i for i in s.value("tutorial/done", "", type=str).split(",") if i in ids}
        at = s.value("tutorial/at", "", type=str)
        self.at = ids.index(at) if at in ids else next(
            (k for k, i in enumerate(ids) if i not in self.done), 0)
        self.extra = None                   # the widget of the step in view, if it has one
        self.captures = []                  # what was recorded since the step was opened
        self.playing_seen = False           # the Review tab has played since the step was opened
        self._status = None                 # the Status in view
        self._done_since = None             # since when its check has said DONE
        self._confirmed = None              # the last DONE status of this visit
        self._session = None                # the practice session remembered
        self._grown = 0                     # px the window was widened by for the panel
        self._open = False
        self._offering = self.offer != "no"     # only at the start, not after closing it
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        win.capture_saved.connect(self._captured)

    # ---- layout ----
    def around(self, tabs):
        """The window's content: `tabs`, with the tutorial's strip above them
        and its panel to their left."""
        self.tabs = tabs
        self.button = QtWidgets.QPushButton("?  Tutorial")
        self.button.setToolTip("A guided tour: camera, foot pedal, first recording, map and review")
        self.button.clicked.connect(self.toggle)
        tabs.setCornerWidget(self.button)
        tabs.currentChanged.connect(lambda _i: (self._fit_tabs(), self._show_target()))

        outer = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(outer)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_strip())
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(self._build_panel())
        row.addWidget(tabs, 1)
        lay.addLayout(row, 1)
        self.ring = Ring(self.win)
        self._show_strip()
        return outer

    def _build_strip(self):
        self.strip = QtWidgets.QFrame()
        self.strip.setObjectName("tourStrip")
        lay = QtWidgets.QHBoxLayout(self.strip)
        lay.setContentsMargins(10, 5, 10, 5)
        self.strip_text = QtWidgets.QLabel()
        self.strip_text.setWordWrap(True)
        lay.addWidget(self.strip_text, 1)
        self.strip_yes = QtWidgets.QPushButton()
        self.strip_yes.setStyleSheet("font-weight: bold;")
        self.strip_yes.clicked.connect(lambda: self.open())
        self.strip_no = QtWidgets.QPushButton()
        self.strip_no.clicked.connect(self._strip_no_clicked)
        lay.addWidget(self.strip_yes)
        lay.addWidget(self.strip_no)
        return self.strip

    def _build_panel(self):
        self.panel = QtWidgets.QFrame()
        self.panel.setObjectName("tourPanel")
        self.panel.setFixedWidth(PANEL_WIDTH)
        self.panel.setStyleSheet("#tourPanel { border-right: 1px solid #b9c2cc; }")
        self.panel.hide()
        lay = QtWidgets.QVBoxLayout(self.panel)
        lay.setContentsMargins(10, 8, 10, 8)

        top = QtWidgets.QHBoxLayout()
        self.list_btn = QtWidgets.QToolButton()
        self.list_btn.setToolTip("All steps")
        self.list_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.menu = QtWidgets.QMenu(self.list_btn)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.list_btn.setMenu(self.menu)
        top.addWidget(self.list_btn)
        top.addStretch(1)
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setToolTip("Close the tutorial. You can go on later from the same step.")
        self.close_btn.clicked.connect(self.close)
        top.addWidget(self.close_btn)
        lay.addLayout(top)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setRange(0, len(STEPS))
        self.bar.setStyleSheet("QProgressBar { border: none; background: #dde2e7; border-radius: 3px; }"
                               f"QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}")
        lay.addWidget(self.bar)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        lay.addWidget(self.scroll, 1)

        foot = QtWidgets.QHBoxLayout()
        self.back_btn = QtWidgets.QPushButton("Back")
        self.back_btn.clicked.connect(lambda: self.go(self.at - 1))
        self.next_btn = QtWidgets.QPushButton()
        self.next_btn.setMinimumHeight(34)
        self.next_btn.clicked.connect(self._next)
        foot.addWidget(self.back_btn)
        foot.addWidget(self.next_btn, 1)
        lay.addLayout(foot)
        return self.panel

    # ---- opening and closing ----
    def is_open(self):
        return self._open

    def toggle(self):
        self.close() if self._open else self.open()

    def open(self, step=None):
        if self._open:
            return
        self._open = True
        self._offering = False
        if "finish" not in self.done:
            self.offer = "resume"
        self._fit_tabs()
        self._grow(PANEL_WIDTH)
        self.panel.show()
        self.button.setText("Close tutorial")
        if step is not None:
            self.at = step
        self._enter_practice()
        self._show_step()
        self.timer.start(TICK_MS)

    def close(self):
        """Everything as it was before; the step is remembered."""
        if not self._open:
            return
        self._open = False
        self._leave_step()
        self.panel.hide()
        self.ring.around(None)
        self._fit_tabs()
        self._grow(-self._grown)
        self.button.setText("?  Tutorial")
        self._save()
        self.tick()

    def shutdown(self):
        """The window closes."""
        self.timer.stop()
        self._leave_step()
        self._save()

    def _grow(self, px):
        """Widen the window for the panel where the screen has room, so that
        the picture keeps its size."""
        win = self.win
        if win.isMaximized() or win.isFullScreen():
            self._grown = 0
            return
        if px > 0:
            screen = win.screen() if hasattr(win, "screen") else QtWidgets.QApplication.primaryScreen()
            free = screen.availableGeometry()
            frame = win.frameGeometry()
            px = max(0, min(px, free.width() - frame.width()))
            win.resize(win.width() + px, win.height())
            if frame.right() + px > free.right():
                win.move(max(free.left(), free.right() - frame.width() - px), win.y())
        elif px:
            win.resize(max(win.minimumWidth(), win.width() + px), win.height())
        self._grown = max(0, px)

    def _fit_tabs(self):
        """Beside the panel the window need only be as wide as the tab in
        view, not as the widest one: a laptop's screen has no room for that."""
        for i in range(self.tabs.count()):
            page = self.tabs.widget(i)
            policy = page.sizePolicy()
            hidden = self._open and i != self.tabs.currentIndex()
            policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Ignored if hidden else QtWidgets.QSizePolicy.Preferred)
            page.setSizePolicy(policy)

    def _enter_practice(self):
        if not self.practice.enter():
            return                          # a recording runs: tick tries again
        self._session = session = self.settings().value("tutorial/session", "", type=str) or None
        if session and os.path.isdir(session) and inside(session, self.practice.folder):
            self.practice.box.start(session, self.practice.folder)

    def _save(self):
        s = self.settings()
        s.setValue("tutorial/offer", self.offer)
        s.setValue("tutorial/at", STEPS[self.at].id)
        s.setValue("tutorial/done", ",".join(step.id for step in STEPS if step.id in self.done))

    # ---- the strip above the tabs ----
    def _show_strip(self):
        """The offer, or where recordings go while practising."""
        yes = no = ""
        look = "background: #e3eefb; border-bottom: 1px solid #a9c4e4;"
        if self.practice.on:
            look = "background: #fff3cd; border-bottom: 1px solid #e0c36a;"
            text = "<b>Practice.</b> Recordings go to a practice folder, not to a patient."
            session = self.practice.session_waiting()
            if session:
                text += f" The session “{html.escape(session)}” comes back when you close the tutorial."
            if not self._open:
                text += " It ends as soon as this recording is saved."
        elif self._open:
            text = "Your recording goes on. Practice starts when it is saved."
        elif self._offering and self.offer == "new":
            text = ("<b>New to LIMBUS?</b> The tutorial shows you the camera, the foot pedal and your "
                    "first recording, step by step.")
            yes, no = "Start the tutorial", "Not now"
        elif self._offering:
            text = f"<b>Go on with the tutorial?</b> Next: {STEPS[self.at].title}."
            yes, no = "Go on", "Not now"
        else:
            text = ""
        if text != self.strip_text.text():
            self.strip_text.setText(text)
            self.strip.setStyleSheet(f"#tourStrip {{ {look} }} QLabel {{ color: #222222; }}")
        for button, label in ((self.strip_yes, yes), (self.strip_no, no)):
            button.setText(label)
            button.setVisible(bool(label))
        self.strip.setVisible(bool(text))

    def _strip_no_clicked(self):
        self.offer, self._offering = "no", False
        self._save()
        self._show_strip()

    # ---- the step in view ----
    @property
    def step(self):
        return STEPS[self.at]

    def go(self, k):
        self._leave_step()
        self.at = max(0, min(k, len(STEPS) - 1))
        self._save()
        self._show_step()

    def _next(self):
        if self.at == len(STEPS) - 1:
            self.close()
            self.at, self.offer = 0, "no"
            self._save()
            self._remember_session(None)
            self._show_strip()
        else:
            self.go(self.at + 1)

    def restart(self):
        """From the beginning, as if never done; recordings are kept."""
        self.done.clear()
        self.offer = "resume"
        if self.practice.on and self.practice.box.session and not self.win.map_tab.capturing():
            self.practice.box.end_session()
        self._remember_session(None)
        self.go(0)

    def _leave_step(self):
        if self.extra is not None:
            self.extra.leaving()
            self.extra = None

    def _show_step(self):
        step = self.step
        self.captures, self.playing_seen = [], False
        self._status = self._done_since = self._confirmed = None
        if step.needs_picture:
            self.practice.make_ready()
        if step.opens_tab:
            self._go_to_tab(step.tab)

        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 4, 0)
        lay.setSpacing(8)
        title = QtWidgets.QLabel(step.title)
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 17px; font-weight: bold;")
        lay.addWidget(title)
        intro = QtWidgets.QLabel(step.intro)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.actions = QtWidgets.QLabel()
        self.actions.setWordWrap(True)
        self.actions.setTextFormat(QtCore.Qt.RichText)
        self.actions.setStyleSheet("font-size: 13px;")
        lay.addWidget(self.actions)
        self.extra = step.extra(self) if step.extra else None
        if self.extra is not None:
            lay.addWidget(self.extra)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.status_label)
        self.step_buttons = []
        for b in step.buttons:
            w = QtWidgets.QPushButton(b.label)
            w.clicked.connect(lambda _c, b=b: (b.do(self), self.tick()))
            lay.addWidget(w)
            self.step_buttons.append((w, b))
        if step.help:
            head = QtWidgets.QLabel("Help")
            head.setStyleSheet("font-weight: bold; margin-top: 6px;")
            lay.addWidget(head)
            for question, answer in step.help:
                lay.addWidget(Fold(question, answer))
        lay.addStretch(1)
        self.scroll.setWidget(page)         # deletes the previous step's page
        self.list_btn.setText(f"Step {self.at + 1} of {len(STEPS)}  ")
        self.back_btn.setEnabled(self.at > 0)
        self.tick()
        self._show_target()

    def _go_to_tab(self, name):
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == name:
                self.tabs.setCurrentIndex(i)

    def on_tab(self, name):
        return self.tabs.tabText(self.tabs.currentIndex()) == name

    def _captured(self, info):
        self.captures.append(info)

    def open_folder(self, path):
        if sys.platform == "win32":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])

    # ---- every tick ----
    def tick(self):
        if self._open and not self.practice.on:
            self._enter_practice()
        elif not self._open:
            if self.practice.leave():
                self.timer.stop()
            self._show_strip()
            return
        self._show_strip()
        if self.practice.on:
            self.practice.keep_map_apart()
            if self.practice.box.session:
                self._remember_session(self.practice.box.session)
        if self.extra is not None:
            self.extra.tick()
        self._check()
        self._outline()

    def _remember_session(self, session):
        if session != self._session:
            self._session = session
            self.settings().setValue("tutorial/session", session or "")

    def _check(self):
        step = self.step
        now = time.monotonic()
        status = step.check(self)
        if status.kind != DONE:
            self._done_since = None
        else:
            self._done_since = self._done_since or now
            if now - self._done_since >= step.steady_s:
                self._confirmed = status
                if step.id not in self.done:
                    self.done.add(step.id)
                    self._save()
            else:
                status = status._replace(kind="wait", text="Good. Hold it there…")
        self._show_status(self._confirmed if step.steady_s and self._confirmed else status)

        numbered = step.actions
        if step.practice_actions and self.practice.camera is not None:
            numbered = step.practice_actions
        rows = "".join(f"<tr><td style='padding: 2px 8px 2px 0;'><b>{k}.</b></td>"
                       f"<td style='padding: 2px 0;'>{a}</td></tr>" for k, a in enumerate(numbered, 1))
        table = f"<table>{rows}</table>"
        if table != self.actions.text():
            self.actions.setText(table)
        for w, b in self.step_buttons:
            w.setVisible(bool(b.show(self)))

        last = self.at == len(STEPS) - 1
        done = step.id in self.done
        self.next_btn.setText("Finish" if last else "Next" if done else step.skip)
        self.next_btn.setStyleSheet(
            f"QPushButton {{ font-weight: bold; color: white; background: {ACCENT}; border-radius: 5px; }}"
            f"QPushButton:hover {{ background: #0d4f9c; }}" if done or last else "")
        self.bar.setValue(len(self.done))

    def _show_status(self, status):
        if status == self._status:
            return
        self._status = status
        colour, back, sign = STATUS_LOOK[status.kind]
        self.status_label.setText(f"{sign}  {status.text}")
        self.status_label.setStyleSheet(
            f"color: {colour}; background: {back}; border-radius: 5px; padding: 8px; font-weight: bold;")

    # ---- pointing at the control ----
    def _target(self):
        """(widget, part of it) the step is about: the tab to click first."""
        if not self.on_tab(self.step.tab):
            bar = self.tabs.tabBar()
            k = next((i for i in range(bar.count()) if bar.tabText(i) == self.step.tab), -1)
            return bar, bar.tabRect(k)
        spot = self.step.point_at
        if callable(spot):
            return spot(self.win), None
        widget = self.win
        for name in spot.split(".") if spot else ():
            widget = getattr(widget, name)
        return (widget if spot else None), None

    def _outline(self):
        self.ring.around(*self._target())

    def _show_target(self):
        """Scroll the control into view, once: from then on the person scrolls."""
        if not self._open:
            return
        widget, _ = self._target()
        p = widget.parentWidget() if widget is not None else None
        while p is not None and not isinstance(p, QtWidgets.QScrollArea):
            p = p.parentWidget()
        if p is not None:
            QtCore.QTimer.singleShot(0, lambda: (p.ensureWidgetVisible(widget, 0, 30),
                                                 p.horizontalScrollBar().setValue(0)))
        self._outline()

    def _fill_menu(self):
        self.menu.clear()
        for k, step in enumerate(STEPS):
            a = self.menu.addAction(f"{'✓' if step.id in self.done else '    '}  {k + 1}. {step.title}")
            a.triggered.connect(lambda _c, k=k: self.go(k))
            if k == self.at:
                f = QtGui.QFont(a.font())
                f.setBold(True)
                a.setFont(f)
        self.menu.addSeparator()
        self.menu.addAction("Start again from the beginning").triggered.connect(lambda _c: self.restart())

    # ---- the foot pedal ----
    def takes_pedal(self):
        """True while the pedal practises in the tutorial instead of recording."""
        takes = getattr(self.extra, "takes_pedal", None)
        return self._open and takes is not None and takes()
