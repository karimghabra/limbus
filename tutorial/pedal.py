"""The foot pedal step: a light that follows the pedal, a timed practice hold,
and adding a pedal of a model LIMBUS does not know.

The pedal is recognised by its USB ID (foot_pedal.py). To add an unknown one,
the person presses the pedal, then the space bar of their keyboard. Only a USB
device that is not that keyboard is added: a keyboard taken for a pedal would
start recordings and lose its letters in LIMBUS.
"""
import time

from PyQt5 import QtCore, QtWidgets

from foot_pedal import usb_id

from .widgets import HoldButton, note_label

ENOUGH_S = 1.5              # a practice hold this long counts
VK_SPACE = 0x20
LAMP_OFF = ("background: #d7dade; color: #444444; border: 1px solid #b4b9bf;")
LAMP_ON = ("background: #2e7d32; color: white; border: 1px solid #1b5e20;")


class PedalTrainer(QtWidgets.QWidget):
    def __init__(self, tour):
        super().__init__()
        self.tour = tour
        self.pedal = tour.win.pedal
        self.pressed_at = None      # when the current press began
        self.seen_press = False     # the first press and release are done
        self.last_s = None          # how long the last practice hold was
        self.finished = None        # the finished hold: "pedal" or "mouse"
        self.asking = None          # None | "pedal" | "keyboard": whose key is awaited
        self.candidate = None       # USB ID of the device taken for the pedal
        self.notice = None          # (text, is a problem) of the last attempt to add one

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.lamp = QtWidgets.QLabel()
        self.lamp.setAlignment(QtCore.Qt.AlignCenter)
        self.lamp.setMinimumHeight(52)
        lay.addWidget(self.lamp)
        self.mouse_btn = HoldButton("No pedal? Hold this button instead")
        self.mouse_btn.setToolTip("Stands in for the pedal: press and hold it with the mouse")
        self.mouse_btn.pressed.connect(lambda: self._down("mouse"))
        self.mouse_btn.released.connect(lambda: self._up("mouse"))
        lay.addWidget(self.mouse_btn)
        self.add_btn = QtWidgets.QPushButton("My pedal is not found")
        self.add_btn.clicked.connect(self._ask_pedal)
        lay.addWidget(self.add_btn)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(lambda: self._stop_asking())
        lay.addWidget(self.cancel_btn)
        self.again_btn = QtWidgets.QPushButton("Practise again")
        self.again_btn.clicked.connect(self._again)
        lay.addWidget(self.again_btn)
        self.forget_btn = QtWidgets.QPushButton("Remove the pedal I added")
        self.forget_btn.setToolTip("LIMBUS then treats it as a keyboard again")
        self.forget_btn.clicked.connect(self._forget)
        lay.addWidget(self.forget_btn)
        self.ids = note_label("")
        lay.addWidget(self.ids)

        self.pedal.pressed.connect(self._pedal_down)
        self.pedal.released.connect(self._pedal_up)
        self.ask_timer = QtCore.QTimer(self)
        self.ask_timer.setSingleShot(True)
        self.ask_timer.timeout.connect(lambda: self._stop_asking(
            "No key came. The pedal may act as a mouse or a joystick. "
            "Set it to type a key with the pedal maker’s program, then try again.", True))
        self.tick()

    # ---- what the tour asks ----
    def takes_pedal(self):
        """The pedal practises here rather than records: until the exercise
        is done, and never while a recording runs."""
        return self.finished is None and not self.tour.win.map_tab.capturing()

    def state(self):
        """(done, what to say, is it a problem)"""
        if self.asking == "pedal":
            return False, "Press your pedal once now.", False
        if self.asking == "keyboard":
            return False, "Now press the space bar on your keyboard.", False
        if self.finished == "mouse":
            return True, (f"You held it for {self.last_s:.1f} seconds. A recording would be just as long. "
                          "A real pedal works the same way."), False
        if self.finished:
            return True, (f"You held it for {self.last_s:.1f} seconds. A recording would be just as long. "
                          "From now on, holding the pedal records."), False
        if self.pressed_at is not None:
            return False, ("Keep holding. Let go after about 3 seconds." if self.seen_press
                           else "The pedal is down. Now let go."), False
        if self.last_s is not None:
            return False, f"That was {self.last_s:.1f} seconds. Hold it for about 3 seconds.", False
        if self.seen_press:
            return False, "Good. Now hold it for about 3 seconds.", False
        if self.pedal.present:
            said = self.notice[0] + " " if self.notice and not self.notice[1] else ""
            return False, f"{said}Pedal found. Press it and keep it down.", False
        if self.notice:
            return False, *self.notice
        if not self.pedal.available:
            return False, "The foot pedal works on Windows only. You can practise with the button.", False
        if not self.pedal.listening:
            return False, "LIMBUS cannot listen for a pedal. Close LIMBUS and start it again.", True
        return False, "No pedal found yet. Plug it in.", False

    def tick(self):
        down = self.pressed_at is not None
        self.lamp.setText(f"PEDAL DOWN   {time.monotonic() - self.pressed_at:.1f} s" if down else "PEDAL UP")
        self.lamp.setStyleSheet("font-size: 15px; font-weight: bold; border-radius: 6px;"
                                + (LAMP_ON if down else LAMP_OFF))
        here, asking = self.pedal.present, self.asking is not None
        self.mouse_btn.setVisible((not here and not asking and self.finished is None) or self.mouse_btn.isDown())
        self.add_btn.setVisible(not here and not asking and self.finished is None and self.pedal.listening)
        self.cancel_btn.setVisible(asking)
        self.again_btn.setVisible(self.finished is not None)
        self.forget_btn.setVisible(bool(self.pedal.models) and not asking)
        self.ids.setText(f"Added: {', '.join(self.pedal.models)}" if self.pedal.models else "")
        self.ids.setVisible(bool(self.pedal.models))

    def leaving(self):
        """The step is left, or the tutorial closed."""
        self._stop_asking()
        self.pressed_at = None
        self.pedal.pressed.disconnect(self._pedal_down)
        self.pedal.released.disconnect(self._pedal_up)

    # ---- press and hold ----
    def _active(self):
        return self.tour.extra is self and self.tour.is_open()

    def _pedal_down(self):
        if self._active() and self.takes_pedal():
            self._down("pedal")

    def _pedal_up(self):
        if self._active():
            self._up("pedal")

    def _down(self, how):
        if self.pressed_at is None and self.finished is None:
            self.pressed_at, self.how = time.monotonic(), how
            self.tick()

    def _up(self, how):
        if self.pressed_at is None or how != self.how:
            return
        held, self.pressed_at = time.monotonic() - self.pressed_at, None
        if not self.seen_press:
            self.seen_press = True
        else:
            self.last_s = held
            if held >= ENOUGH_S:
                self.finished = how
        self.tick()

    def _again(self):
        self.finished = self.last_s = self.notice = None
        self.seen_press = False
        self.tick()

    # ---- a model LIMBUS does not know ----
    def _ask_pedal(self):
        self.asking, self.candidate, self.notice = "pedal", None, None
        self.pedal.watch_keys(self._key)
        self.ask_timer.start(20000)
        self.tick()

    def _stop_asking(self, text=None, problem=False):
        self.ask_timer.stop()
        if self.asking is not None:
            self.asking = None
            self.pedal.watch_keys(None)
        self.notice = (text, problem) if text else None
        self.tick()

    def _key(self, device, vkey):
        """A key was pressed on some device while a pedal is being added."""
        if self.asking is None or not self.tour.win.isActiveWindow():
            return                  # typing in another program
        ids = usb_id(device)
        if self.asking == "pedal":
            if ids is None:
                self._stop_asking("That key came from a keyboard, not from a USB pedal. "
                                  "Try again and press the pedal.", True)
                return
            self.candidate, self.asking = ids, "keyboard"
            self.ask_timer.start(20000)
        elif vkey == VK_SPACE:
            if ids == self.candidate:
                self._stop_asking("The pedal and the keyboard look the same to LIMBUS, so the pedal was not added. "
                                  "Try again: first the pedal, then the keyboard’s space bar.", True)
                return
            self._remember((*self.pedal.models, self.candidate))
            self._stop_asking("Your pedal was added.")
        self.tick()

    def _forget(self):
        self._remember(())
        self._again()
        self._stop_asking("The pedal was removed.")

    def _remember(self, models):
        self.pedal.set_models(models)
        self.tour.settings().setValue("pedal/models", ",".join(self.pedal.models))
