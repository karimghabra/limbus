"""Small widgets the tutorial's panel and steps share."""
from PyQt5 import QtCore, QtGui, QtWidgets


GREY_TEXT = "#555555"
ACCENT = "#1565c0"
# kind of a step's status -> text colour, background, sign (the colours the
# Map tab uses for good and bad news)
STATUS_LOOK = {"done": ("#1e7b34", "#e6f4ea", "✓"),
               "wait": ("#444444", "#eceff1", "○"),
               "problem": ("#b35000", "#fdf0e2", "!")}


def note_label(text):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {GREY_TEXT}; font-size: 11px;")
    return label


class HoldButton(QtWidgets.QPushButton):
    """A button that is held: the mouse leaving it does not let it go."""

    def mouseMoveEvent(self, event):
        event.accept()


class Fold(QtWidgets.QWidget):
    """A question; a click shows its answer."""

    def __init__(self, question, answer):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.button = QtWidgets.QToolButton()
        self.button.setText(question)
        self.button.setCheckable(True)
        self.button.setAutoRaise(True)
        self.button.setArrowType(QtCore.Qt.RightArrow)
        self.button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.button.setMinimumWidth(40)     # never wider than the panel
        lay.addWidget(self.button)
        self.answer = QtWidgets.QLabel(answer)
        self.answer.setWordWrap(True)
        self.answer.setContentsMargins(20, 0, 0, 6)
        self.answer.setVisible(False)
        lay.addWidget(self.answer)
        self.button.toggled.connect(self._toggled)

    def _toggled(self, on):
        self.button.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
        self.answer.setVisible(on)


class PracticeFocus(QtWidgets.QWidget):
    """The focus wheel of the practice picture; not shown with a real camera."""

    def __init__(self, tour):
        super().__init__()
        self.tour = tour
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QtWidgets.QLabel("<b>Practice focus</b>"))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setAccessibleName("Practice focus")
        self.slider.valueChanged.connect(self._turned)
        lay.addWidget(self.slider)
        self.tick()

    def _turned(self, value):
        if self.tour.practice.camera is not None:
            self.tour.practice.camera.focus = value

    def tick(self):
        self.setVisible(self.tour.practice.showing)
        camera = self.tour.practice.camera
        if camera is not None and not self.slider.isSliderDown():
            self.slider.blockSignals(True)
            self.slider.setValue(int(camera.focus))
            self.slider.blockSignals(False)

    def leaving(self):
        pass


class Ring(QtWidgets.QWidget):
    """An outline around the control a step is about. It lies over the
    window, lets every click through, and follows the control as the panel
    scrolls or the window is resized."""
    GAP, WIDTH = 3, 3

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.hide()

    def around(self, widget, rect=None):
        """Outline `widget` (or `rect` of it), None: nothing."""
        area = self._shown_part(widget, rect) if widget is not None else None
        if area is None:
            self.hide()
            return
        m = self.GAP + self.WIDTH
        area = area.adjusted(-m, -m, m, m) & self.win.rect()
        if area != self.geometry():
            self.setGeometry(area)
        if not self.isVisible():
            self.show()
            self.raise_()

    def _shown_part(self, w, rect):
        if not w.isVisible():
            return None
        rect = rect or w.rect()
        area = QtCore.QRect(w.mapTo(self.win, rect.topLeft()), rect.size())
        p = w.parentWidget()
        while p is not None and p is not self.win:
            area &= QtCore.QRect(p.mapTo(self.win, QtCore.QPoint(0, 0)), p.size())
            p = p.parentWidget()
        return area if area.width() > 4 and area.height() > 4 else None

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(ACCENT), self.WIDTH))
        half = self.WIDTH / 2
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(half, half, -half, -half), 6, 6)
