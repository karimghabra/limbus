"""The recorder's patient sessions and its Map tab: the session vessel map
(limbusmap, limbusmap/README.md) run and shown inside the app.

    session    a folder of its own for one patient's bursts (inside the
               recordings folder); the recorder saves into it while it is set
    quick map  after each burst of a session: `python -m limbusmap SESSION
               --quick BURST` in a process of its own, at the lowest
               priority, suspended while the camera captures; its coverage
               map and rough mosaic are shown as soon as it finishes, with
               the burst outlined and an island or an unusable burst said in
               plain words
    full map   `python -m limbusmap SESSION [--video]` from the Map tab, with
               its log, a cancel button (a run that is stopped continues
               where it stopped next time), and a viewer of what it wrote:
               the mosaic at full resolution with the network and the
               coverage as layers, the vessel table (vessels.csv) and
               per-vessel stretches (stretches.csv) linked to the map, the
               statistics of the map (network.json) and of each burst
               (bursts/<burst>/stats/), and each burst's annotated playback
    bursts     one burst (or a few) processed without a map, with every
               step kept (`--no-map --keep-steps`), for the Review tab's
               vessel network and the Analysis tab: queued here, behind a
               quick map, so that one analysis runs at a time

Everything shown is read from the files limbusmap writes; nothing of the
analysis runs in the recorder's own process.
"""
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UM_PER_PX = 3.26
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# what `python -m limbusmap` imports, its preprocessing notebook included
MAP_MODULES = ("limbusmap.session", "numpy", "scipy", "skimage", "cv2", "matplotlib", "PIL",
               "networkx", "marimo", "IPython", "imageio_ffmpeg", "psutil")
QUICK_THREADS = 2
FULL_THREADS = max(2, min(6, (os.cpu_count() or 4) // 2))
POLL_MS = 100            # how often a running job is checked against the camera
NAN = float("nan")

GOOD, WARN, BAD, INFO = "#1e7b34", "#b35000", "#b3261e", "#444444"


def settings():
    """the recorder's own settings file (camera_recorder.app_settings)"""
    return QtCore.QSettings(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                            "LIMBUS", "recorder")


def short(name):
    """a burst's name as limbusmap writes it: the folder name without burst_"""
    name = os.path.basename(os.path.normpath(name))
    return name[len("burst_"):] if name.startswith("burst_") else name


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return NAN


def truthy(value):
    return str(value).strip().lower() == "true"


def fmt(value, spec="{:.0f}", unit="", none="-"):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return none
    return spec.format(value) + (f" {unit}" if unit else "")


def read_csv(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def open_path(path):
    """a file in its default program, a folder in the file manager"""
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))


# ---- the analysis environment ---------------------------------------------------

def console_python(python):
    """python.exe for pythonw.exe: the one to run pip with"""
    d, b = os.path.split(python)
    if b.lower() == "pythonw.exe" and os.path.isfile(os.path.join(d, "python.exe")):
        return os.path.join(d, "python.exe")
    return python


PROBE = r"""
import importlib, sys
missing = []
for m in sys.argv[1:]:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(m)
print("MISSING " + " ".join(missing) if missing else "OK", flush=True)
"""


def environment_problem(python, installed, flags=()):
    """None when `python -m limbusmap` can run; else (what is wrong, the exact
    fix), in words for the person at the recorder"""
    have_code = all(os.path.isfile(os.path.join(APP_DIR, *p.split("/")))
                    for p in ("limbusmap/__main__.py", "notebooks/foundation.py"))
    if not have_code:
        return ("This copy of LIMBUS has no vessel-map package (limbusmap).",
                "Install the latest LIMBUS: its installer includes the map." if installed
                else f"Update this checkout to the latest version (git pull in {APP_DIR}).")
    env = dict(os.environ, PYTHONPATH=APP_DIR, PYTHONIOENCODING="utf-8")
    try:
        out = subprocess.run([python, *flags, "-c", PROBE, *MAP_MODULES], cwd=APP_DIR, env=env,
                             capture_output=True, text=True, timeout=180,
                             creationflags=NO_WINDOW | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        line = (out.stdout.strip().splitlines() or [""])[-1]
    except (OSError, subprocess.SubprocessError) as exc:
        line = f"MISSING (could not start {python}: {exc})"
    if line == "OK":
        return None
    missing = line[len("MISSING "):] if line.startswith("MISSING") else line or "?"
    req = os.path.join(APP_DIR, "requirements-limbusmap.txt")
    fix = ("Reinstall LIMBUS with the latest installer: it brings the map's packages." if installed
           else f'"{console_python(python)}" -m pip install -r "{req}"')
    return (f"The vessel map's packages are missing from {python}: {missing}.", fix)


# ---- processes ------------------------------------------------------------------

def _tree(pid):
    try:
        import psutil
    except ImportError:
        return []
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return []


def lower_priority(pid):
    """the lowest priority there is, inherited by every process it starts: the
    camera, the preview and the writers always come first"""
    try:
        import psutil
        p = psutil.Process(pid)
        p.nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
        return True
    except ImportError:
        if hasattr(os, "setpriority"):
            try:
                os.setpriority(os.PRIO_PROCESS, pid, 19)
                return True
            except OSError:
                pass
    except Exception:
        pass
    return False


def suspend_tree(pid, on):
    """suspend (or resume) a process and every process under it; the parent
    first, so it cannot start another while its children are stopped"""
    procs = _tree(pid)
    for p in (procs if on else reversed(procs)):
        try:
            p.suspend() if on else p.resume()
        except Exception:
            pass
    return bool(procs)


def kill_tree(pid):
    """the whole tree frozen first (the parent first), then killed: limbusmap
    never sees one of its steps die and records that as the step's result"""
    if not pid:
        return
    suspend_tree(pid, True)
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       creationflags=NO_WINDOW)
    for p in _tree(pid):
        try:
            p.kill()
        except Exception:
            pass


class MapJob(QtCore.QObject):
    """One `python -m limbusmap ...` run in a process of its own."""
    line = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal(int)

    def __init__(self, kind, args, python, flags, parent=None, burst=None):
        super().__init__(parent)
        self.kind, self.args, self.burst = kind, args, burst
        self.python, self.flags = python, list(flags)
        self.proc = None
        self.paused = False             # while the camera captures
        self.held = False               # while a quick map runs
        self.suspended = False
        self.paused_s = 0.0
        self._paused_at = None
        self.t_start = None
        self.cancelled = False
        self.tail = []

    def start(self):
        proc = QtCore.QProcess(self)
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", APP_DIR)
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("MPLBACKEND", "Agg")
        if "-s" in self.flags:
            env.insert("PYTHONNOUSERSITE", "1")      # limbusmap's own steps, too
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(APP_DIR)
        proc.readyReadStandardOutput.connect(self._read)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._error)
        self.proc = proc
        self.t_start = time.time()
        proc.start(self.python, self.flags + ["-u", "-m", "limbusmap"] + self.args)
        if proc.waitForStarted(10000):
            lower_priority(int(proc.processId()))

    def running(self):
        return self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning

    def pid(self):
        return int(self.proc.processId() or 0) if self.proc is not None else 0

    def _set(self, reason, on):
        """suspended while paused or held: one reason ending leaves the other"""
        if getattr(self, reason) == on or not self.running():
            return False
        want = on or (self.held if reason == "paused" else self.paused)
        if want != self.suspended:
            if not suspend_tree(self.pid(), want):
                return False
            self.suspended = want
        setattr(self, reason, on)
        return True

    def pause(self, on):
        if self._set("paused", on):
            if on:
                self._paused_at = time.time()
            elif self._paused_at:
                self.paused_s += time.time() - self._paused_at
                self._paused_at = None

    def hold(self, on):
        self._set("held", on)

    def cancel(self):
        if not self.running():
            return
        self.cancelled = True
        kill_tree(self.pid())
        self.proc.kill()
        self.proc.waitForFinished(5000)

    def _read(self):
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for ln in text.splitlines():
            if ln.strip():
                self.tail = (self.tail + [ln])[-40:]
                self.line.emit(ln)

    def _finished(self, code, _status):
        self._read()
        self.done.emit(-1 if self.cancelled else int(code))

    def _error(self, err):
        if err == QtCore.QProcess.FailedToStart:
            self.tail.append(f"could not start {self.python}")
            self.done.emit(-2)


# ---- the map viewer -------------------------------------------------------------

class MapView(QtWidgets.QGraphicsView):
    """The mosaic at full resolution, with the network and the coverage as
    layers: wheel to zoom (about the pointer), drag to pan, click a vessel to
    select it, double-click to fit."""
    clicked = QtCore.pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QtGui.QColor("#202020"))
        self.setMinimumSize(320, 240)
        self.layers = {}
        self.sel = None
        self._press = None
        self._fitted = False

    def clear(self):
        self.scene().clear()
        self.layers = {}
        self.sel = None
        self._fitted = False

    def add_layer(self, name, pixmap, scale=1.0, offset=(0.0, 0.0), opacity=1.0, z=0):
        item = QtWidgets.QGraphicsPixmapItem(pixmap)
        item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        item.setScale(scale)
        item.setOffset(*offset)
        item.setOpacity(opacity)
        item.setZValue(z)
        self.scene().addItem(item)
        self.layers[name] = item
        return item

    def show_layer(self, name, on):
        if name in self.layers:
            self.layers[name].setVisible(on)

    def highlight(self, polylines, color="#ffe000"):
        """draw these polylines (map px) over everything, or nothing"""
        if self.sel is not None:
            self.scene().removeItem(self.sel)
            self.sel = None
        if not polylines:
            return
        path = QtGui.QPainterPath()
        for P in polylines:
            if len(P) < 2:
                continue
            path.moveTo(*P[0])
            for x, y in P[1:]:
                path.lineTo(x, y)
        pen = QtGui.QPen(QtGui.QColor(color), 5)
        pen.setCosmetic(True)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        self.sel = self.scene().addPath(path, pen)
        self.sel.setZValue(10)

    def outline(self, rect, color="#ff3030"):
        if rect is None:
            return
        pen = QtGui.QPen(QtGui.QColor(color), 3)
        pen.setCosmetic(True)
        item = self.scene().addRect(QtCore.QRectF(*rect), pen)
        item.setZValue(9)
        self.layers["outline"] = item

    def fit(self):
        base = self.layers.get("base")
        if base is not None:
            self.fitInView(base.sceneBoundingRect(), QtCore.Qt.KeepAspectRatio)
            self._fitted = True

    def zoom(self):
        return self.transform().m11()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        f = 1.25 ** steps
        z = self.zoom()
        f = min(max(f, 0.02 / z), 16.0 / z)
        self.scale(f, f)

    def mousePressEvent(self, event):
        self._press = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self._press is not None and (event.pos() - self._press).manhattanLength() < 5 \
                and event.button() == QtCore.Qt.LeftButton:
            p = self.mapToScene(event.pos())
            self.clicked.emit(p.x(), p.y())
        self._press = None

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._fitted:
            self.fit()


# ---- small charts ---------------------------------------------------------------

class Histogram(QtWidgets.QWidget):
    """Bars of one quantity, optionally in two stacked groups (for example
    reportable and provisional speeds), with its median."""

    def __init__(self, title, unit, parent=None):
        super().__init__(parent)
        self.title, self.unit = title, unit
        self.series = []
        self.setMinimumHeight(120)

    def set_data(self, series, bins=16, lo=None, hi=None):
        """series: [(label, colour, values)]"""
        vals = [np.asarray([v for v in s[2] if math.isfinite(v)], float) for s in series]
        allv = np.concatenate(vals) if vals else np.zeros(0)
        self.series, self.edges, self.median = [], None, NAN
        if allv.size:
            lo = float(np.min(allv)) if lo is None else lo
            hi = float(np.max(allv)) if hi is None else hi
            if hi <= lo:
                hi = lo + 1.0
            self.edges = np.linspace(lo, hi, bins + 1)
            self.median = float(np.median(allv))
            for (label, colour, _), v in zip(series, vals):
                self.series.append((label, colour, np.histogram(np.clip(v, lo, hi), self.edges)[0], v.size))
        self.update()

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QtGui.QColor("white"))
        p.setPen(QtGui.QColor("#222222"))
        fm = p.fontMetrics()
        p.drawText(6, fm.ascent() + 2, self.title + (f"  (median {self.median:.3g} {self.unit})".replace(" )", ")")
                                                      if self.series and math.isfinite(self.median) else ""))
        if not self.series:
            p.setPen(QtGui.QColor("#888888"))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "no values")
            return
        top, bottom, left, right = fm.height() * 2 + 12, h - fm.height() - 6, 8, w - 8
        counts = np.sum([c for _, _, c, _ in self.series], axis=0)
        cmax = max(int(counts.max()), 1)
        nb = len(counts)
        bw = (right - left) / nb
        base = np.zeros(nb)
        for _label, colour, c, _n in self.series:
            p.setBrush(QtGui.QColor(colour))
            p.setPen(QtCore.Qt.NoPen)
            for i in range(nb):
                if c[i]:
                    y0 = bottom - (base[i] + c[i]) / cmax * (bottom - top)
                    y1 = bottom - base[i] / cmax * (bottom - top)
                    p.drawRect(QtCore.QRectF(left + i * bw + 1, y0, bw - 2, y1 - y0))
            base = base + c
        p.setPen(QtGui.QColor("#666666"))
        p.drawLine(left, bottom, right, bottom)
        lo, hi = self.edges[0], self.edges[-1]
        p.drawText(left, h - 4, fmt(lo, "{:.3g}"))
        t = f"{fmt(hi, '{:.3g}')} {self.unit}"
        p.drawText(right - fm.width(t), h - 4, t)
        if math.isfinite(self.median):
            x = left + (self.median - lo) / (hi - lo) * (right - left)
            p.setPen(QtGui.QPen(QtGui.QColor("#d02020"), 1, QtCore.Qt.DashLine))
            p.drawLine(int(x), top, int(x), bottom)
        # the legend: label (count) per group, on its own line
        x = w - 8
        for label, colour, _c, n in reversed(self.series):
            t = f"{label} {n}"
            x -= fm.width(t) + 18
            p.setBrush(QtGui.QColor(colour))
            p.setPen(QtCore.Qt.NoPen)
            p.drawRect(x, fm.height() + 6, 10, 10)
            p.setPen(QtGui.QColor("#222222"))
            p.drawText(x + 13, fm.height() + fm.ascent() + 4, t)


class Rose(QtWidgets.QWidget):
    """Flow directions as a rose of 12 sectors (0° = right, counter-clockwise,
    as limbusmap writes them; image y points down)."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.title = title
        self.counts = np.zeros(12)
        self.setMinimumSize(140, 180)

    def set_data(self, degrees):
        d = np.asarray([v for v in degrees if math.isfinite(v)], float) % 360.0
        self.counts = np.histogram(d, np.linspace(0, 360, 13))[0]
        self.n = d.size
        self.update()

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor("white"))
        fm = p.fontMetrics()
        p.setPen(QtGui.QColor("#222222"))
        p.drawText(6, fm.ascent() + 2, f"{self.title} ({getattr(self, 'n', 0)})")
        cx, cy = self.width() / 2, (self.height() + fm.height()) / 2
        r = min(self.width(), self.height() - fm.height()) / 2 - 8
        p.setPen(QtGui.QColor("#cccccc"))
        p.drawEllipse(QtCore.QPointF(cx, cy), r, r)
        cmax = max(int(self.counts.max()), 1)
        p.setBrush(QtGui.QColor("#3b7dd8"))
        p.setPen(QtGui.QColor("#1f4f99"))
        for i, c in enumerate(self.counts):
            if not c:
                continue
            rr = r * math.sqrt(c / cmax)
            # Qt angles: counter-clockwise from 3 o'clock, in 1/16 degree
            p.drawPie(QtCore.QRectF(cx - rr, cy - rr, 2 * rr, 2 * rr), int(i * 30 * 16), int(30 * 16))


class AlongChart(QtWidgets.QWidget):
    """Speed and diameter of each stretch of one vessel, in their order along
    it (from the end nearest the vessel's first point)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self.setMinimumHeight(110)

    def set_rows(self, rows):
        """rows: [(length_mm, speed_um_s, d_um, reportable)] in order"""
        self.rows = rows
        self.update()

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("white"))
        fm = p.fontMetrics()
        p.setPen(QtGui.QColor("#222222"))
        p.drawText(6, fm.ascent() + 2, "along the vessel: speed (bars), diameter (line)")
        if not self.rows:
            return
        top, bottom, left, right = fm.height() + 8, self.height() - fm.height() - 4, 6, self.width() - 6
        L = np.array([r[0] for r in self.rows], float)
        L = np.where(np.isfinite(L) & (L > 0), L, 0.01)
        x = left + np.concatenate([[0], np.cumsum(L)]) / L.sum() * (right - left)
        sp = np.array([r[1] for r in self.rows], float)
        d = np.array([r[2] for r in self.rows], float)
        smax = np.nanmax(sp) if np.isfinite(sp).any() else NAN
        dmax = np.nanmax(d) if np.isfinite(d).any() else NAN
        for i, r in enumerate(self.rows):
            if math.isfinite(sp[i]):
                y = bottom - sp[i] / smax * (bottom - top)
                p.fillRect(QtCore.QRectF(x[i] + 1, y, x[i + 1] - x[i] - 2, bottom - y),
                           QtGui.QColor("#3b7dd8" if r[3] else "#9db8e0"))
            else:
                p.fillRect(QtCore.QRectF(x[i] + 1, bottom - 4, x[i + 1] - x[i] - 2, 4), QtGui.QColor("#bbbbbb"))
        p.setPen(QtGui.QPen(QtGui.QColor("#e07000"), 2))
        for i in range(len(self.rows)):
            if math.isfinite(d[i]):
                y = bottom - d[i] / dmax * (bottom - top)
                p.drawLine(QtCore.QPointF(x[i], y), QtCore.QPointF(x[i + 1], y))
        p.setPen(QtGui.QColor("#444444"))
        p.drawText(left, self.height() - 3, f"0 - {L.sum():.2f} mm")
        t = f"max {fmt(smax, '{:.0f}')} µm/s, {fmt(dmax, '{:.0f}')} µm"
        p.drawText(right - fm.width(t), self.height() - 3, t)


# ---- in-app playback ------------------------------------------------------------

class PlaybackDialog(QtWidgets.QDialog):
    """A burst's annotated playback (limbusmap --video), decoded with OpenCV."""

    def __init__(self, path, parent=None):
        super().__init__(parent)
        import cv2
        self.cv2 = cv2
        self.setWindowTitle(os.path.basename(path))
        self.cap = cv2.VideoCapture(path)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.view = QtWidgets.QLabel("cannot read this video" if not self.cap.isOpened() else "")
        self.view.setAlignment(QtCore.Qt.AlignCenter)
        self.view.setMinimumSize(480, 200)
        self.view.setStyleSheet("background: #111; color: #ddd;")
        self.view.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, max(self.n - 1, 0))
        self.slider.sliderMoved.connect(self._seek)
        self.play_btn = QtWidgets.QPushButton("Pause")
        self.play_btn.clicked.connect(self._toggle)
        ext = QtWidgets.QPushButton("Open in the system player")
        ext.clicked.connect(lambda: open_path(path))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.play_btn)
        row.addWidget(self.slider, 1)
        row.addWidget(ext)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addLayout(row)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._next)
        self.timer.start(int(1000 / max(fps, 1.0)))
        self.resize(1000, 520)
        self._img = None

    def _show(self, frame):
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self.view.setPixmap(QtGui.QPixmap.fromImage(self._img).scaled(
            self.view.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def _next(self):
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)      # loop
            ok, frame = self.cap.read()
            if not ok:
                self.timer.stop()
                return
        self.slider.setValue(int(self.cap.get(self.cv2.CAP_PROP_POS_FRAMES)) - 1)
        self._show(frame)

    def _seek(self, k):
        self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = self.cap.read()
        if ok:
            self._show(frame)

    def _toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("Play")
        else:
            self.timer.start()
            self.play_btn.setText("Pause")

    def done(self, r):
        self.timer.stop()
        self.cap.release()
        super().done(r)


# ---- the patient session (on the Camera tab) ------------------------------------

class SessionBox(QtWidgets.QGroupBox):
    """Where a patient's bursts go, and the quick map after each one."""

    def __init__(self, tab):
        super().__init__("Patient session")
        self.tab = tab
        self.main = tab.main
        self.root = None            # the recordings folder the session lives in
        self.session = None
        lay = QtWidgets.QVBoxLayout(self)
        self.name_label = QtWidgets.QLabel("none: captures go to the folder below")
        self.name_label.setWordWrap(True)
        lay.addWidget(self.name_label)
        row = QtWidgets.QHBoxLayout()
        self.new_btn = QtWidgets.QPushButton("New…")
        self.new_btn.setToolTip("Start a session: a folder of its own for this patient's bursts")
        self.new_btn.clicked.connect(self.new_session)
        self.open_btn = QtWidgets.QPushButton("Continue…")
        self.open_btn.setToolTip("Continue an earlier session: choose its folder")
        self.open_btn.clicked.connect(self.open_session)
        self.end_btn = QtWidgets.QPushButton("End")
        self.end_btn.setToolTip("End the session: captures go to the recordings folder again")
        self.end_btn.clicked.connect(self.end_session)
        for b in (self.new_btn, self.open_btn, self.end_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self.quick_check = QtWidgets.QCheckBox("Quick map after each burst")
        self.quick_check.setToolTip(
            "After each burst of the session, place it on the map so far (in the\n"
            "background, paused while the camera captures) and say whether it\n"
            "overlaps the earlier fields")
        self.quick_check.setChecked(settings().value("map/quick_after_burst", True, type=bool))
        self.quick_check.toggled.connect(lambda on: settings().setValue("map/quick_after_burst", on))
        lay.addWidget(self.quick_check)
        self.result = QtWidgets.QLabel("")
        self.result.setWordWrap(True)
        self.result.setStyleSheet("font-size: 11px;")
        lay.addWidget(self.result)
        self.thumb = QtWidgets.QLabel()
        self.thumb.setAlignment(QtCore.Qt.AlignCenter)
        self.thumb.setCursor(QtCore.Qt.PointingHandCursor)
        self.thumb.setToolTip("The coverage so far: click to open the Map tab")
        self.thumb.mousePressEvent = lambda _e: self.main.tabs.setCurrentWidget(self.tab)
        self.thumb.hide()
        lay.addWidget(self.thumb)
        self._sync()

    def active(self):
        """the session folder, while captures still go there"""
        if self.session and os.path.normcase(os.path.abspath(self.main.output_dir)) \
                != os.path.normcase(os.path.abspath(self.session)):
            # the Save-to folder was changed by hand: that ends the session
            self.session = None
            self._sync()
            self.tab.session_changed()
        return self.session

    def _set_output(self, path):
        self.main.output_dir = path
        self.main.out_edit.setText(path)
        self.main.review.refresh()

    def _sync(self):
        on = bool(self.session)
        self.name_label.setText(f"<b>{os.path.basename(self.session)}</b>" if on
                                else "none: captures go to the folder below")
        self.end_btn.setEnabled(on)
        self.quick_check.setEnabled(on)
        if not on:
            self.result.setText("")
            self.thumb.hide()

    def _busy(self):
        if self.tab.capturing():
            QtWidgets.QMessageBox.information(self, "Capturing", "Wait for the capture to finish.")
            return True
        return False

    def new_session(self):
        if self._busy():
            return
        root = self.root if self.session else self.main.output_dir
        default = "session_" + datetime.now().strftime("%Y-%m-%d_%H-%M")
        name, ok = QtWidgets.QInputDialog.getText(
            self, "New patient session",
            f"A folder for this patient's bursts, inside\n{root}\n\nName (a patient code, not a name):",
            text=default)
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip()).strip(". ")
        if not ok or not name:
            return
        path = os.path.join(root, name)
        if os.path.isdir(path) and os.listdir(path):
            if QtWidgets.QMessageBox.question(
                    self, "Folder exists", f"{path} already holds files. Continue that session?") \
                    != QtWidgets.QMessageBox.Yes:
                return
        os.makedirs(path, exist_ok=True)
        self.start(path, root)

    def open_session(self):
        if self._busy():
            return
        root = self.root if self.session else self.main.output_dir
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Continue a session: its folder", root)
        if path:
            self.start(path, os.path.dirname(os.path.abspath(path)))

    def start(self, path, root):
        self.root, self.session = root, os.path.abspath(path)
        self._set_output(self.session)
        self._sync()
        self.tab.session_changed()

    def end_session(self):
        if not self.session or self._busy():
            return
        root, self.session = self.root, None
        self._set_output(root)
        self._sync()
        self.tab.session_changed()

    def show_result(self, text, colour, coverage=None):
        self.result.setStyleSheet(f"font-size: 11px; color: {colour};")
        self.result.setText(text)
        if coverage and os.path.isfile(coverage):
            pix = QtGui.QPixmap(coverage)
            if not pix.isNull():
                self.thumb.setPixmap(pix.scaledToWidth(min(300, max(self.width() - 30, 120)),
                                                       QtCore.Qt.SmoothTransformation))
                self.thumb.show()
                return
        self.thumb.hide()


# ---- the Map tab ----------------------------------------------------------------

VESSEL_TABLE = (("vessel", "vessel", "{:.0f}"), ("length_mm", "length mm", "{:.3f}"),
                ("d_um", "diameter µm", "{:.1f}"), ("d_class", "class", None),
                ("speed_um_s", "speed µm/s", "{:.0f}"), ("direction_deg", "direction °", "{:.0f}"),
                ("tort_dm", "tortuosity", "{:.3f}"), ("flags", "flags", None))
SPEED_COL, PROV_COL = "#3b7dd8", "#f0a040"
CLASS_COLOURS = {"measured": "#2f8f4e", "provisional": "#f0a040", "unresolved": "#9a9a9a", "unknown": "#cccccc"}


def vessel_flags(r):
    """a vessel's flags, in words"""
    out = []
    if truthy(r.get("speed_provisional")):
        out.append("speed provisional" if math.isfinite(num(r.get("speed_um_s"))) else "no reportable speed")
    if truthy(r.get("speed_near_limit")):
        out.append("speed near the limit (a lower bound)")
    if truthy(r.get("diameter_provisional")):
        out.append("diameter provisional")
    if truthy(r.get("across_seam")):
        out.append("joined across a seam")
    if truthy(r.get("touches_border")):
        out.append("continues outside the field")
    return out


class NumItem(QtGui.QStandardItem):
    """a table cell that sorts by its number (empty cells last)"""

    def __init__(self, text, value):
        super().__init__(text)
        self.value = value
        self.setEditable(False)

    def __lt__(self, other):
        a, b = self.value, getattr(other, "value", NAN)
        if isinstance(a, str) or isinstance(b, str):
            return str(a) < str(b)
        desc = getattr(self.model(), "descending", False)
        if not math.isfinite(a):
            return desc and math.isfinite(b)
        if not math.isfinite(b):
            return not desc
        return a < b


class TableModel(QtGui.QStandardItemModel):
    """remembers the order it is sorted in: empty cells stay last either way"""
    descending = False

    def sort(self, column, order=QtCore.Qt.AscendingOrder):
        self.descending = order == QtCore.Qt.DescendingOrder
        super().sort(column, order)


class MapTab(QtWidgets.QWidget):
    bursts_line = QtCore.pyqtSignal(str)                # a line of a running burst job's log
    bursts_done = QtCore.pyqtSignal(str, list, int)     # folder, bursts, exit code (-1: cancelled)
    env_ready = QtCore.pyqtSignal()                     # the check of the map's packages is done (env says how)

    def __init__(self, main, installed=False, child_flags=(), parent=None):
        super().__init__(parent)
        self.main = main
        self.installed = installed
        self.child_flags = list(child_flags)
        self.python = sys.executable
        self.env = "checking"           # "checking" | None (ready) | (what, fix)
        self.job = None
        self.pending_quick = None       # the newest burst waiting for a quick map
        self.held = None                # a full build or bursts job suspended while a quick map runs
        self.pending_bursts = []        # (folder, [burst names], redo) waiting to be processed with their steps
        self.folder = None              # the session folder the tab shows
        self.data = None                # what is loaded in the viewer
        self.selected = None
        self.session_box = SessionBox(self)
        self._build_ui()
        # checked in a thread of its own, handed over by the poll timer (a
        # signal from the thread could outlive a window that is closed early)
        self._env_result = []
        result, python, installed, flags = self._env_result, self.python, installed, self.child_flags
        threading.Thread(target=lambda: result.append(environment_problem(python, installed, flags)),
                         daemon=True).start()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(POLL_MS)
        self.session_changed()

    # ---- layout ----
    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        top = QtWidgets.QHBoxLayout()
        self.folder_label = QtWidgets.QLabel()
        self.folder_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        top.addWidget(self.folder_label, 1)
        self.choose_btn = QtWidgets.QPushButton("Choose session folder…")
        self.choose_btn.clicked.connect(self._choose_folder)
        top.addWidget(self.choose_btn)
        lay.addLayout(top)
        self.banner = QtWidgets.QLabel()
        self.banner.setWordWrap(True)
        self.banner.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.banner.hide()
        lay.addWidget(self.banner)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        lay.addWidget(split, 1)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.setMinimumWidth(150)
        self.view_combo.activated.connect(lambda _i: self._load_view())
        bar.addWidget(self.view_combo)
        self.net_check = QtWidgets.QCheckBox("Network")
        self.net_check.setChecked(True)
        self.net_check.toggled.connect(lambda on: self.mapview.show_layer("network", on))
        self.cov_check = QtWidgets.QCheckBox("Coverage")
        self.cov_check.toggled.connect(self._coverage_toggled)
        bar.addWidget(self.net_check)
        bar.addWidget(self.cov_check)
        fit = QtWidgets.QPushButton("Fit")
        fit.clicked.connect(lambda: self.mapview.fit())
        bar.addWidget(fit)
        bar.addStretch(1)
        self.view_note = QtWidgets.QLabel("")
        self.view_note.setStyleSheet("color: #666666;")
        bar.addWidget(self.view_note)
        ll.addLayout(bar)
        self.cov_legend = QtWidgets.QLabel()
        self.cov_legend.hide()
        ll.addWidget(self.cov_legend)
        self.mapview = MapView()
        self.mapview.clicked.connect(self._map_clicked)
        ll.addWidget(self.mapview, 1)
        split.addWidget(left)

        self.side = QtWidgets.QTabWidget()
        self.side.addTab(self._build_tab(), "Build")
        self.side.addTab(self._vessel_tab(), "Vessel")
        self.side.addTab(self._table_tab(), "Vessels")
        self.side.addTab(self._stats_tab(), "Statistics")
        self.side.addTab(self._bursts_tab(), "Bursts")
        split.addWidget(self.side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([640, 440])

    def _build_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.env_label = QtWidgets.QLabel("Checking the map's packages…")
        self.env_label.setWordWrap(True)
        self.env_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.env_label)
        row = QtWidgets.QHBoxLayout()
        self.quick_btn = QtWidgets.QPushButton("Quick look (newest burst)")
        self.quick_btn.setToolTip("Place the newest burst on the map so far: a minute or two")
        self.quick_btn.clicked.connect(lambda: self.request_quick(None))
        self.full_btn = QtWidgets.QPushButton("Build the full map")
        self.full_btn.setToolTip(
            "Every burst stabilised and fitted, registered together and merged:\n"
            "about 16 min per 20 s burst. A run that is cancelled continues\n"
            "where it stopped next time.")
        self.full_btn.clicked.connect(self.build_full)
        row.addWidget(self.quick_btn)
        row.addWidget(self.full_btn)
        lay.addLayout(row)
        self.video_check = QtWidgets.QCheckBox("with each burst's annotated playback (slower)")
        self.video_check.setToolTip("limbusmap --video: give it on the first build (a burst built\n"
                                    "without it has no stabilised frames left to play back)")
        self.video_check.setChecked(settings().value("map/video", False, type=bool))
        self.video_check.toggled.connect(lambda on: settings().setValue("map/video", on))
        lay.addWidget(self.video_check)
        self.steps_check = QtWidgets.QCheckBox("keep every step for the Analysis tab")
        self.steps_check.setToolTip("limbusmap --keep-steps: each burst's intermediate fields and graphs\n"
                                    "(about 10-40 MB per burst), shown step by step on the Analysis tab")
        self.steps_check.setChecked(settings().value("map/keep_steps", False, type=bool))
        self.steps_check.toggled.connect(lambda on: settings().setValue("map/keep_steps", on))
        lay.addWidget(self.steps_check)
        row = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setFormat("idle")
        self.progress.setValue(0)
        row.addWidget(self.progress, 1)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.cancel_btn)
        lay.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setStyleSheet("font-family: monospace; font-size: 11px;")
        lay.addWidget(self.log, 1)
        row = QtWidgets.QHBoxLayout()
        self.open_html = QtWidgets.QPushButton("map.html")
        self.open_html.setToolTip("The zoomable map in the web browser")
        self.open_html.clicked.connect(lambda: self._open_output("map.html"))
        self.open_dash = QtWidgets.QPushButton("Dashboard")
        self.open_dash.setToolTip("The statistics page (dashboard.png)")
        self.open_dash.clicked.connect(lambda: self._open_output("dashboard.png"))
        self.open_out = QtWidgets.QPushButton("Output folder")
        self.open_out.clicked.connect(lambda: self._open_output(""))
        for b in (self.open_html, self.open_dash, self.open_out):
            row.addWidget(b)
        lay.addLayout(row)
        return w

    def _vessel_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.vessel_title = QtWidgets.QLabel("Click a vessel on the map, or pick one in the Vessels table.")
        self.vessel_title.setWordWrap(True)
        lay.addWidget(self.vessel_title)
        self.vessel_form = QtWidgets.QFormLayout()
        lay.addLayout(self.vessel_form)
        self.along = AlongChart()
        lay.addWidget(self.along)
        self.stretch_table = QtWidgets.QTableWidget(0, 6)
        self.stretch_table.setHorizontalHeaderLabels(["burst", "length mm", "diameter µm", "speed µm/s", "direction °", "tortuosity"])
        self.stretch_table.verticalHeader().hide()
        self.stretch_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.stretch_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        lay.addWidget(QtWidgets.QLabel("Its stretches (one per burst it was seen in):"))
        lay.addWidget(self.stretch_table, 1)
        return w

    def _table_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.table_note = QtWidgets.QLabel("")
        self.table_note.setWordWrap(True)
        lay.addWidget(self.table_note)
        self.model = TableModel(0, len(VESSEL_TABLE))
        self.model.setHorizontalHeaderLabels([c[1] for c in VESSEL_TABLE])
        self.table = QtWidgets.QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.selectionModel().selectionChanged.connect(self._table_selected)
        lay.addWidget(self.table, 1)
        return w

    def _stats_tab(self):
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Statistics of"))
        self.scope_combo = QtWidgets.QComboBox()
        self.scope_combo.activated.connect(lambda _i: self._fill_stats())
        row.addWidget(self.scope_combo, 1)
        lay.addLayout(row)
        self.stats_form = QtWidgets.QFormLayout()
        lay.addLayout(self.stats_form)
        self.h_speed = Histogram("red-cell speed", "µm/s")
        self.h_diam = Histogram("diameter", "µm")
        self.h_tort = Histogram("tortuosity (arc / chord)", "")
        self.rose = Rose("flow direction")
        for c in (self.h_speed, self.h_diam, self.h_tort, self.rose):
            lay.addWidget(c)
        lay.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _bursts_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.burst_table = QtWidgets.QTableWidget(0, 5)
        self.burst_table.setHorizontalHeaderLabels(["#", "burst", "quick look", "full map", "vessels"])
        self.burst_table.verticalHeader().hide()
        self.burst_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.burst_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.burst_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.burst_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.burst_table.horizontalHeader().setStretchLastSection(True)
        self.burst_table.itemSelectionChanged.connect(self._burst_selected)
        lay.addWidget(self.burst_table, 1)
        self.burst_detail = QtWidgets.QLabel("")
        self.burst_detail.setWordWrap(True)
        self.burst_detail.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.burst_detail)
        row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("Play its playback")
        self.play_btn.clicked.connect(lambda: self._play(external=False))
        self.play_ext_btn = QtWidgets.QPushButton("Open in the system player")
        self.play_ext_btn.clicked.connect(lambda: self._play(external=True))
        row.addWidget(self.play_btn)
        row.addWidget(self.play_ext_btn)
        lay.addLayout(row)
        self._burst_selected()
        return w

    # ---- the environment ----
    def _env_checked(self, problem):
        self.env = problem
        if problem is None:
            self.env_label.setText(f"The map runs with {self.python}.")
            self.env_label.setStyleSheet("color: #666666;")
        else:
            what, fix = problem
            self.env_label.setText(f"<b>The map cannot run here yet.</b> {what}<br>Fix: <code>{fix}</code>"
                                   "<br>Then restart LIMBUS. Maps already built can still be viewed.")
            self.env_label.setStyleSheet(f"color: {BAD};")
            self._banner(f"Vessel map unavailable: {what} Fix: {fix}", BAD)
        self._update_buttons()
        self.env_ready.emit()
        if problem is None and (self.pending_quick or self.pending_bursts):
            self._start_next()

    # ---- the session ----
    def capturing(self):
        m = self.main
        fin = getattr(m, "_finishing", None)
        return bool(getattr(m, "recording", False) or getattr(m, "bursting", False)
                    or (fin and not fin.get("done")))

    def session_changed(self):
        s = self.session_box.session
        if s:
            self.set_folder(s)
        elif self.folder is None:
            self._update_folder_label()
        self._update_buttons()

    def set_folder(self, folder):
        """show this session folder; False while a map is built of another"""
        folder = os.path.abspath(folder) if folder else None
        building = any(j is not None and j.kind != "bursts" for j in (self.job, self.held))
        if building and self.folder and folder != self.folder:
            return False                # the folder of the map being built stays in view
        self._show_folder(folder)
        return True

    def _show_folder(self, folder):
        self.folder = os.path.abspath(folder) if folder else None
        self._update_folder_label()
        self.refresh()

    def idle(self):
        """no map running, none held for a quick map"""
        return self.job is None and self.held is None

    def out_dir(self):
        return os.path.join(self.folder, "limbusmap") if self.folder else None

    def _update_folder_label(self):
        if self.folder:
            n = len(self._burst_dirs())
            self.folder_label.setText(f"<b>Session:</b> {self.folder} ({n} burst{'s' if n != 1 else ''})")
        else:
            self.folder_label.setText("<b>No session.</b> Start one on the Camera tab "
                                      "(Patient session: New…), or choose a folder of bursts.")

    def _choose_folder(self):
        start = self.folder or self.main.output_dir
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "A session folder (holding burst_ folders)", start)
        if path and not self.set_folder(path):
            QtWidgets.QMessageBox.information(
                self, "Map running", "Another folder can be shown once the running map finishes "
                "(or is cancelled).")

    def _burst_dirs(self):
        if not self.folder or not os.path.isdir(self.folder):
            return []
        out = []
        for n in sorted(os.listdir(self.folder)):
            d = os.path.join(self.folder, n)
            if n.startswith("burst_") and not n.endswith("_truth") and os.path.isdir(d):
                out.append(d)
        return out

    # ---- jobs ----
    def burst_saved(self, directory):
        """the recorder saved a burst: a quick map of it, when that is wanted"""
        s = self.session_box.active()
        if not s or not directory or not self.session_box.quick_check.isChecked():
            return
        if os.path.normcase(os.path.dirname(os.path.abspath(directory))) != os.path.normcase(s):
            return
        if self.folder != s:
            self.set_folder(s)          # waits, while a job runs on another folder
        self._update_folder_label()
        if self.env is not None and self.env != "checking":
            self.session_box.show_result("Quick map unavailable: see the Map tab.", BAD)
            return
        self.request_quick(directory)

    def request_quick(self, burst):
        if not self.folder:
            return
        if burst is None:
            dirs = self._burst_dirs()
            if not dirs:
                self._banner("No burst in this session yet.", WARN)
                return
            burst = dirs[-1]
        self.pending_quick = os.path.abspath(burst)      # its own session: the folder it is in
        name = short(burst)
        self.session_box.show_result(f"Quick map of {name}: waiting…", INFO)
        self._start_next()

    def _start_next(self):
        if self.env is not None or self.capturing():
            return
        if self.job is not None and self.pending_quick and self.job.kind in ("full", "bursts") and self.held is None:
            job = self.job
            job.hold(True)
            if job.held:
                self._capture_pause(False)
                job.format_before_hold = self.progress.format()
                self.held, self.job = job, None
                self.log.appendPlainText(f"--- {datetime.now():%H:%M:%S} the {job_words(job)} is paused for the quick map "
                                         "and continues afterwards")
        if self.job is not None:
            return
        if self.pending_quick:
            burst, self.pending_quick = self.pending_quick, None
            self._show_folder(os.path.dirname(burst))
            self._start("quick", [self.folder, "-o", self.out_dir(), "--quick", short(burst),
                                  "--threads", str(QUICK_THREADS)], burst=short(burst))
        elif self.pending_bursts and self.held is None:
            self._start_bursts(*self.pending_bursts.pop(0))
        elif self.held is not None:
            job, self.held = self.held, None
            if job.kind == "full":
                self._show_folder(job.args[0])
            self.job = job
            job.hold(False)
            self.log.appendPlainText(f"--- {datetime.now():%H:%M:%S} the {job_words(job)} continues after the quick map")
            self.progress.setRange(0, 0)
            self.progress.setFormat(job.format_before_hold)
            self._update_buttons()

    def build_full(self):
        if not self.idle() or not self.folder or self.env is not None:
            return
        if not self._burst_dirs():
            self._banner("No burst in this session yet.", WARN)
            return
        args = [self.folder, "-o", self.out_dir(), "--threads", str(FULL_THREADS)]
        if self.video_check.isChecked():
            args.append("--video")
        if self.steps_check.isChecked():
            args.append("--keep-steps")
        self._start("full", args)

    # ---- bursts for the Review and Analysis tabs ----
    def request_bursts(self, folder, names, redo=False):
        """these bursts of `folder` processed with every step kept, no map:
        after a quick map that waits, one job at a time"""
        folder = os.path.abspath(folder)
        if self.bursts_state(folder, names[0]) is None:
            self.pending_bursts.append((folder, list(names), bool(redo)))
        self._start_next()
        self._update_buttons()

    def bursts_state(self, folder, name):
        """'running', 'waiting' or None for a burst of `folder`"""
        key = os.path.normcase(os.path.abspath(folder))
        if self._bursts_job(key, name) is not None:
            return "running"
        if any(os.path.normcase(f) == key and name in n for f, n, _ in self.pending_bursts):
            return "waiting"
        return None

    def cancel_bursts(self, folder, name):
        key = os.path.normcase(os.path.abspath(folder))
        before = len(self.pending_bursts)
        self.pending_bursts = [p for p in self.pending_bursts if not (os.path.normcase(p[0]) == key and name in p[1])]
        if len(self.pending_bursts) != before:
            self.bursts_done.emit(folder, [name], -1)
        job = self._bursts_job(key, name)
        if job is not None:
            job.cancel()
        self._update_buttons()

    def _bursts_job(self, key, name):
        """the bursts job, running or held for a quick map, that processes `name` of the folder `key`"""
        for j in (self.job, self.held):
            if j is not None and j.kind == "bursts" and os.path.normcase(j.folder) == key and name in j.names:
                return j
        return None

    def _start_bursts(self, folder, names, redo):
        out = os.path.join(folder, "limbusmap")
        os.makedirs(out, exist_ok=True)
        args = [folder, "-o", out, "--bursts", *names, "--no-map", "--keep-steps", "--threads", str(FULL_THREADS)]
        if redo:
            args.append("--redo")
        job = MapJob("bursts", args, self.python, self.child_flags, self)
        job.folder, job.names = folder, list(names)
        job.line.connect(self._job_line)
        job.done.connect(lambda code, j=job: self._job_done(j, code))
        self.job = job
        self.log.appendPlainText(f"--- {datetime.now():%H:%M:%S} limbusmap {' '.join(args)}")
        self.progress.setRange(0, 0)
        self.progress.setFormat(f"processing {', '.join(names)} with its steps…")
        job.start()
        self._update_buttons()

    def _start(self, kind, args, burst=None):
        os.makedirs(self.out_dir(), exist_ok=True)
        job = MapJob(kind, args, self.python, self.child_flags, self, burst=burst)
        job.line.connect(self._job_line)
        job.done.connect(lambda code, j=job: self._job_done(j, code))
        self.job = job
        self.log.appendPlainText(f"--- {datetime.now():%H:%M:%S} limbusmap {' '.join(args)}")
        if kind == "quick":
            self.progress.setRange(0, 0)
            self.progress.setFormat(f"quick map of {burst}…")
            self.session_box.show_result(f"Quick map of {burst}: running…" + (
                f" The {job_words(self.held)} is paused for it and continues afterwards." if self.held else ""), INFO)
        else:
            self.progress.setRange(0, max(len(self._burst_dirs()), 1))
            self.progress.setValue(0)
            self.progress.setFormat("starting…")
        job.start()
        self._update_buttons()

    def _job_line(self, ln):
        self.log.appendPlainText(ln)
        if self.job is not None and self.job.kind == "bursts":
            self.bursts_line.emit(ln)
        if self.job is None or self.job.kind != "full":
            return
        m = re.match(r"\[(\d+)/(\d+)\] (\S+)", ln)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            self.progress.setRange(0, n + 1)
            self.progress.setValue(k - 1)
            self.progress.setFormat(f"burst {k} of {n}: {m.group(3)}")
        elif ln.startswith("registering"):
            self.progress.setValue(self.progress.maximum() - 1)
            self.progress.setFormat("placing the bursts and merging the networks…")

    def _job_done(self, job, code):
        if job is self.held:
            self.held = None
            if job.kind == "bursts":
                self.log.appendPlainText(f"--- the paused {job_words(job)} {'was cancelled' if code == -1 else f'ended (code {code})'}")
                self.bursts_done.emit(job.folder, job.names, int(code))
            else:
                self.log.appendPlainText(f"--- the paused full map {'was cancelled' if code == -1 else f'ended (code {code})'}"
                                         ": Build again to continue")
            if self.job is None and job.kind == "full":
                self.progress.setRange(0, 1)
                self.progress.setValue(0)
                self.progress.setFormat("cancelled: Build again to continue" if code == -1 else "stopped: see the log")
            self._update_buttons()
            return
        if job is not self.job:
            return
        self.job = None
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if code == 0 else 0)
        took = time.time() - job.t_start
        pause = f", {job.paused_s:.0f} s of it paused while capturing" if job.paused_s >= 1 else ""
        self.log.appendPlainText(f"--- {'finished' if code == 0 else 'cancelled' if code == -1 else f'exited with code {code}'}"
                                 f" after {took:.0f} s{pause}")
        if job.kind == "quick":
            self._quick_done(job, code)
        elif job.kind == "bursts":
            self.progress.setFormat("bursts processed" if code == 0 else "cancelled" if code == -1 else "stopped: see the log")
            self.bursts_done.emit(job.folder, job.names, int(code))
            if self.folder and os.path.normcase(job.folder) == os.path.normcase(self.folder):
                self._fill_bursts()
        else:
            self.progress.setFormat("done" if code == 0 else "cancelled: Build again to continue"
                                    if code == -1 else "stopped: see the log")
            if code == 0:
                self._banner(self._full_summary(), GOOD)
            elif code != -1:
                self._banner(f"The full map stopped (exit code {code}): {job.tail[-1] if job.tail else ''}", BAD)
            self.refresh(prefer="full")
        self._update_buttons()
        self._start_next()

    def _quick_done(self, job, code):
        q = os.path.join(self.out_dir(), "quick", "quick.json")
        rec = read_json(q) if os.path.isfile(q) and os.path.getmtime(q) >= job.t_start - 1 else None
        if code == -1:
            self.progress.setFormat("cancelled")
            self.session_box.show_result(f"Quick map of {job.burst}: cancelled.", WARN)
            return
        if rec is None or rec.get("newest") != job.burst:
            last = job.tail[-1] if job.tail else f"exit code {code}"
            self.progress.setFormat("quick map failed")
            text = f"✗ Quick map of {job.burst} failed: {last}"
            self.session_box.show_result(text, BAD)
            self._banner(text, BAD)
            return
        text, colour = quick_message(rec)
        self.progress.setFormat("quick map ready")
        cov = None
        isl = rec.get("island_dir")
        if isl:
            cov = os.path.join(self.out_dir(), "quick", os.path.basename(os.path.normpath(isl)), "coverage.png")
        self.session_box.show_result(text, colour, cov)
        self._banner(text, colour)
        self.refresh(prefer="quick" if rec.get("ok") else None)

    def cancel(self):
        if self.held is not None:
            self.held.cancel()
        if self.job is not None:
            self.job.cancel()
        self._update_buttons()

    def drop_jobs(self, folder):
        """no job on a session inside `folder` left waiting, held or running
        (the tutorial's practice sessions, once it is closed); a job on any
        other folder goes on"""
        root = os.path.normcase(os.path.abspath(folder)) + os.sep

        def within(path):
            return os.path.normcase(os.path.abspath(path) + os.sep).startswith(root)

        quick = bool(self.pending_quick) and within(self.pending_quick)
        if quick:
            self.pending_quick = None
        dropped = [p for p in self.pending_bursts if within(p[0])]
        self.pending_bursts = [p for p in self.pending_bursts if not within(p[0])]
        for burst_folder, names, _ in dropped:
            self.bursts_done.emit(burst_folder, names, -1)
        jobs = [j for j in (self.held, self.job) if j is not None and within(j.args[0])]
        for job in jobs:
            job.cancel()
        if quick or dropped or jobs:
            self.session_box.show_result("", INFO)
            if self.idle():
                self.progress.setRange(0, 1)
                self.progress.setValue(0)
                self.progress.setFormat("idle")
        self._update_buttons()

    def _poll(self):
        """keep a running job out of the camera's way, and start what waits"""
        if self.env == "checking" and self._env_result:
            self._env_checked(self._env_result[0])
        busy = self.capturing()
        self.session_box.active()
        self._capture_pause(busy)
        if not busy and (self.pending_quick or self.held or self.pending_bursts) and self.env is None:
            self._start_next()

    def _capture_pause(self, on):
        """the running job paused (or going on) for the camera, said on the bar"""
        if self.job is None:
            return
        was = self.job.paused
        self.job.pause(on)
        if self.job.paused and not was:
            self._format_before_pause = self.progress.format()
            self.progress.setFormat("paused while the camera captures")
        elif was and not self.job.paused:
            self.progress.setFormat(getattr(self, "_format_before_pause", "running…"))

    def shutdown(self):
        """the window closes: leave no analysis running"""
        self.timer.stop()
        self.pending_quick = None
        self.pending_bursts = []
        jobs, self.held, self.job = (self.held, self.job), None, None
        for job in jobs:
            if job is not None:
                job.cancel()

    def _update_buttons(self):
        ready = self.env is None and bool(self.folder)
        idle = self.idle()
        self.quick_btn.setEnabled(ready and idle)
        self.full_btn.setEnabled(ready and idle)
        self.cancel_btn.setEnabled(not idle)
        out = self.out_dir()
        self.open_out.setEnabled(bool(out and os.path.isdir(out)))
        d = self._island_dir()
        self.open_html.setEnabled(bool(d and os.path.isfile(os.path.join(d, "map.html"))))
        self.open_dash.setEnabled(bool(d and os.path.isfile(os.path.join(d, "dashboard.png"))))

    def _banner(self, text, colour):
        self.banner.setText(text)
        self.banner.setStyleSheet(f"color: white; background: {colour}; padding: 6px; border-radius: 3px;")
        self.banner.setVisible(bool(text))

    def _full_summary(self):
        rec = read_json(os.path.join(self.out_dir(), "session.json"), {})
        isl = rec.get("islands") or []
        bad = [b for b in rec.get("bursts", []) if not b.get("ok")]
        parts = []
        if isl:
            m = isl[0]
            parts.append(f"Full map ready: {len(m.get('bursts', []))} bursts, {fmt(m.get('vessels'), '{}')} vessels, "
                         f"{fmt(m.get('area_mm2'), '{:.1f}', 'mm²')} seen")
        if len(isl) > 1:
            parts.append(f"{len(isl) - 1} group(s) of bursts overlap nothing else (islands)")
        if bad:
            parts.append("not used: " + "; ".join(f"{b['name']} ({b.get('why')})" for b in bad))
        return ". ".join(parts) or "Full map run finished."

    # ---- the viewer ----
    def _island_dir(self):
        d = self.view_combo.currentData()
        return d[1] if d and d[0] == "full" else (os.path.join(self.out_dir(), "map") if self.out_dir() else None)

    def refresh(self, prefer=None):
        """re-read what limbusmap has written for the folder in view"""
        out = self.out_dir()
        keep = self.view_combo.currentData()
        self.view_combo.clear()
        if out:
            for d in [os.path.join(out, "map")] + sorted(
                    os.path.join(out, n) for n in (os.listdir(out) if os.path.isdir(out) else [])
                    if n.startswith("map_island")):
                if os.path.isfile(os.path.join(d, "map_mosaic.jpg")):
                    k = os.path.basename(d)
                    self.view_combo.addItem("Full map" if k == "map" else f"Island {k[len('map_island'):]}", ("full", d))
            q = read_json(os.path.join(out, "quick", "quick.json"))
            if q and q.get("island_dir"):
                d = os.path.join(out, "quick", os.path.basename(os.path.normpath(q["island_dir"])))
                if os.path.isfile(os.path.join(d, "mosaic.jpg")):
                    self.view_combo.addItem(f"Quick look ({q.get('newest')})" if q.get("ok") else "Quick look (map so far)",
                                            ("quick", d))
        if not self.view_combo.count():
            self.view_combo.addItem("nothing built yet", None)
        idx = -1
        for i in range(self.view_combo.count()):
            d = self.view_combo.itemData(i)
            if d and prefer and d[0] == prefer:
                idx = i
                break
            if d == keep:
                idx = i
        self.view_combo.setCurrentIndex(max(idx, 0))
        self._load_view()
        self._fill_bursts()
        self._update_folder_label()
        self._update_buttons()

    def _load_view(self):
        d = self.view_combo.currentData()
        self.mapview.clear()
        self.cov_legend.hide()
        self.data = None
        self.selected = None
        self.cov_pad = None
        if not d:
            self.view_note.setText("")
            self._fill_table()
            self._fill_stats()
            self._show_vessel(None)
            self._update_buttons()
            return
        kind, folder = d
        base = QtGui.QPixmap(os.path.join(folder, "map_mosaic.jpg" if kind == "full" else "mosaic.jpg"))
        self.mapview.add_layer("base", base, z=0)
        if kind == "full":
            net = QtGui.QPixmap(os.path.join(folder, "map_network.jpg"))
            if not net.isNull():
                self.mapview.add_layer("network", net, z=1).setVisible(self.net_check.isChecked())
        self.net_check.setEnabled(kind == "full")
        cov = QtGui.QPixmap(os.path.join(folder, "coverage.png"))
        if not cov.isNull() and not base.isNull():
            # coverage.png: a title and legend strip on top of the map at 1/4 scale
            pad = max(cov.height() - int(math.ceil(base.height() * 0.25)), 0)
            self.cov_pad = cov.copy(0, 0, cov.width(), pad)
            body = cov.copy(0, pad, cov.width(), cov.height() - pad)
            self.mapview.add_layer("coverage", body, scale=base.width() / max(body.width(), 1),
                                   opacity=0.55, z=2).setVisible(self.cov_check.isChecked())
            self._coverage_toggled(self.cov_check.isChecked())
        self.mapview._fitted = False
        self.mapview.fit()
        if kind == "full":
            self.data = MapData(folder, self.out_dir())
            self.view_note.setText(f"{base.width()} x {base.height()} px, {UM_PER_PX} µm/px")
        else:
            self.view_note.setText("quick look: rough mosaic; the new burst is outlined in red")
        self._fill_table()
        self._fill_stats()
        self._show_vessel(None)
        self._update_buttons()

    def _coverage_toggled(self, on):
        self.mapview.show_layer("coverage", on)
        if on and self.cov_pad is not None and not self.cov_pad.isNull():
            self.cov_legend.setPixmap(self.cov_pad.scaledToHeight(
                min(self.cov_pad.height(), 54), QtCore.Qt.SmoothTransformation))
            self.cov_legend.show()
        else:
            self.cov_legend.hide()

    def _map_clicked(self, x, y):
        if self.data is None:
            return
        vid = self.data.nearest(x, y, 12.0 / max(self.mapview.zoom(), 1e-6))
        self.select_vessel(vid, centre=False)
        if vid is not None and self.side.currentIndex() == 0:
            self.side.setCurrentIndex(1)

    def select_vessel(self, vid, centre=True):
        if self.data is None:
            return
        self.selected = vid
        self.mapview.highlight([self.data.geometry["vessels"][str(vid)]] if vid is not None
                               and str(vid) in self.data.geometry.get("vessels", {}) else [])
        if vid is not None and centre and self.mapview.sel is not None:
            r = self.mapview.sel.sceneBoundingRect()
            if self.mapview.zoom() < 0.5:           # zoomed out: close enough to see it
                m = max(r.width(), r.height(), 150.0)
                self.mapview.fitInView(r.adjusted(-m, -m, m, m), QtCore.Qt.KeepAspectRatio)
            self.mapview.centerOn(r.center())
        self._show_vessel(vid)
        if vid is None:
            self.table.clearSelection()
        # the table follows
        for row in range(self.model.rowCount()):
            if self.model.item(row, 0).value == vid:
                idx = self.model.index(row, 0)
                if self.table.selectionModel().currentIndex().row() != row:
                    self.table.selectRow(row)       # _table_selected: already selected
                self.table.scrollTo(idx)
                break

    def _table_selected(self, *_):
        rows = self.table.selectionModel().selectedRows()
        if rows and self.data is not None:
            vid = self.model.item(rows[0].row(), 0).value
            if vid != self.selected:
                self.select_vessel(int(vid), centre=True)

    def _fill_table(self):
        self.model.removeRows(0, self.model.rowCount())
        if self.data is None:
            self.table_note.setText("The vessel table comes with the full map (Build tab)." if self.out_dir() else "")
            return
        self.table.setSortingEnabled(False)
        for r in self.data.vessels:
            items = []
            for key, _label, spec in VESSEL_TABLE:
                if key == "flags":
                    fl = vessel_flags(r)
                    items.append(NumItem(", ".join(fl), ", ".join(fl)))
                elif spec is None:
                    items.append(NumItem(r.get(key, ""), r.get(key, "")))
                else:
                    v = num(r.get(key))
                    items.append(NumItem(fmt(v, spec, none=""), v))
            if truthy(r.get("speed_provisional")):
                items[4].setForeground(QtGui.QColor(WARN))
            if truthy(r.get("diameter_provisional")):
                items[2].setForeground(QtGui.QColor(WARN))
            self.model.appendRow(items)
        self.table.setSortingEnabled(True)
        n = len(self.data.vessels)
        self.table_note.setText(f"{n} vessels (vessels.csv). Click a column to sort; orange: provisional. "
                                "Selecting a row shows the vessel on the map.")

    def _show_vessel(self, vid):
        while self.vessel_form.rowCount():
            self.vessel_form.removeRow(0)
        self.stretch_table.setRowCount(0)
        self.along.set_rows([])
        if self.data is None or vid is None or vid not in self.data.by_id:
            self.vessel_title.setText("Click a vessel on the map, or pick one in the Vessels table."
                                      if self.data is not None else "Vessels can be selected on the full map.")
            return
        r = self.data.by_id[vid]
        self.vessel_title.setText(f"<b>Vessel {vid}</b> — seen in {r.get('bursts', '').replace(';', ', ')}")
        sp = num(r.get("speed_um_s"))
        d = num(r.get("d_um"))
        rows = [
            ("Length", fmt(num(r.get("length_mm")), "{:.3f}", "mm")),
            ("Diameter", f"{fmt(d, '{:.1f}', 'µm')} ({r.get('d_class', '')})"),
            ("Red-cell speed", (fmt(sp, "{:.0f}", "µm/s") + (" (provisional)" if truthy(r.get("speed_provisional")) else " (reportable)"))
             if math.isfinite(sp) else "no reportable speed"),
            ("Speed over", fmt(100 * num(r.get("speed_length_share")), "{:.0f}", "% of its length")),
            ("Flow direction", direction_words(num(r.get("direction_deg")))),
            ("Tortuosity", f"arc/chord {fmt(num(r.get('tort_dm')), '{:.3f}')}, "
                           f"sum of angles {fmt(num(r.get('tort_soam_rad_mm')), '{:.2f}', 'rad/mm')}"),
            ("Stretches", f"{r.get('pieces', '')} ({r.get('stitches', '0')} seams)"),
            ("Flags", ", ".join(vessel_flags(r)) or "none"),
        ]
        cols = self.data.columns.get("vessels", {})
        tips = {"Length": "length_mm", "Diameter": "d_class", "Red-cell speed": "speed_um_s", "Speed over": "speed_length_share",
                "Flow direction": "direction_deg", "Tortuosity": "tort_dm", "Flags": "speed_provisional"}
        for k, v in rows:
            lab = QtWidgets.QLabel(v)
            lab.setWordWrap(True)
            lab.setToolTip(cols.get(tips.get(k, ""), ""))
            self.vessel_form.addRow(k + ":", lab)
        st = self.data.stretches_of(vid)
        self.stretch_table.setRowCount(len(st))
        for i, s in enumerate(st):
            rep = truthy(s.get("speed_reportable"))
            vals = [s.get("burst", ""), fmt(num(s.get("length_mm")), "{:.3f}", none=""), fmt(num(s.get("d_um")), "{:.1f}", none=""),
                    fmt(num(s.get("speed_um_s")), "{:.0f}", none="—") + ("" if rep or not math.isfinite(num(s.get("speed_um_s"))) else " (prov.)"),
                    fmt(num(s.get("direction_deg")), "{:.0f}", none=""), fmt(num(s.get("tort_dm")), "{:.3f}", none="")]
            for j, v in enumerate(vals):
                self.stretch_table.setItem(i, j, QtWidgets.QTableWidgetItem(v))
        self.along.set_rows([(num(s.get("length_mm")), num(s.get("speed_um_s")), num(s.get("d_um")),
                              truthy(s.get("speed_reportable"))) for s in st])

    # ---- statistics ----
    def _fill_scopes(self):
        keep = self.scope_combo.currentData()
        self.scope_combo.clear()
        if self.data is not None:
            self.scope_combo.addItem("the whole map", "map")
        for d in self._burst_dirs():
            n = short(d)
            if os.path.isfile(os.path.join(self.out_dir(), "bursts", n, "stats", "network.json")):
                self.scope_combo.addItem(f"burst {n}", "burst:" + n)
        i = self.scope_combo.findData(keep)
        self.scope_combo.setCurrentIndex(max(i, 0))

    def _fill_stats(self):
        if self.sender() is not self.scope_combo:
            self._fill_scopes()
        while self.stats_form.rowCount():
            self.stats_form.removeRow(0)
        scope = self.scope_combo.currentData()
        def add(k, v):
            lab = QtWidgets.QLabel(v)
            lab.setWordWrap(True)
            self.stats_form.addRow(k + ":", lab)
        if not scope:
            add("Nothing yet", "the statistics come with the full map (Build tab)")
            for h in (self.h_speed, self.h_diam, self.h_tort):
                h.set_data([])
            self.rose.set_data([])
            return
        if scope == "map":
            n = self.data.network
            rows = self.data.vessels
            add("Map area", fmt(n.get("area_mm2"), "{:.2f}", "mm²") + f" (gaps inside {fmt(n.get('gap_mm2'), '{:.2f}', 'mm²')}, "
                f"seen twice {fmt(n.get('seen_twice_mm2'), '{:.2f}', 'mm²')})")
            add("Bursts", str(len(n.get("bursts", []))))
            add("Vessels", f"{fmt(n.get('vessels'), '{}')} ({fmt(n.get('stitched_vessels'), '{}')} joined across seams)")
            add("Centreline", f"{fmt(n.get('length_mm'), '{:.1f}', 'mm')}, {fmt(n.get('length_density_mm_mm2'), '{:.2f}', 'mm/mm²')}")
            bc = n.get("by_class", {})
            add("Diameter classes", ", ".join(f"{c} {bc.get(c, {}).get('vessels', 0)} ({fmt(bc.get(c, {}).get('length_mm'), '{:.1f}', 'mm')})"
                                              for c in ("measured", "provisional", "unresolved")))
            add("Median diameter", f"{fmt(n.get('median_d_um'), '{:.1f}', 'µm')} (length-weighted {fmt(n.get('length_weighted_median_d_um'), '{:.1f}', 'µm')})")
            prov = sum(truthy(r.get("speed_provisional")) and math.isfinite(num(r.get("speed_um_s"))) for r in rows)
            add("Red-cell speed", f"median {fmt(n.get('median_speed_um_s'), '{:.0f}', 'µm/s')}; {fmt(n.get('speeds'), '{}')} vessels with a speed "
                f"({fmt(100 * (n.get('speed_length_share') or 0), '{:.0f}')} % of the length), {prov} of them provisional")
            add("Junctions", f"{fmt(n.get('junctions'), '{}')} junctions, {fmt(n.get('t_contacts'), '{}')} T-contacts, "
                f"{fmt(n.get('crossings'), '{}')} crossings")
            add("Densities", f"branch points {fmt(n.get('branch_point_density_mm2'), '{:.1f}', '/mm²')}, "
                f"crossings {fmt(n.get('crossing_density_mm2'), '{:.1f}', '/mm²')}")
            add("Tortuosity", f"median arc/chord {fmt(n.get('median_tort_dm'), '{:.3f}')}")
            add("Fractal dimension", fmt(n.get("fractal_dim_centreline"), "{:.2f}"))
            sp = [(num(r.get("speed_um_s")), truthy(r.get("speed_provisional"))) for r in rows]
            d = [num(r.get("d_um")) for r in rows]
            direc = [num(r.get("direction_deg")) for r in rows]
            tort = [num(r.get("tort_dm")) for r in rows]
        else:
            name = scope[len("burst:"):]
            bd = os.path.join(self.out_dir(), "bursts", name)
            n = (read_json(os.path.join(bd, "stats", "network.json"), {}) or {}).get("network", {})
            b = read_json(os.path.join(bd, "burst.json"), {}) or {}
            rows = read_csv(os.path.join(bd, "stats", "vessels.csv"))
            add("Burst", f"{name}: {fmt(b.get('span_s'), '{:.1f}', 's')} in focus at {fmt(b.get('fps'), '{:.0f}', 'fps')}"
                + ("" if b.get("ok", True) else f" — NOT USED: {b.get('why')}"))
            add("Field", fmt(n.get("field_mm2"), "{:.2f}", "mm²"))
            add("Vessels", f"{fmt(n.get('vessels'), '{}')}, {fmt(n.get('length_mm'), '{:.1f}', 'mm')} of centreline, "
                f"{fmt(n.get('length_density_mm_mm2'), '{:.2f}', 'mm/mm²')}")
            dc = n.get("diameter_classes", {})
            add("Diameter classes", ", ".join(f"{c} {dc.get(c, 0)}" for c in ("measured", "provisional", "unresolved")))
            s = n.get("speed", {}) or {}
            add("Red-cell speed", f"median {fmt(s.get('median_um_s'), '{:.0f}', 'µm/s')}; {fmt(s.get('reportable'), '{}')} reportable "
                f"({fmt(100 * (s.get('length_share') or 0), '{:.0f}')} % of the length), {fmt(s.get('near_limit'), '{}')} near the limit "
                f"of {fmt(s.get('aliasing_limit_um_s'), '{:.0f}', 'µm/s')}")
            add("Junctions", f"{fmt(n.get('junctions'), '{}')} junctions, {fmt(n.get('t_contacts'), '{}')} T-contacts, "
                f"{fmt(n.get('crossings'), '{}')} crossings")
            add("Densities", f"branch points {fmt(n.get('branch_point_density_mm2'), '{:.1f}', '/mm²')}, "
                f"crossings {fmt(n.get('crossing_density_mm2'), '{:.1f}', '/mm²')}")
            add("Fractal dimension", fmt(n.get("fractal_dim_centreline"), "{:.2f}"))
            sp = [(num(r.get("speed_um_s")) if truthy(r.get("speed_reportable")) else NAN, False) for r in rows]
            d = [num(r.get("d_um")) for r in rows]
            direc = [num(r.get("heading_deg")) if truthy(r.get("speed_reportable")) else NAN for r in rows]
            tort = [num(r.get("tort_dm")) for r in rows]
        self.h_speed.set_data([("reportable", SPEED_COL, [v for v, p in sp if not p]),
                               ("provisional", PROV_COL, [v for v, p in sp if p])])
        self.h_diam.set_data([("vessels", "#2f8f4e", d)])
        self.h_tort.set_data([("vessels", "#7a5cc0", [t for t in tort if t < 3])])
        self.rose.set_data(direc)

    # ---- bursts ----
    def _fill_bursts(self):
        self.burst_table.setRowCount(0)
        out = self.out_dir()
        if not out:
            return
        rec = read_json(os.path.join(out, "session.json"), {}) or {}
        full = {b.get("name"): b for b in rec.get("bursts", [])}
        q = read_json(os.path.join(out, "quick", "quick.json"), {}) or {}
        not_usable = dict(q.get("not_usable") or {})
        if q.get("status") == "unusable":
            not_usable[q.get("newest")] = q.get("why")
        islands = {}
        for qi, i in enumerate(q.get("islands") or []):
            for n in i.get("bursts", []):
                islands[n] = qi
        dirs = self._burst_dirs()
        self.burst_table.setRowCount(len(dirs))
        for k, d in enumerate(dirs):
            n = short(d)
            bd = os.path.join(out, "bursts", n)
            if n in not_usable:
                ql = f"not usable: {not_usable[n]}"
            elif os.path.isfile(os.path.join(out, "quick", n + ".npz")) or n in islands:
                ql = "placed" if islands.get(n, 0) == 0 else f"island {islands[n] + 1}"
            else:
                ql = "—"
            b = full.get(n) or read_json(os.path.join(bd, "burst.json"))
            fm = ("ok" if b.get("ok") else f"NOT USED: {b.get('why')}") if b else "—"
            vals = [str(k + 1), n, ql, fm, fmt(b.get("vessels") if b else None, "{}", none="")]
            for j, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                it.setData(QtCore.Qt.UserRole, n)
                if (j == 2 and (ql.startswith("not") or ql.startswith("island"))) or (j == 3 and fm.startswith("NOT")):
                    it.setForeground(QtGui.QColor(BAD))
                self.burst_table.setItem(k, j, it)
        self._burst_selected()

    def _selected_burst(self):
        items = self.burst_table.selectedItems()
        return items[0].data(QtCore.Qt.UserRole) if items else None

    def _playback(self, name):
        if not name or not self.out_dir():
            return None
        bd = os.path.join(self.out_dir(), "bursts", name)
        v = read_json(os.path.join(bd, "video.json"), {}) or {}
        for p in (v.get("mp4"), os.path.join(bd, os.path.basename(v.get("mp4") or "")) if v.get("mp4") else None):
            if p and os.path.isfile(p):
                return p
        for f in sorted(os.listdir(bd)) if os.path.isdir(bd) else []:
            if f.endswith(".mp4"):
                return os.path.join(bd, f)
        return None

    def _burst_selected(self):
        name = self._selected_burst()
        pb = self._playback(name)
        self.play_btn.setEnabled(bool(pb))
        self.play_ext_btn.setEnabled(bool(pb))
        if not name:
            self.burst_detail.setText("Select a burst: its outline is shown on the map and its statistics "
                                      "in the Statistics tab.")
            return
        b = read_json(os.path.join(self.out_dir(), "bursts", name, "burst.json"), {}) or {}
        parts = [f"<b>{name}</b>"]
        if b:
            parts.append("used in the full map" if b.get("ok") else f"not used in the full map: {b.get('why')}")
            if b.get("warning"):
                parts.append(f"warning: {b['warning']}")
            parts.append(f"{fmt(b.get('vessels'), '{}', none='0')} vessels, field {fmt(b.get('field_mm2'), '{:.1f}', 'mm²')}, "
                         f"{fmt(b.get('span_s'), '{:.1f}', 's')} in focus")
        parts.append("playback: " + (os.path.basename(pb) if pb else
                                     "none (build with the annotated playback option)"))
        self.burst_detail.setText("<br>".join(parts))
        if self.data is not None:
            box = self.data.geometry.get("bursts", {}).get(name)
            old = self.mapview.layers.pop("outline", None)
            if old is not None:
                self.mapview.scene().removeItem(old)
            if box:
                x0, y0, x1, y1 = box
                self.mapview.outline((x0, y0, x1 - x0, y1 - y0))
        i = self.scope_combo.findData("burst:" + name)
        if i >= 0:
            self.scope_combo.setCurrentIndex(i)
            self._fill_stats()

    def _play(self, external):
        pb = self._playback(self._selected_burst())
        if not pb:
            return
        if external:
            open_path(pb)
        else:
            PlaybackDialog(pb, self).exec_()

    def _open_output(self, name):
        if name:
            d = self._island_dir()
            if d and os.path.isfile(os.path.join(d, name)):
                open_path(os.path.join(d, name))
        elif self.out_dir() and os.path.isdir(self.out_dir()):
            open_path(self.out_dir())


def job_words(job):
    return "full map" if job.kind == "full" else f"processing of {', '.join(job.names)}"


def direction_words(deg):
    if not math.isfinite(deg):
        return "no reportable direction"
    names = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
    return f"{deg:.0f}° (towards {names[int(((deg % 360) + 22.5) // 45) % 8]} on the map)"


def quick_message(rec):
    """the quick map's result in plain words, and its colour"""
    new = rec.get("newest", "?")
    st = rec.get("status")
    isl = rec.get("islands") or []
    gaps = ""
    if isl:
        m = isl[0]
        gaps = f" Map so far: {len(m.get('bursts', []))} bursts, {fmt(m.get('area_mm2'), '{:.1f}', 'mm²')} seen, " \
               f"{fmt(m.get('gap_mm2'), '{:.2f}', 'mm²')} of gaps inside."
    others = [f"{n} ({w})" for n, w in (rec.get("not_usable") or {}).items() if n != new]
    tail = (" Earlier bursts not usable: " + "; ".join(others) + ".") if others else ""
    if st == "unusable":
        return f"✗ {new} could not be used: {rec.get('why')}. Record this field again.{gaps}{tail}", BAD
    if st == "island":
        return (f"⚠ {new} overlaps no earlier burst: it is an island. Record a field between it and the map "
                f"(30-50 % overlap with both) before the patient leaves.{gaps}{tail}"), WARN
    if st == "first":
        return f"✓ {new}: the first burst of the map.{gaps}{tail}", GOOD
    ov = rec.get("overlaps") or []
    return f"✓ {new} placed: it overlaps {', '.join(ov) if ov else 'the map'}.{gaps}{tail}", GOOD


class MapData:
    """What the full run wrote for one island: tables, numbers and geometry."""

    def __init__(self, folder, out):
        self.folder, self.out = folder, out
        self.vessels = read_csv(os.path.join(folder, "vessels.csv"))
        self.stretches = read_csv(os.path.join(folder, "stretches.csv"))
        self.network = read_json(os.path.join(folder, "network.json"), {}) or {}
        self.columns = read_json(os.path.join(folder, "columns.json"), {}) or {}
        self.geometry = read_json(os.path.join(folder, "geometry.json"), {}) or {}
        self.by_id = {}
        for r in self.vessels:
            try:
                self.by_id[int(r["vessel"])] = r
            except (KeyError, ValueError):
                pass
        a, b, ids = [], [], []                  # every centreline as segments a -> b
        for k, P in (self.geometry.get("vessels") or {}).items():
            P = np.asarray(P, np.float64).reshape(-1, 2)
            if len(P) == 1:
                P = np.vstack([P, P])
            if len(P):
                a.append(P[:-1])
                b.append(P[1:])
                ids.append(np.full(len(P) - 1, int(k)))
        self.seg_a = np.vstack(a) if a else np.zeros((0, 2))
        self.seg_b = np.vstack(b) if b else np.zeros((0, 2))
        self.ids = np.concatenate(ids) if ids else np.zeros(0, int)

    def nearest(self, x, y, within):
        """the vessel whose centreline passes nearest (x, y), if within `within` map px"""
        if not len(self.ids):
            return None
        q = np.array([x, y], float)
        ab = self.seg_b - self.seg_a
        t = np.clip(((q - self.seg_a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        d2 = ((self.seg_a + t[:, None] * ab - q) ** 2).sum(1)
        i = int(np.argmin(d2))
        return int(self.ids[i]) if d2[i] <= within ** 2 else None

    def stretches_of(self, vid):
        """the vessel's stretches, in their order along it"""
        st = [s for s in self.stretches if str(s.get("vessel")) == str(vid)]
        P = self.geometry.get("vessels", {}).get(str(vid))
        if P and len(st) > 1:
            P = np.asarray(P, float)

            def along(s):
                q = np.array([num(s.get("x_um")), num(s.get("y_um"))]) / UM_PER_PX
                return int(np.argmin(((P - q) ** 2).sum(1))) if np.isfinite(q).all() else 0
            st.sort(key=along)
        return st
