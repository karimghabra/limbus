"""Practising without touching patients' data, and without a camera.

While the tutorial is open the app is in practice: what is recorded goes to a
practice folder beside the recordings folder (practice/recordings, so that
results written beside a recordings folder stay apart too), and each burst's
manifest.json says "practice": true. Closing the tutorial puts the folder, and
the patient session that was open, back as they were.

Without a camera, PracticeCamera stands in for one: a drawn, drifting field of
vessels whose brightness answers to the app's exposure and gain controls, and
whose focus answers to a slider in the tutorial. Nothing in it comes from a
recording.
"""
import os
import time

import cv2
import numpy as np

DESCRIPTOR = {"type": "practice", "label": "Practice picture"}
LOCKED_TIP = "Close the tutorial to use this."


def is_practice(descriptor):
    return bool(descriptor) and descriptor.get("type") == DESCRIPTOR["type"]


def inside(path, folder):
    path, folder = (os.path.normcase(os.path.abspath(p)) for p in (path, folder))
    return path == folder or path.startswith(folder + os.sep)


# ---- the stand-in camera ----------------------------------------------------------

WIDTH, HEIGHT, FPS = 960, 600, 30.0
MARGIN = 60                         # how far the picture may drift, px
GOOD_EXPOSURE_US, DARK_EXPOSURE_US = 12000.0, 2500.0
GOOD_GAIN_DB = 6.0
SHARP_AT = 70                       # focus slider position (0..100) that is in focus
MAX_BLUR = 14.0                      # Gaussian sigma in px at the far end


def draw_vessels(seed=4):
    """A field of made-up vessels: (tissue brightness 0..1, vessel depth
    0..1), both MARGIN larger than the picture on every side."""
    rng = np.random.default_rng(seed)
    h, w = HEIGHT + 2 * MARGIN, WIDTH + 2 * MARGIN
    depth = np.zeros((h, w), np.float32)
    for count, (t0, t1), steps, seg in ((7, (7, 11), 70, 18), (26, (3, 5), 45, 11),
                                        (90, (1, 2), 26, 8)):
        for _ in range(count):
            x, y, ang = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, 2 * np.pi)
            pts = []
            for _ in range(steps):
                pts.append((x, y))
                ang += rng.normal(0, 0.22)
                x, y = x + seg * np.cos(ang), y + seg * np.sin(ang)
            one = np.zeros_like(depth)
            cv2.polylines(one, [np.array(pts, np.int32)], False, float(rng.uniform(0.14, 0.34)),
                          int(rng.integers(t0, t1 + 1)), cv2.LINE_AA)
            depth = np.maximum(depth, one)
    depth = cv2.GaussianBlur(depth, (0, 0), 0.8)
    wide = cv2.resize(rng.random((6, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 1.5)
    tissue = (0.85 + 0.3 * wide) * (1 + 0.008 * fine / fine.std())
    return tissue.astype(np.float32), depth


class PracticeCamera:
    """A camera backend (what camera_recorder.make_backend returns). It
    starts too dark and out of focus, so that there is something to set."""

    def __init__(self):
        self.fps = FPS
        self.roi = (WIDTH, HEIGHT)
        self.offset_y = 0
        self.auto_exposure = False
        self.exposure_us = DARK_EXPOSURE_US
        self.gain = GOOD_GAIN_DB
        self.focus = 5                  # set from the tutorial's slider
        self.frame_meta = {}
        self.t_next = None
        self.n = 0
        self.scenes = None

    def make_ready(self):
        """In focus and well lit: for someone who skipped those steps."""
        self.focus = SHARP_AT
        self.auto_exposure = True

    def _draw(self):
        tissue, depth = draw_vessels()
        rng = np.random.default_rng(1)
        # red cells flicker inside the vessels: a few patterns, shown in turn
        self.scenes = []
        for _ in range(12):
            cells = cv2.GaussianBlur(rng.random(depth.shape).astype(np.float32), (0, 0), 3)
            cells = 0.6 + 0.4 * (cells - cells.min()) / (np.ptp(cells) + 1e-6)
            self.scenes.append(1900.0 * tissue * (1 - depth * cells))
        self.noise = [rng.standard_normal((HEIGHT, WIDTH)).astype(np.float32) for _ in range(6)]

    def open(self):
        if self.scenes is None:
            self._draw()
        return {"model": "Practice picture", "serial": "no camera", "width": WIDTH, "height": HEIGHT,
                "width_max": WIDTH, "height_max": HEIGHT, "is_color": False, "bit16": True,
                "pixel_format": "Mono12", "pixel_formats": ["Mono12"], "bit_depth": 12, "can12": True,
                "exposure_us": self.exposure_us, "exposure_min": 20, "exposure_max": 1e6 / FPS,
                "gain": self.gain, "gain_min": 0, "gain_max": 24, "fps": self.fps, "fps_max": FPS,
                "auto_exposure": self.auto_exposure}

    def _drift(self):
        """Where the eye looks now: slow wander with a small jump now and then."""
        t = self.n / FPS
        jump = np.array([9.0, -6.0]) * (int(t / 2.7) % 3 - 1)
        return jump + np.array([7 * np.sin(0.9 * t) + 3 * np.sin(2.3 * t), 5 * np.sin(0.7 * t + 1)])

    def read(self):
        now = time.monotonic()
        if self.t_next is None or now > self.t_next + 0.5:
            self.t_next = now
        if now < self.t_next:
            time.sleep(self.t_next - now)
        self.t_next += 1.0 / self.fps
        if self.auto_exposure:
            self.exposure_us += 0.12 * (GOOD_EXPOSURE_US - self.exposure_us)
            self.gain += 0.12 * (GOOD_GAIN_DB - self.gain)
        light = self.exposure_us / GOOD_EXPOSURE_US * 10 ** ((self.gain - GOOD_GAIN_DB) / 20)
        dx, dy = self._drift()
        img = cv2.warpAffine(self.scenes[self.n % len(self.scenes)],
                             np.float32([[1, 0, dx - MARGIN], [0, 1, dy - MARGIN]]), (WIDTH, HEIGHT),
                             flags=cv2.INTER_LINEAR)
        blur = MAX_BLUR * abs(self.focus - SHARP_AT) / SHARP_AT
        if blur > 0.3:
            img = cv2.GaussianBlur(img, (0, 0), blur)
        img *= light
        noise = self.noise[int(self.n * 7 % len(self.noise))]
        img += noise * np.sqrt(np.maximum(img, 0) / 4 + 4)
        self.n += 1
        self.frame_meta = {"exposure_us": round(self.exposure_us, 1), "gain": round(self.gain, 2)}
        w, h = self.roi
        x0, y0 = (WIDTH - w) // 2, min(self.offset_y, HEIGHT - h)
        out = np.clip(img[y0:y0 + h, x0:x0 + w], 0, 4095).astype(np.uint16)
        return out << 4

    def set(self, key, value):
        if key == "exposure_us":
            if not self.auto_exposure:
                self.exposure_us = float(np.clip(value, 20, 1e6 / FPS))
        elif key == "gain":
            if not self.auto_exposure:
                self.gain = float(np.clip(value, 0, 24))
        elif key == "auto_exposure":
            self.auto_exposure = bool(value)
        elif key == "fps":
            self.fps = float(np.clip(value, 1, FPS))
        elif key == "roi":
            self.roi = (int(np.clip(value[0], 64, WIDTH)), int(np.clip(value[1], 64, HEIGHT)))
        elif key == "roi_offset" and value[1] is not None:
            self.offset_y = int(np.clip(value[1], 0, HEIGHT))

    def status(self):
        auto = "Continuous" if self.auto_exposure else "Off"
        return {"exposure_us": self.exposure_us, "gain": self.gain, "exposure_auto": auto, "gain_auto": auto,
                "resulting_fps": self.fps, "frame_rate": self.fps, "max_fps": FPS,
                "offset_x": 0, "offset_y": min(self.offset_y, HEIGHT - self.roi[1])}

    def resulting_fps(self):
        return self.fps

    def close(self):
        pass


# ---- being in practice ------------------------------------------------------------

class Practice:
    """Turns practice on and off in the recorder's window."""

    # camera choices that belong to the real camera, kept apart from the
    # practice picture's (they are applied again at every reconnect)
    CAMERA_STATE = ("_desired", "roi", "pixel_format", "want12")

    def __init__(self, win, base):
        self.win = win
        self.root = os.path.join(os.path.dirname(os.path.abspath(base)), "practice")
        self.folder = os.path.join(self.root, "recordings")
        self.on = False
        self.camera = None              # the PracticeCamera, while its picture is wanted
        self._before = None
        self._camera_before = None

    @property
    def box(self):
        return self.win.map_tab.session_box

    def _locked(self):
        """What would let a practice burst into a patient's folder, or a
        patient's folder into view."""
        return (self.win.browse_btn, self.win.review.browse_btn, self.box.open_btn, self.win.map_tab.choose_btn)

    # ---- the folder ----
    def enter(self):
        """Recordings go to the practice folder from here on. Returns False
        while a capture runs: it stays where it was started."""
        if self.on:
            return True
        if self.win.map_tab.capturing():
            return False
        session, root = self.box.active(), self.box.root
        if session:
            self.box.end_session()
        self._before = {"session": session, "root": root, "output": self.win.output_dir,
                        "map": self.win.map_tab.folder,
                        "review": getattr(self.win.review.source, "path", None),
                        "view": self.win.review.view_combo.currentData()}
        os.makedirs(self.folder, exist_ok=True)
        # no patient's picture or map in view while practising
        self.win.review.clear()
        self._show_view("raw")          # the vessel and mean views do not play
        self.keep_map_apart()
        self.box.root = self.folder
        self.box._set_output(self.folder)
        self._tips = [(w, w.isEnabled(), w.toolTip()) for w in self._locked()]
        self._list_again()
        for w, _, _ in self._tips:
            w.setEnabled(False)
            w.setToolTip(LOCKED_TIP)
        self.on = True
        return True

    def keep_map_apart(self):
        """The Map tab shows the practice session or nothing; a patient's map
        that is being built stays in view until it ends."""
        mt = self.win.map_tab
        if mt.folder and not inside(mt.folder, self.root):
            mt.set_folder(self.box.session)

    def leave(self):
        """The folder, the session and the camera as they were before."""
        if not self.on:
            return True
        if self.win.map_tab.capturing():
            return False
        if self.box.active():
            self.box.end_session()
        before, mt = self._before, self.win.map_tab
        mt.drop_jobs(self.root)
        self.win.review.clear()
        self.box._set_output(before["output"])
        if before["session"]:
            self.box.start(before["session"], before["root"])
        self._show_view(before["view"])
        if before["review"] and os.path.exists(before["review"]):
            self.win.review.refresh(select=before["review"])
        if mt.folder is None or inside(mt.folder, self.root):
            mt.set_folder(before["map"])
        self.box.root = before["root"]
        self._list_again()
        for w, enabled, tip in self._tips:
            w.setEnabled(enabled)
            w.setToolTip(tip)
        self.on, self._before = False, None
        self.stop_picture()
        return True

    def _show_view(self, name):
        combo = self.win.review.view_combo
        combo.setCurrentIndex(max(0, combo.findData(name)))

    def _list_again(self):
        """The Analysis tab lists the bursts of the folder in use now."""
        tab = self.win.analysis_tab
        if tab.source.count():
            tab.source.clear()
            tab.refresh()

    def session_waiting(self):
        """Name of the patient session that comes back when practice ends."""
        session = (self._before or {}).get("session")
        return os.path.basename(session) if session else None

    # ---- the stand-in picture ----
    def start_picture(self):
        if self.camera is None:
            self.camera = PracticeCamera()
            self.win._refresh_cameras(prefer=DESCRIPTOR["type"])

    def stop_picture(self):
        if self.camera is not None:
            self.camera = None
            self.win._refresh_cameras()

    @property
    def showing(self):
        """The picture on screen is the practice picture."""
        return self.camera is not None and is_practice(getattr(self.win, "_last_descriptor", None))

    def make_ready(self):
        if self.camera is not None:
            self.camera.make_ready()
            if self.showing:
                self.win.auto_exp.setChecked(True)

    def connecting(self, descriptor):
        """The window is about to connect this camera: what was set for the
        practice picture must not reach a real camera, nor the reverse."""
        win = self.win
        if is_practice(descriptor) and self._camera_before is None:
            self._camera_before = {k: getattr(win, k) for k in self.CAMERA_STATE}
            win._desired, win.roi, win.pixel_format, win.want12 = {}, None, None, True
        elif not is_practice(descriptor) and self._camera_before is not None:
            for k, v in self._camera_before.items():
                setattr(win, k, v)
            self._camera_before = None
