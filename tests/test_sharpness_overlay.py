"""The focus overlay of the camera recorder: its sharpness measure on
synthetic vessel images, and that it never changes what is recorded.

    QT_QPA_PLATFORM=offscreen python -m pytest tests/test_sharpness_overlay.py

The recording checks drive the real window with a stand-in camera and write
a few hundred MB of TIFFs under _work/ in the repository (not /tmp). The
video check needs ffmpeg: the app's own, or LIMBUS_TEST_FFMPEG.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import camera_recorder as cr  # noqa: E402
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets  # noqa: E402

FULL12 = 4095


# ---- synthetic conjunctiva ------------------------------------------------------

def vessel_map(rng, h, w):
    """Wandering vessels from venules to capillaries (1-2 px wide), 0..~0.7."""
    m = np.zeros((h, w), np.float32)
    area = h * w / (1200 * 1920)
    for count, (t0, t1), steps, seg in ((8, (5, 9), 40, 18), (50, (2, 4), 30, 10),
                                         (400, (1, 2), 20, 6)):
        for _ in range(max(1, int(count * area * 4))):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            ang = rng.uniform(0, 2 * np.pi)
            pts = []
            for _ in range(steps):
                pts.append((x, y))
                ang += rng.normal(0, 0.35)
                x += seg * np.cos(ang)
                y += seg * np.sin(ang)
            cv2.polylines(m, [np.array(pts, np.int32)], False, float(rng.uniform(0.3, 0.7)),
                          int(rng.integers(t0, t1 + 1)), cv2.LINE_AA)
    return np.minimum(m, 0.8)


def scene(blur=0.0, level=2000.0, shape=(600, 960), seed=3, noise=True):
    """12-bit tissue of mean brightness ~level with vessels, blurred by a
    Gaussian of sigma `blur` camera pixels (defocus), with shot and read
    noise added after the blur, as a sensor would. MSB-aligned uint16, as
    the cameras deliver 12 bits."""
    rng = np.random.default_rng(seed)
    h, w = shape
    vessels = cv2.GaussianBlur(vessel_map(rng, h, w), (0, 0), 0.7)
    tex = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 10)
    # faint vessels on gently mottled tissue: band contrast like that of real
    # in-focus recordings (about 0.01)
    clean = level * (1 + 0.05 * tex / tex.std()) * (1 - 0.12 * vessels)
    if blur:
        clean = cv2.GaussianBlur(clean, (0, 0), blur)
    if noise:
        nrng = np.random.default_rng(seed + 1000)
        clean = clean + nrng.standard_normal(clean.shape) * np.sqrt(np.maximum(clean, 0) + 4.0)
    return np.clip(np.rint(clean), 0, FULL12).astype(np.uint16) << 4


def median_contrast(frame, cols=8):
    c, v = cr.measure_sharpness(frame, cols)
    assert v.any()
    return float(np.median(c[v]))


# ---- the measure --------------------------------------------------------------

def test_sharp_reads_sharper_than_blurred():
    c = [median_contrast(scene(blur=b)) for b in (0, 1.5, 3, 8)]
    assert c[0] > c[1] > c[2] > c[3], c
    s = cr.absolute_sharpness(np.array(c))
    assert s[0] >= 0.7 and s[3] <= 0.2, s


def test_each_region_follows_its_own_focus():
    """Left half in focus, right half defocused: the colours split likewise."""
    sharp, blurred = scene(), scene(blur=4)
    half = sharp.copy()
    half[:, 480:] = blurred[:, 480:]
    s = cr.absolute_sharpness(cr.measure_sharpness(half, 8)[0])
    left, right = s[:, :3], s[:, 5:]
    assert left.min() > right.max(), s


def test_brightness_does_not_change_the_reading():
    c = [median_contrast(scene(level=lvl)) for lvl in (800, 1600, 3500)]
    assert max(c) / min(c) < 1.2, c
    # a dim view is noisier, which costs some of its finest detail, but it
    # still reads far sharper than a blurred one, however bright
    dim = median_contrast(scene(level=300))
    b = [median_contrast(scene(blur=4, level=lvl)) for lvl in (300, 3500)]
    assert dim > 0.6 * min(c) and dim > 1.5 * max(b), (dim, b, c)


@pytest.mark.parametrize("level", [150, 800, 3500])
def test_plain_noise_reads_blurred(level):
    flat = np.full((600, 960), float(level), np.float32)
    rng = np.random.default_rng(level)
    noisy = flat + rng.standard_normal(flat.shape) * np.sqrt(flat + 4.0)
    frame = np.clip(np.rint(noisy), 0, FULL12).astype(np.uint16) << 4
    c, v = cr.measure_sharpness(frame, 8)
    assert v.all()
    assert cr.absolute_sharpness(c).max() < 0.1, c


def test_glints_are_left_out():
    """Saturated specular glints have the sharpest edges in any frame; on a
    defocused image they must not make it read sharp."""
    base = scene(blur=4)
    glinty = base.copy()
    rng = np.random.default_rng(5)
    for _ in range(40):
        x, y = int(rng.uniform(0, 960)), int(rng.uniform(0, 600))
        cv2.circle(glinty, (x, y), int(rng.integers(3, 12)), int(FULL12 << 4), -1)
    c0, v0 = cr.measure_sharpness(base, 8)
    c1, v1 = cr.measure_sharpness(glinty, 8)
    both = v0 & v1
    assert both.sum() >= 0.5 * both.size
    assert (cr.absolute_sharpness(c1)[both] - cr.absolute_sharpness(c0)[both]).max() < 0.1
    # a region drowned in glare has nothing to judge
    flooded = base.copy()
    flooded[:150, :240] = FULL12 << 4
    _, v2 = cr.measure_sharpness(flooded, 8)
    assert not v2[0, 0] and not v2[0, 1]


def test_dark_regions_are_left_out():
    frame = scene()
    frame[:, :240] = (frame[:, :240] // 100)          # ~20 DN of 4095
    _, v = cr.measure_sharpness(frame, 8)
    assert not v[:, :2].any() and v[:, 3:].all()


def test_8_bit_and_colour_frames():
    s8, b8 = ((scene(blur=b) >> 8).astype(np.uint8) for b in (0, 4))
    assert median_contrast(s8) > 2 * median_contrast(b8)
    bgr = cv2.cvtColor(s8, cv2.COLOR_GRAY2BGR)
    c, v = cr.measure_sharpness(bgr, 8)
    assert v.any() and c.shape == (5, 8)


def test_grid_shape_follows_the_frame():
    assert cr.measure_sharpness(scene(), 8)[0].shape == (5, 8)
    assert cr.measure_sharpness(scene(), 4)[0].shape == (2, 4)
    strip = scene(shape=(60, 1920))
    c, v = cr.measure_sharpness(strip, 12)
    assert c.shape == (1, 12) and v.all()
    tiny = np.zeros((10, 10), np.uint16)
    c, v = cr.measure_sharpness(tiny, 8)
    assert not v.any()


def test_the_frame_is_only_read():
    frame = scene()
    frame.flags.writeable = False           # any write would raise
    cr.measure_sharpness(frame, 8)


def test_relative_scale_tracks_the_recent_best():
    sharp, blurred = scene(), scene(blur=3)
    cs, vs = cr.measure_sharpness(sharp, 8)
    cb, vb = cr.measure_sharpness(blurred, 8)
    tr = cr.SharpnessTracker()
    t = 0.0
    for _ in range(20):
        r = tr.update(cs, vs, t, "relative")
        t += 0.1
    assert np.nanmin(r.cells) > 0.95 and r.whole > 0.95
    for _ in range(20):
        r = tr.update(cb, vb, t, "relative")
        t += 0.1
    assert np.nanmedian(r.cells) < 0.6 and r.whole < 0.6, r.cells
    # on the absolute scale the same blurred frame reads as it is
    a = tr.update(cb, vb, t, "absolute")
    assert abs(np.nanmedian(a.cells) - np.median(cr.absolute_sharpness(cb))) < 0.05
    # the old best fades: a minute later the blurred view is the best there is
    t += 5 * cr.SHARPNESS_PEAK_S
    r = tr.update(cb, vb, t, "relative")
    assert np.nanmedian(r.cells) > 0.9


def test_relative_scale_never_flatters_a_featureless_region():
    flat = np.full((600, 960), 2000.0, np.float32)
    rng = np.random.default_rng(1)
    frame = (np.clip(np.rint(flat + rng.standard_normal(flat.shape) * 45), 0, FULL12)
             .astype(np.uint16) << 4)
    c, v = cr.measure_sharpness(frame, 8)
    tr = cr.SharpnessTracker()
    for k in range(30):
        r = tr.update(c, v, 0.1 * k, "relative")
    assert np.nanmax(r.cells) == 0.0 and r.whole == 0.0


def test_worker_offer_never_waits_and_is_rate_limited():
    results = []
    worker = cr.SharpnessWorker(results.append, 8)
    worker.start()
    frame = scene()
    worst = 0.0
    t_end = time.monotonic() + 1.0
    n = 0
    while time.monotonic() < t_end:
        t0 = time.perf_counter()
        worker.offer(frame)
        worst = max(worst, time.perf_counter() - t0)
        n += 1
        time.sleep(0.002)
    time.sleep(0.3)
    worker.stop()
    # (a few ms at most: what waiting for the interpreter lock can cost any
    # thread, far less than one measurement)
    assert worst < 0.02, worst
    assert 3 <= len(results) <= cr.SHARPNESS_RATE_HZ * 1.3 + 1, (len(results), n)
    assert worker.error is None


# ---- recording is untouched ----------------------------------------------------

def stamp(base, i):
    """Frame number i of the stand-in camera: its scene with the number
    written into the first pixels, so every frame is distinct and a saved
    frame can be traced back to the exact frame the camera produced."""
    f = base[i % len(base)].copy()
    f[0, :4] = [(i >> s) & 0xFFF for s in (0, 12, 24, 36)]
    f[0, :4] <<= 4
    return f


def stamp_of(frame, msb_aligned):
    """The frame number in a saved frame: TIFF bursts hold true 12-bit
    values, video the camera's MSB-aligned 16-bit ones."""
    v = frame[0, :4].astype(np.int64) >> (4 if msb_aligned else 0)
    return int(sum(int(x) << s for x, s in zip(v, (0, 12, 24, 36))))


class StandInCamera:
    """A backend that delivers numbered frames at a fixed rate. Like a real
    camera it keeps a small buffer: when the grab loop falls further behind
    than that, the frames in between are lost and counted."""
    BUFFER = 10

    def __init__(self, base, fps):
        self.base, self.fps = base, fps
        self.i = 0
        self.t_next = None
        self.lost = 0
        self.frame_meta = {}

    def open(self):
        h, w = self.base.shape[1:]
        return {"model": "Stand-in", "serial": "test", "width": w, "height": h,
                "width_max": w, "height_max": h, "is_color": False, "bit16": True,
                "pixel_format": "Mono12", "pixel_formats": ["Mono12"], "bit_depth": 12,
                "can12": True, "exposure_us": 10000, "exposure_min": 20, "exposure_max": 1e6,
                "gain": 10, "gain_min": 0, "gain_max": 36, "fps": self.fps,
                "fps_max": self.fps, "auto_exposure": False}

    def read(self):
        now = time.perf_counter()
        if self.t_next is None:
            self.t_next = now
        if now < self.t_next:
            time.sleep(self.t_next - now)
        else:
            behind = int((now - self.t_next) * self.fps)
            if behind > self.BUFFER:
                skip = behind - self.BUFFER
                self.i += skip
                self.t_next += skip / self.fps
                self.lost += skip
        self.t_next += 1.0 / self.fps
        self.i += 1
        return stamp(self.base, self.i)

    def set(self, key, value):
        pass

    def status(self):
        return {"exposure_us": 10000.0, "gain": 10.0, "resulting_fps": self.fps}

    def resulting_fps(self):
        return self.fps

    def close(self):
        pass


@pytest.fixture(scope="module")
def app():
    settings_dir = os.path.join(REPO, "_work", "test_settings")
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
                             settings_dir)
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield a
    shutil.rmtree(settings_dir, ignore_errors=True)


@pytest.fixture
def work():
    path = os.path.join(REPO, "_work", "test_sharpness_overlay")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


def wait_for(app, cond, seconds):
    end = time.time() + seconds
    while time.time() < end and not cond():
        pump(app, 0.05)
    return cond()


def open_window(app, base, fps, overlay):
    cam = StandInCamera(base, fps)
    cr.make_backend = lambda desc: cam
    cr.list_cameras = lambda: []
    win = cr.MainWindow()
    win.resize(1200, 800)
    win.show()
    win.focus_check.setChecked(overlay)
    desc = {"type": "stand-in", "label": "Stand-in"}
    win.cameras = [desc]
    win._connect_camera(desc)
    assert wait_for(app, lambda: win.record_btn.isEnabled()
                    and win.cam_thread.latest_frame is not None, 20)
    pump(app, 1.0)
    return win, cam


def record_burst(app, win, folder, frames):
    win.output_dir = folder
    os.makedirs(folder, exist_ok=True)
    done = []
    win.cam_thread.burst_finished.connect(done.append)
    win.burst_unit.setCurrentIndex(0)
    win.burst_frames.setValue(frames)
    win._burst_clicked()
    assert win.bursting
    assert wait_for(app, lambda: done and not win.bursting, 120)
    return done[0], sorted(glob.glob(os.path.join(folder, "burst_*", "frame_*.tif")))


@pytest.mark.parametrize("fps,rows", [(30.0, 1200), (59.0, cr.rows_for_fps(59.0))],
                         ids=["full-frame-30fps", "strip-59fps"])
def test_bursts_are_bit_exact_with_the_overlay_on_and_off(app, work, fps, rows):
    import tifffile
    base = np.stack([scene(blur=b, shape=(rows, 1920), seed=s)
                     for s, b in ((1, 0), (2, 2), (3, 5))])
    n = int(2 * fps)
    runs = {}
    for overlay in (True, False):
        win, cam = open_window(app, base, fps, overlay)
        try:
            measured0 = win._sharp_worker.measured
            result, tifs = record_burst(app, win, os.path.join(work, str(overlay)), n)
            measured = win._sharp_worker.measured - measured0
            shown = win._current_sharpness() is not None
        finally:
            win.close()
        frames = [tifffile.imread(t) for t in tifs]
        stamps = [stamp_of(f, False) for f in frames]
        exact = all(np.array_equal(f, stamp(base, k) >> 4) for f, k in zip(frames, stamps))
        runs[overlay] = dict(result=result, stamps=stamps, exact=exact, lost=cam.lost,
                             measured=measured, shown=shown)
    on, off = runs[True], runs[False]
    assert on["measured"] >= 0.5 * 2 * cr.SHARPNESS_RATE_HZ and on["shown"]
    assert off["measured"] == 0 and not off["shown"]
    for overlay, r in runs.items():
        what = f"overlay {'on' if overlay else 'off'}"
        assert r["result"]["written"] == n and r["result"]["dropped"] == 0, (what, r["result"])
        assert r["result"]["errors"] == [], what
        assert r["lost"] == 0, f"{what}: the grab loop fell behind by {r['lost']} frames"
        # consecutive frames, each exactly as the camera produced it
        assert np.all(np.diff(r["stamps"]) == 1), what
        assert r["exact"], what


def _ffmpeg():
    path = os.environ.get("LIMBUS_TEST_FFMPEG") or cr.FFMPEG or shutil.which("ffmpeg")
    return path if path and os.path.exists(path) else None


@pytest.mark.skipif(_ffmpeg() is None, reason="no ffmpeg")
def test_lossless_video_is_identical_with_the_overlay_on_and_off(app, work):
    cr.FFMPEG = _ffmpeg()
    h, w, fps = 400, 640, 30.0
    base = np.stack([scene(blur=b, shape=(h, w), seed=s) for s, b in ((1, 0), (2, 3))])
    ffv1 = next(i for i, (_, q) in enumerate(cr.QUALITY_PRESETS) if q.get("codec") == "ffv1")
    for overlay in (True, False):
        win, cam = open_window(app, base, fps, overlay)
        folder = os.path.join(work, f"video_{overlay}")
        os.makedirs(folder)
        try:
            win.output_dir = folder
            win.record_mode.setCurrentIndex(win.record_mode.findData("video"))
            win.quality_combo.setCurrentIndex(ffv1)
            win._toggle_record()
            assert win.recording
            pump(app, 2.0)
            win._toggle_record()
            assert wait_for(app, lambda: win._finishing is None and not win.recording, 120)
            info = win.record_info.text()
        finally:
            win.close()
        files = glob.glob(os.path.join(folder, "recording_*"))
        assert len(files) == 1, (overlay, info)
        out = subprocess.run([cr.FFMPEG, "-v", "error", "-i", files[0], "-f", "rawvideo",
                              "-pix_fmt", "gray16le", "-"], capture_output=True, timeout=120)
        decoded = np.frombuffer(out.stdout, np.uint16).reshape(-1, h, w)
        stamps = [stamp_of(f, True) for f in decoded]
        assert len(decoded) >= 0.8 * 2 * fps, (overlay, len(decoded), info)
        assert np.all(np.diff(stamps) == 1), overlay
        assert all(np.array_equal(f, stamp(base, k)) for f, k in zip(decoded, stamps)), overlay
        assert cam.lost == 0 and "dropped" not in info.lower(), (overlay, info)


def shown_rgb(win):
    img = win.preview.pixmap().toImage().convertToFormat(QtGui.QImage.Format_RGB888)
    bits = img.constBits()
    bits.setsize(img.byteCount())
    rows = np.frombuffer(bits, np.uint8).reshape(img.height(), img.bytesPerLine())
    return rows[:, :3 * img.width()].reshape(img.height(), img.width(), 3).astype(int)


def coloured(rgb):
    return np.ptp(rgb, axis=-1) > 8


def test_stabilized_view_moves_the_colours_with_the_image(app):
    # a grey preview frame: any pixel that isn't grey was coloured by the overlay
    base = np.stack([scene(shape=(600, 960))])
    win, _ = open_window(app, base, 30.0, True)
    try:
        assert wait_for(app, lambda: win._current_sharpness() is not None, 5)
        frame = np.full((600, 960), 128, np.uint8)
        win._display(frame)
        assert coloured(shown_rgb(win))[:, :40].any()
        # the eye moved 240 px left and 150 px up: the image is shifted right
        # and down by a quarter of the frame, leaving a black border
        win._live_display(frame, (-240.0, -150.0, True))
        rgb = shown_rgb(win)
        h, w = rgb.shape[:2]
        bar = w - max(18, w // 20)
        left, top = w // 4, h // 4
        assert not coloured(rgb)[:, :left - 2].any(), "colours over the left border"
        assert not coloured(rgb)[:top - 2, :bar].any(), "colours over the top border"
        assert coloured(rgb)[top + 2:, left + 2:bar].mean() > 0.5
        # a frame that did not register: the picture stays, without the colours
        win._live_display(frame, (0.0, 0.0, False))
        assert not coloured(shown_rgb(win)).any()
    finally:
        win.close()


class CountingEffect:
    plays = 0

    def play(self):
        self.plays += 1


def test_clicks_stop_when_frames_stop(app):
    base = np.stack([scene(shape=(600, 960))])
    win, _ = open_window(app, base, 30.0, True)
    effect = win._clicker.effect = CountingEffect()
    try:
        win.focus_sound.setChecked(True)
        assert wait_for(app, lambda: effect.plays >= 2, 5)
        win.cam_thread.shutdown()               # the camera goes away
        pump(app, cr.SHARPNESS_MAX_AGE_S + 0.5)
        plays = effect.plays
        pump(app, 1.5)
        assert effect.plays == plays, "still clicking with no image"
    finally:
        win.focus_sound.setChecked(False)
        win.close()


def test_f_key_toggles_the_overlay_and_settings_are_remembered(app):
    base = np.stack([scene(shape=(600, 960))])
    win, _ = open_window(app, base, 30.0, True)
    try:
        assert wait_for(app, lambda: win._current_sharpness() is not None, 5)
        QtTest.QTest.keyClick(win, QtCore.Qt.Key_F)
        assert not win.focus_check.isChecked() and win.cam_thread.sharpness is None
        pump(app, 0.3)
        assert win._current_sharpness() is None
        win.focus_grid.setCurrentIndex(win.focus_grid.findData(4))
        win.focus_mode.setCurrentIndex(win.focus_mode.findData("relative"))
        win.focus_opacity.setValue(65)
    finally:
        win.close()
    win2 = cr.MainWindow()
    win2.show()
    pump(app, 0.2)
    try:
        assert not win2.focus_check.isChecked()
        assert win2.focus_grid.currentData() == 4
        assert win2.focus_mode.currentData() == "relative"
        assert win2.focus_opacity.value() == 65
        assert not win2.focus_sound.isChecked()
        QtTest.QTest.keyClick(win2, QtCore.Qt.Key_F)
        assert win2.focus_check.isChecked()
    finally:
        win2.close()
    assert cr.app_settings().value("focus/on", type=bool)
